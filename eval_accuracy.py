"""Gold-set accuracy harness for InvoiceOCR.

Usage:
  python eval_accuracy.py
  python eval_accuracy.py --write-baseline
  python eval_accuracy.py --bootstrap-gold
  python eval_accuracy.py path\\to\\invoice.pdf   # single file

Reads OCR_CACHE_DIR / EVAL_ROOT from app.config (env or .env).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.archive import ensure_data_dirs
from app.config import EVAL_ROOT, OCR_CACHE_DIR
from app.extractors import extract_all
from app.ocr_engine import ocr_file
from app.thermal_extractors import DOC_PAPER, classify_document, extract_thermal

MONEY_TOL = 1.0  # rupees
BUCKETS = (
    "line_econ",
    "supplier",
    "tax",
    "invoice_meta",
    "totals",
    "ocr_quality",
    "misclass",
    "hsn_summary_as_items",
    "ok",
)


def _norm_gstin(v: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(v or "").upper())


def _norm_text(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v or "").strip().lower())


def _money(v: Any) -> Optional[float]:
    try:
        if v is None or v == "":
            return None
        return round(float(v), 2)
    except (TypeError, ValueError):
        return None


def _close(a: Optional[float], b: Optional[float], tol: float = MONEY_TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def ensure_dirs() -> None:
    ensure_data_dirs()


def cache_key(path: Path) -> Path:
    return OCR_CACHE_DIR / f"{path.name}.pkl"


def get_pages(path: Path, force_ocr: bool = False):
    key = cache_key(path)
    if not force_ocr and key.exists():
        with open(key, "rb") as f:
            return pickle.load(f)
    if not path.exists():
        raise FileNotFoundError(
            f"No invoice file and no pickle cache for {path.name} "
            f"(looked for {key})"
        )
    pages = ocr_file(str(path))
    with open(key, "wb") as f:
        pickle.dump(pages, f)
    return pages


def run_extract(pages) -> dict:
    doc_type = classify_document(pages)
    if doc_type == DOC_PAPER:
        result = extract_all(pages)
        result.document_type = DOC_PAPER
    else:
        result = extract_thermal(pages, doc_type)
    return json.loads(result.json())


def gold_path_for(invoice_path: Path) -> Path:
    return EVAL_ROOT / "gold" / f"{invoice_path.stem}.json"


def load_gold(invoice_path: Path) -> Optional[dict]:
    gp = gold_path_for(invoice_path)
    if not gp.is_file():
        return None
    return json.loads(gp.read_text(encoding="utf-8"))


def list_invoices(explicit: List[str], from_cache: bool = False) -> List[Path]:
    if explicit:
        return [Path(p) for p in explicit]
    inv_dir = EVAL_ROOT / "invoices"
    exts = {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    found: List[Path] = []
    if inv_dir.is_dir():
        found = sorted(
            p for p in inv_dir.iterdir()
            if p.is_file() and p.suffix.lower() in exts
        )
    if from_cache and OCR_CACHE_DIR.is_dir():
        # Also score pickles whose invoice binary is not on this machine
        have = {p.name for p in found}
        for pkl in sorted(OCR_CACHE_DIR.glob("*.pkl")):
            name = pkl.name[: -len(".pkl")]
            if name in have:
                continue
            stub = Path(name)
            if found and not gold_path_for(stub).is_file():
                continue
            found.append(stub)
    return found


def score_one(pred: dict, gold: dict) -> Dict[str, Any]:
    """Return field flags, strict/erp_usable, and failure buckets."""
    fields: Dict[str, bool] = {}
    buckets: List[str] = []

    g_sup = gold.get("supplier") or {}
    p_sup = pred.get("supplier") or {}
    fields["supplier_gstin"] = _norm_gstin(p_sup.get("gstin")) == _norm_gstin(
        g_sup.get("gstin")
    ) and bool(_norm_gstin(g_sup.get("gstin")))
    # Name: allow substring either way when both non-empty
    gn = _norm_text(g_sup.get("name"))
    pn = _norm_text(p_sup.get("name"))
    fields["supplier_name"] = bool(gn) and bool(pn) and (gn in pn or pn in gn)
    if not fields["supplier_gstin"] or not fields["supplier_name"]:
        buckets.append("supplier")

    g_inv = gold.get("invoice") or {}
    p_inv = pred.get("invoice") or {}
    fields["invoice_number"] = _norm_text(p_inv.get("number")) == _norm_text(
        g_inv.get("number")
    ) and bool(_norm_text(g_inv.get("number")))
    fields["invoice_date"] = _norm_text(p_inv.get("date")) == _norm_text(
        g_inv.get("date")
    ) and bool(_norm_text(g_inv.get("date")))
    if not fields["invoice_number"] or not fields["invoice_date"]:
        buckets.append("invoice_meta")

    g_tot = gold.get("totals") or {}
    p_tot = pred.get("totals") or {}
    fields["base"] = _close(_money(p_tot.get("base_amount")), _money(g_tot.get("base_amount")))
    fields["tax"] = _close(_money(p_tot.get("tax_amount")), _money(g_tot.get("tax_amount")))
    fields["total"] = _close(
        _money(p_tot.get("total_amount")), _money(g_tot.get("total_amount"))
    )
    if not fields["total"] or not fields["base"]:
        buckets.append("totals")
    if not fields["tax"]:
        buckets.append("tax")

    g_items = gold.get("line_items") or []
    p_items = pred.get("line_items") or []
    fields["line_count"] = len(p_items) == len(g_items)
    g_amts = sorted(_money(it.get("total")) or 0.0 for it in g_items)
    p_amts = sorted(_money(it.get("total")) or 0.0 for it in p_items)
    if len(g_amts) == len(p_amts):
        fields["line_amounts"] = all(
            _close(a, b) for a, b in zip(g_amts, p_amts)
        )
    else:
        fields["line_amounts"] = False

    # Detect tax/HSN rows wrongly kept as line items
    taxish = 0
    for it in p_items:
        d = str(it.get("description") or "")
        if re.search(r"(?i)\b(?:cgst|sgst|igst|utgst|hsn|taxable)\b", d):
            taxish += 1
    if taxish and not fields["line_amounts"]:
        buckets.append("hsn_summary_as_items")

    if not fields["line_count"] or not fields["line_amounts"]:
        buckets.append("line_econ")

    conf = pred.get("ocr_confidence")
    if conf is not None and float(conf) < 0.72 and not all(
        fields[k] for k in ("supplier_gstin", "invoice_number", "total", "line_amounts")
        if k in fields
    ):
        buckets.append("ocr_quality")

    if pred.get("document_type", "").startswith("thermal") and gold.get(
        "document_type", "paper_gst"
    ) == "paper_gst":
        buckets.append("misclass")

    strict_keys = (
        "supplier_gstin",
        "invoice_number",
        "invoice_date",
        "line_count",
        "line_amounts",
        "base",
        "tax",
        "total",
    )
    strict = all(fields.get(k) for k in strict_keys)
    erp_usable = all(
        fields.get(k)
        for k in ("supplier_gstin", "invoice_number", "total", "line_amounts")
    )

    if strict:
        buckets = ["ok"]
    else:
        # unique preserve order
        seen = set()
        buckets = [b for b in buckets if not (b in seen or seen.add(b))]

    return {
        "fields": fields,
        "strict": strict,
        "erp_usable": erp_usable,
        "buckets": buckets,
        "needs_review": bool(pred.get("needs_review")),
    }


def bootstrap_gold(invoice_path: Path, pred: dict) -> None:
    gp = gold_path_for(invoice_path)
    if gp.exists():
        return
    draft = {
        "source_file": invoice_path.name,
        "supplier": {
            "name": (pred.get("supplier") or {}).get("name") or "",
            "gstin": (pred.get("supplier") or {}).get("gstin") or "",
        },
        "invoice": {
            "number": (pred.get("invoice") or {}).get("number") or "",
            "date": (pred.get("invoice") or {}).get("date") or "",
        },
        "totals": {
            "base_amount": (pred.get("totals") or {}).get("base_amount") or 0,
            "tax_amount": (pred.get("totals") or {}).get("tax_amount") or 0,
            "round_off": (pred.get("totals") or {}).get("round_off") or 0,
            "total_amount": (pred.get("totals") or {}).get("total_amount") or 0,
        },
        "line_items": [
            {
                "description": it.get("description") or "",
                "quantity": it.get("quantity") or 0,
                "unit_price": it.get("unit_price") or 0,
                "total": it.get("total") or 0,
            }
            for it in (pred.get("line_items") or [])
        ],
        "notes": "BOOTSTRAP — edit against the invoice image before trusting scores",
    }
    gp.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="InvoiceOCR gold-set accuracy")
    parser.add_argument("paths", nargs="*", help="Optional invoice paths")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--bootstrap-gold", action="store_true")
    parser.add_argument("--force-ocr", action="store_true")
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Use OCR_CACHE_DIR/*.pkl stems when EVAL_ROOT/invoices is empty",
    )
    args = parser.parse_args()

    ensure_dirs()
    invoices = list_invoices(args.paths, from_cache=args.from_cache)
    if not invoices:
        print(
            f"No invoices found. Put files in {EVAL_ROOT / 'invoices'} "
            f"or pass paths / --from-cache."
        )
        print(f"OCR_CACHE_DIR={OCR_CACHE_DIR}")
        print(f"EVAL_ROOT={EVAL_ROOT}")
        return 1

    rows = []
    bucket_counts: Counter = Counter()
    n_gold = 0
    n_strict = 0
    n_erp = 0

    print(f"OCR_CACHE_DIR={OCR_CACHE_DIR}")
    print(f"EVAL_ROOT={EVAL_ROOT}")
    print(f"invoices={len(invoices)}")

    for path in invoices:
        has_pkl = cache_key(path).exists()
        if not path.exists() and not has_pkl:
            print(f"SKIP missing: {path}")
            continue
        t0 = time.perf_counter()
        try:
            pages = get_pages(path, force_ocr=args.force_ocr)
        except FileNotFoundError as exc:
            print(f"SKIP {exc}")
            continue
        pred = run_extract(pages)
        dt = time.perf_counter() - t0

        if args.bootstrap_gold:
            bootstrap_gold(path, pred)

        gold = load_gold(path)
        entry: Dict[str, Any] = {
            "file": path.name,
            "seconds": round(dt, 2),
            "pred_summary": {
                "supplier": (pred.get("supplier") or {}).get("name"),
                "gstin": (pred.get("supplier") or {}).get("gstin"),
                "invoice": (pred.get("invoice") or {}).get("number"),
                "total": (pred.get("totals") or {}).get("total_amount"),
                "lines": len(pred.get("line_items") or []),
                "needs_review": pred.get("needs_review"),
                "ocr_confidence": pred.get("ocr_confidence"),
            },
        }
        if gold is None:
            entry["status"] = "no_gold"
            print(f"  {path.name}: no gold ({dt:.1f}s)")
        else:
            n_gold += 1
            scored = score_one(pred, gold)
            entry["status"] = "scored"
            entry.update(scored)
            if scored["strict"]:
                n_strict += 1
            if scored["erp_usable"]:
                n_erp += 1
            for b in scored["buckets"]:
                bucket_counts[b] += 1
            print(
                f"  {path.name}: "
                f"{'STRICT' if scored['strict'] else 'fail'} "
                f"erp={'Y' if scored['erp_usable'] else 'N'} "
                f"buckets={scored['buckets']} ({dt:.1f}s)"
            )
        rows.append(entry)

    report = {
        "ocr_cache_dir": str(OCR_CACHE_DIR),
        "eval_root": str(EVAL_ROOT),
        "invoice_count": len(rows),
        "gold_count": n_gold,
        "strict_perfect": n_strict,
        "strict_pct": round(100.0 * n_strict / n_gold, 1) if n_gold else None,
        "erp_usable": n_erp,
        "erp_usable_pct": round(100.0 * n_erp / n_gold, 1) if n_gold else None,
        "bucket_histogram": dict(bucket_counts.most_common()),
        "rows": rows,
    }

    reports_dir = EVAL_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    latest = reports_dir / "latest_report.json"
    latest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n--- summary ---")
    print(f"gold={n_gold}/{len(rows)}  strict={n_strict} ({report['strict_pct']}%)  "
          f"erp_usable={n_erp} ({report['erp_usable_pct']}%)")
    print(f"buckets: {dict(bucket_counts)}")
    print(f"wrote {latest}")

    if args.write_baseline:
        baseline = reports_dir / "baseline_report.json"
        baseline.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {baseline}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
