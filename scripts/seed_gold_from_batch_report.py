"""Seed eval/gold/*.json drafts from .ocr_cache/batch_report.json (edit before trusting)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import EVAL_ROOT, OCR_CACHE_DIR  # noqa: E402


def main() -> int:
    report_path = OCR_CACHE_DIR / "batch_report.json"
    if not report_path.is_file():
        print(f"No batch report at {report_path}")
        return 1
    rows = json.loads(report_path.read_text(encoding="utf-8"))
    gold_dir = EVAL_ROOT / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for row in rows:
        name = row.get("file") or ""
        data = row.get("data") or {}
        if not name or not data:
            continue
        stem = Path(name).stem
        out = gold_dir / f"{stem}.json"
        if out.exists():
            continue
        draft = {
            "source_file": name,
            "supplier": {
                "name": (data.get("supplier") or {}).get("name") or "",
                "gstin": (data.get("supplier") or {}).get("gstin") or "",
            },
            "invoice": {
                "number": (data.get("invoice") or {}).get("number") or "",
                "date": (data.get("invoice") or {}).get("date") or "",
            },
            "totals": {
                "base_amount": (data.get("totals") or {}).get("base_amount") or 0,
                "tax_amount": (data.get("totals") or {}).get("tax_amount") or 0,
                "round_off": (data.get("totals") or {}).get("round_off") or 0,
                "total_amount": (data.get("totals") or {}).get("total_amount") or 0,
            },
            "line_items": [
                {
                    "description": it.get("description") or "",
                    "quantity": it.get("quantity") or 0,
                    "unit_price": it.get("unit_price") or 0,
                    "total": it.get("total") or 0,
                }
                for it in (data.get("line_items") or [])
            ],
            "notes": "SEEDED from batch_report — replace with true gold from the invoice image",
        }
        out.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8")
        n += 1
        print(f"wrote {out.name}")
    print(f"seeded {n} gold files under {gold_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
