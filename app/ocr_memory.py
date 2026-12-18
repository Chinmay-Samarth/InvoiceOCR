"""Apply supplier OCR memory (from ERP Postgres) after extraction.

Never changes Paddle latency — pure post-process on InvoiceResult.
Layout hints (column x-ratios) are applied earlier inside extract_line_items
when passed through extract_all(..., ocr_memory=...).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from .models import InvoiceResult, TaxLine
from .validate import OWN_COMPANY_NAME_RE

_GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z][Z2][0-9A-Z]$")


def _clean(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    return text or None


def _is_weak_gstin(value: Any) -> bool:
    g = re.sub(r"[^A-Z0-9]", "", str(value or "").upper())
    return len(g) < 15 or not _GSTIN_RE.match(g)


def _is_weak_name(value: Any) -> bool:
    n = _clean(value)
    if not n or len(n) < 4:
        return True
    if OWN_COMPANY_NAME_RE.search(n):
        return True
    letters = re.findall(r"[A-Za-z]", n)
    if len(letters) < 5:
        return True
    vowels = sum(1 for c in letters if c.lower() in "aeiou")
    if len(letters) >= 8 and vowels / len(letters) < 0.12:
        return True
    return False


def _norm_gstin(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def invoice_number_shape(number: Any) -> str:
    """Learnable shape: digits → 9, letters/punctuation kept ("C/26-27/297" → "C/99-99/999")."""
    text = re.sub(r"\s+", "", str(number or "").upper())
    return re.sub(r"\d", "9", text)


def _shape_regex(shape: str) -> "re.Pattern[str]":
    parts = []
    for m in re.finditer(r"9+|[^9]", shape):
        tok = m.group(0)
        if tok[0] == "9":
            n = len(tok)
            # Serial counters grow a digit now and then (0999 → 1000)
            parts.append(r"\d{%d,%d}" % (max(1, n - 1), n + 1))
        else:
            parts.append(re.escape(tok))
    return re.compile("^" + "".join(parts) + "$", re.IGNORECASE)


def number_fits_shapes(number: Any, shapes: Any) -> bool:
    text = re.sub(r"\s+", "", str(number or ""))
    if not text or not isinstance(shapes, list):
        return False
    return any(
        isinstance(s, str) and s and _shape_regex(s.upper()).match(text)
        for s in shapes
    )


def _learned_shapes(mem_inv: Dict[str, Any]) -> list:
    shapes = [s for s in (mem_inv.get("number_shapes") or []) if isinstance(s, str) and s]
    last = _clean(mem_inv.get("last_number"))
    if last:
        shape = invoice_number_shape(last)
        if shape not in shapes:
            shapes.append(shape)
    return shapes


def normalize_memory(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {
            "version": 1,
            "samples": 0,
            "document_type": None,
            "supplier": {},
            "bank": {},
            "tax": None,
            "layout": {},
            "invoice": {},
        }
    return {
        "version": int(raw.get("version") or 1),
        "samples": int(raw.get("samples") or 0),
        "document_type": _clean(raw.get("document_type")),
        "supplier": dict(raw.get("supplier") or {})
        if isinstance(raw.get("supplier"), dict)
        else {},
        "bank": dict(raw.get("bank") or {})
        if isinstance(raw.get("bank"), dict)
        else {},
        "tax": dict(raw.get("tax") or {})
        if isinstance(raw.get("tax"), dict)
        else None,
        "layout": dict(raw.get("layout") or {})
        if isinstance(raw.get("layout"), dict)
        else {},
        "invoice": dict(raw.get("invoice") or {})
        if isinstance(raw.get("invoice"), dict)
        else {},
    }


def apply_ocr_memory(result: InvoiceResult, memory: Any) -> InvoiceResult:
    """Fill empty/weak identity fields from memory. Never touches amounts."""
    mem = normalize_memory(memory)
    mem_sup = mem.get("supplier") or {}
    mem_bank = mem.get("bank") or {}
    applied = False

    if _is_weak_gstin(result.supplier.gstin) and _clean(mem_sup.get("gstin")):
        result.supplier.gstin = _clean(mem_sup.get("gstin")) or ""
        if len(result.supplier.gstin) >= 12:
            result.supplier.pan = result.supplier.gstin[2:12]
        if _clean(mem_sup.get("billing_state")):
            result.supplier.billing_state = _clean(mem_sup.get("billing_state")) or ""
        applied = True

    mem_name = _clean(mem_sup.get("name"))
    same_gstin = bool(
        _norm_gstin(mem_sup.get("gstin"))
        and _norm_gstin(mem_sup.get("gstin")) == _norm_gstin(result.supplier.gstin)
    )
    if mem_name and not OWN_COMPANY_NAME_RE.search(mem_name) and (
        _is_weak_name(result.supplier.name) or same_gstin
    ):
        # GSTIN is the identity; the ERP-confirmed name beats any letterhead read
        if result.supplier.name != mem_name:
            result.supplier.name = mem_name
            applied = True

    # Invoice number must fit a shape this supplier has used before
    shapes = _learned_shapes(mem.get("invoice") or {})
    if shapes and same_gstin and not number_fits_shapes(result.invoice.number, shapes):
        for cand in result.invoice.number_candidates or []:
            if number_fits_shapes(cand, shapes):
                result.invoice.number = cand
                applied = True
                break

    if not _clean(result.supplier.billing_address) and _clean(mem_sup.get("billing_address")):
        result.supplier.billing_address = _clean(mem_sup.get("billing_address")) or ""
        applied = True
    if not _clean(result.supplier.current_address) and _clean(
        mem_sup.get("current_address") or mem_sup.get("billing_address")
    ):
        result.supplier.current_address = _clean(
            mem_sup.get("current_address") or mem_sup.get("billing_address")
        ) or ""
        applied = True
    if not _clean(result.supplier.billing_state) and _clean(mem_sup.get("billing_state")):
        result.supplier.billing_state = _clean(mem_sup.get("billing_state")) or ""
        applied = True

    if not _clean(result.bank.account_number) and _clean(mem_bank.get("account_number")):
        result.bank.account_number = _clean(mem_bank.get("account_number")) or ""
        applied = True
    if not _clean(result.bank.ifsc) and _clean(mem_bank.get("ifsc")):
        result.bank.ifsc = _clean(mem_bank.get("ifsc")) or ""
        applied = True

    tax_total = float(result.totals.tax_amount or 0)
    mem_tax = mem.get("tax") or {}
    if (not result.tax_lines) and tax_total > 0 and mem_tax.get("mode"):
        base = float(result.totals.base_amount or 0) or None
        if mem_tax.get("mode") == "igst":
            rates = mem_tax.get("rates") or [18]
            rate = float(rates[0]) if rates else 18.0
            result.tax_lines = [
                TaxLine(kind="IGST", rate=rate, base=base or 0, amount=tax_total)
            ]
            applied = True
        elif mem_tax.get("mode") == "cgst_sgst":
            rates = mem_tax.get("rates") or [9]
            rate = float(rates[0]) if rates else 9.0
            half = round(tax_total / 2, 2)
            result.tax_lines = [
                TaxLine(kind="CGST", rate=rate, base=base or 0, amount=half),
                TaxLine(
                    kind="SGST",
                    rate=rate,
                    base=base or 0,
                    amount=round(tax_total - half, 2),
                ),
            ]
            applied = True

    if applied:
        result.ocr_memory_applied = True
        if mem.get("document_type") and not result.document_type:
            result.document_type = mem["document_type"]

    return result


def layout_col_x_from_memory(
    memory: Any, page_width: float
) -> Optional[Dict[str, float]]:
    """Convert stored 0–1 column ratios into absolute x centers."""
    mem = normalize_memory(memory)
    layout = mem.get("layout") or {}
    cols = layout.get("columns") if isinstance(layout, dict) else None
    if not isinstance(cols, dict) or page_width <= 0:
        return None
    out: Dict[str, float] = {}
    for role, ratio in cols.items():
        try:
            r = float(ratio)
        except (TypeError, ValueError):
            continue
        if 0.0 <= r <= 1.0 and role in (
            "description", "hsn", "qty", "rate", "amount"
        ):
            out[str(role)] = r * page_width
    return out or None
