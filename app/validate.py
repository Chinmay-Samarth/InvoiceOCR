"""Post-parse reconciliation: set needs_review + structured warnings."""
from __future__ import annotations

import re
from typing import List

from .models import InvoiceResult

_GSTIN_STRICT = re.compile(
    r"^\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z][Z2][0-9A-Z]$"
)
OWN_COMPANY_GSTIN = "29AADCD1594JIZC"
OWN_COMPANY_NAME_RE = re.compile(
    r"(?i)\bdas\s*c\s*n\s*c\b|\bdas\s*cnc\b|"
    r"\bdas\s*cnc\s*(?:products?\s*)?(?:pvt|private)?\s*(?:ltd|limited)\b|"
    r"\bdas\s*c\.?\s*n\.?\s*c\.?\b"
)


def _warn(result: InvoiceResult, msg: str) -> None:
    if msg not in result.warnings:
        result.warnings.append(msg)


def finalize_result(result: InvoiceResult) -> InvoiceResult:
    """Mutate result with reconciliation checks and needs_review flag."""
    review_reasons: List[str] = []

    gstin = (result.supplier.gstin or "").replace(" ", "").upper()
    if gstin:
        if not _GSTIN_STRICT.match(gstin):
            review_reasons.append("invalid_supplier_gstin")
            _warn(result, "supplier GSTIN failed format check")
        if gstin == OWN_COMPANY_GSTIN:
            review_reasons.append("own_company_as_supplier")
            _warn(result, "supplier GSTIN matches own company — review")
    else:
        review_reasons.append("missing_supplier_gstin")
        _warn(result, "missing supplier GSTIN")

    name = (result.supplier.name or "").strip()
    if not name:
        review_reasons.append("missing_supplier_name")
        _warn(result, "missing supplier name")
    elif OWN_COMPANY_NAME_RE.search(name):
        review_reasons.append("own_company_name_as_supplier")
        _warn(result, "supplier name looks like own company — review")

    if not (result.invoice.number or "").strip():
        review_reasons.append("missing_invoice_number")
        _warn(result, "missing invoice number")

    totals = result.totals
    base = float(totals.base_amount or 0)
    tax = float(totals.tax_amount or 0)
    round_off = float(totals.round_off or 0)
    total = float(totals.total_amount or 0)

    if total <= 0:
        review_reasons.append("missing_grand_total")
        _warn(result, "missing grand total")
    elif base > 0 and result.document_type != "electricity_bill":
        # DISCOM bills use Net Payable as the billed total; arrears/FCA credits
        # mean base + tax + round_off will not match that figure.
        expected = round(base + tax + round_off, 2)
        if abs(expected - total) > max(1.5, 0.01 * total):
            review_reasons.append("totals_mismatch")
            _warn(
                result,
                "totals mismatch: base + tax + round_off != total (check OCR quality)",
            )

    if result.line_items and base > 0:
        line_sum = round(sum(float(it.total or 0) for it in result.line_items), 2)
        if line_sum > 0 and abs(line_sum - base) / base > 0.05:
            review_reasons.append("line_sum_vs_base")
            _warn(result, "line item totals do not sum to base amount")

    bad_econ = 0
    for it in result.line_items:
        q = float(it.quantity or 0)
        p = float(it.unit_price or 0)
        t = float(it.total or 0)
        d = float(getattr(it, "discount", 0) or 0)
        if q > 0 and p > 0 and t > 0:
            expected = q * p
            if d > 0 and d <= expected and abs(expected - d - t) <= max(1.0, 0.03 * t):
                continue
            if d > 0 and d <= 100 and abs(expected * (1.0 - d / 100.0) - t) <= max(1.0, 0.03 * t):
                continue
            if abs(expected - t) > max(1.0, 0.03 * t):
                bad_econ += 1
    if bad_econ:
        review_reasons.append("line_econ")
        _warn(result, f"{bad_econ} line item(s) with qty*rate != amount")

    conf = result.ocr_confidence
    if conf is not None and conf < 0.65:
        review_reasons.append("low_ocr_confidence")
        _warn(result, "low OCR confidence — review recommended")

    result.needs_review = bool(review_reasons)
    return result
