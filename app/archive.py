"""Persist uploaded invoices + OCR pickles under the durable data root."""
from __future__ import annotations

import pickle
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .config import EVAL_ROOT, OCR_AUTO_SAVE_INVOICES, OCR_CACHE_DIR
from .ocr_engine import Page


def ensure_data_dirs() -> None:
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("invoices", "gold", "reports"):
        (EVAL_ROOT / sub).mkdir(parents=True, exist_ok=True)


def _safe_name(filename: Optional[str], ext: str) -> str:
    base = Path(filename or f"invoice{ext}").name
    stem = Path(base).stem
    stem = re.sub(r"[^\w.\-]+", "_", stem).strip("._") or "invoice"
    stem = stem[:80]
    suffix = Path(base).suffix.lower() or ext
    if not suffix.startswith("."):
        suffix = "." + suffix
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{stamp}_{stem}{suffix}"


def save_parsed_invoice(
    contents: bytes,
    filename: Optional[str],
    ext: str,
    pages: Optional[List[Page]] = None,
) -> Optional[Path]:
    """Copy upload into EVAL_ROOT/invoices and optionally cache OCR pages.

    Returns the saved invoice path, or None when auto-save is disabled.
    Never raises to the parse caller — failures are printed only.
    """
    if not OCR_AUTO_SAVE_INVOICES:
        return None
    try:
        ensure_data_dirs()
        out_name = _safe_name(filename, ext)
        inv_path = EVAL_ROOT / "invoices" / out_name
        inv_path.write_bytes(contents)
        if pages is not None:
            pkl_path = OCR_CACHE_DIR / f"{out_name}.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump(pages, f)
        return inv_path
    except Exception as exc:
        print(f"Auto-save invoice failed: {exc}")
        return None
