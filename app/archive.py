"""Persist uploaded invoices + OCR pickles under the durable data root."""
from __future__ import annotations

import pickle
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .config import EVAL_ROOT, OCR_AUTO_SAVE_INVOICES, OCR_CACHE_DIR, _REPO_ROOT
from .ocr_engine import Page


def seed_eval_from_repo() -> None:
    """Copy repo eval/gold + eval/reports into EVAL_ROOT if the dest file is missing.

    Repo checkout (apps/InvoiceOCR/eval) is seed-only. Live labels and reports
    belong next to auto-saved invoices under InvoiceOCRData.
    """
    src_root = _REPO_ROOT / "eval"
    if not src_root.is_dir():
        return
    if _path_same(src_root, EVAL_ROOT):
        return
    for sub in ("gold", "reports"):
        src_sub = src_root / sub
        dest_sub = EVAL_ROOT / sub
        dest_sub.mkdir(parents=True, exist_ok=True)
        if not src_sub.is_dir():
            continue
        for src in src_sub.iterdir():
            if not src.is_file():
                continue
            dest = dest_sub / src.name
            if dest.exists():
                continue
            try:
                dest.write_bytes(src.read_bytes())
            except OSError as exc:
                print(f"Seed {sub}/{src.name} failed: {exc}")


def _path_same(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return str(a).rstrip("\\/") == str(b).rstrip("\\/")


def ensure_data_dirs() -> None:
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("invoices", "gold", "reports"):
        (EVAL_ROOT / sub).mkdir(parents=True, exist_ok=True)
    seed_eval_from_repo()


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
