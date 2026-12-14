"""Invoice OCR REST API.

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

    GET  /health
    POST /parse   multipart field name: document
                  optional form field: ocr_memory (JSON string from ERP)
"""
import asyncio
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .archive import ensure_data_dirs, save_parsed_invoice
from .config import (
    EVAL_ROOT,
    OCR_AUTO_SAVE_INVOICES,
    OCR_CACHE_DIR,
    OCR_CPU_THREADS,
    OCR_DPI,
    OCR_ENABLE_MKLDNN,
    OCR_HIGH_RESOURCE,
    OCR_MAX_SIDE,
    OCR_REC_BATCH_NUM,
    OCR_REGION_PASSES,
    OCR_USE_GPU,
    OCR_VERSION,
)
from .extractors import extract_all
from .models import InvoiceResult
from .ocr_engine import SUPPORTED_IMAGE_EXT, get_ocr, ocr_file
from .ocr_memory import apply_ocr_memory, normalize_memory
from .thermal_extractors import (
    DOC_PAPER,
    classify_document,
    extract_thermal,
)
from .validate import finalize_result

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

app = FastAPI(
    title="Invoice OCR API",
    description="PaddleOCR-based invoice field extraction for Indian GST invoices",
    version="1.3.0",
)

_executor = ThreadPoolExecutor(max_workers=1)


def _validate_upload(filename: Optional[str], contents: bytes) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext != ".pdf" and ext not in SUPPORTED_IMAGE_EXT:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Use PDF or image files.",
        )
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 25 MB)")
    return ext


def _parse_ocr_memory(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw or not str(raw).strip():
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid ocr_memory JSON: {exc}")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="ocr_memory must be a JSON object")
    return normalize_memory(data)


def _parse_bytes(
    contents: bytes,
    ext: str,
    ocr_memory: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
) -> InvoiceResult:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        pages = ocr_file(tmp_path)
        save_parsed_invoice(contents, filename, ext, pages=pages)
        doc_type = classify_document(pages)
        if doc_type == DOC_PAPER:
            result = extract_all(pages, ocr_memory=ocr_memory)
            result.document_type = DOC_PAPER
        else:
            result = extract_thermal(pages, doc_type)
            if ocr_memory:
                apply_ocr_memory(result, ocr_memory)
            finalize_result(result)
        return result
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.on_event("startup")
def _warm_up() -> None:
    ensure_data_dirs()
    get_ocr()


@app.on_event("shutdown")
def _shutdown() -> None:
    _executor.shutdown(wait=False)


@app.get("/health")
def health() -> dict:
    ocr = get_ocr()
    use_gpu = bool(getattr(ocr, "_invoice_ocr_use_gpu", False))
    return {
        "status": "ok",
        "ocr_dpi": OCR_DPI,
        "ocr_dpi_note": "PDF only; images use ocr_max_side",
        "ocr_max_side": OCR_MAX_SIDE,
        "cpu_threads": OCR_CPU_THREADS,
        "rec_batch_num": OCR_REC_BATCH_NUM,
        "ocr_version": OCR_VERSION,
        "enable_mkldnn": OCR_ENABLE_MKLDNN and not use_gpu,
        "use_gpu": use_gpu,
        "gpu_requested": OCR_USE_GPU,
        "high_resource": OCR_HIGH_RESOURCE,
        "region_passes": OCR_REGION_PASSES,
        "ocr_cache_dir": str(OCR_CACHE_DIR),
        "eval_root": str(EVAL_ROOT),
        "auto_save_invoices": OCR_AUTO_SAVE_INVOICES,
        "auto_save_dir": str(EVAL_ROOT / "invoices"),
    }


@app.post("/parse", response_model=InvoiceResult)
async def parse_invoice(
    document: UploadFile = File(...),
    ocr_memory: Optional[str] = Form(None),
) -> InvoiceResult:
    contents = await document.read()
    ext = _validate_upload(document.filename, contents)
    memory = _parse_ocr_memory(ocr_memory)
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _executor,
            partial(_parse_bytes, contents, ext, memory, document.filename),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse: {exc}")
