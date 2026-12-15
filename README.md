# Invoice OCR API (PaddleOCR)

## Run locally on Windows (CPU — small box)

Double-click `start_ocr_windows.bat`, or from a terminal:

```bat
cd /d "E:\Chinmay_Projects\VS Files\Python Files\InvoiceOCR"
start_ocr_windows.bat
```

Stable low-CPU profile on **port 8080**:
PP-OCRv4, 150 DPI, 1600 max side, 1 thread, MKLDNN off.

## Run on Windows Server with NVIDIA GPU (faster + sharper)

1. Install **Python 3.10** (not 3.15).
2. Install NVIDIA driver; for Paddle 2.6.2 prefer **CUDA Toolkit 11.8** (driver may show 12.x — that is OK).
3. Check GPU: `check_gpu.bat`
4. Install GPU wheels: `install_gpu_windows.bat`
5. Start: `start_ocr_windows_gpu.bat`

That enables `OCR_USE_GPU=true`, `OCR_HIGH_RESOURCE=true`, 200 DPI, 2400 max side, 4 CPU threads.
`/health` reports `use_gpu: true` when the GPU path is live.

Expected: roughly **8–20s** for a typical 1-page invoice after warm-up (from ~51s CPU on the new box).

ERP still learns supplier identity on confirm (`suppliers.ocr_memory` in das-cnc) — that improves repeat accuracy without slowing `/parse`.

ERP `server/.env`:

```
INVOICE_OCR_URL=http://127.0.0.1:8080/parse
INVOICE_OCR_HEALTH_URL=http://127.0.0.1:8080/health
```

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness + GPU/resource flags |
| POST | `/parse` | Parse invoice (multipart field: `document`; optional `ocr_memory` JSON) |

CPU defaults: PP-OCRv4, 150 DPI, 1600 px, 1 thread, `OCR_ENABLE_MKLDNN=false`, `OCR_USE_GPU=false`.

## Accuracy eval + durable caches (server)

Data lives on **`C:\InvoiceOCRData`** (no D: drive required). Start scripts create it and set:

- `OCR_CACHE_DIR=C:\InvoiceOCRData\ocr_cache`
- `EVAL_ROOT=C:\InvoiceOCRData\eval`
- `OCR_AUTO_SAVE_INVOICES=true`

Every successful `/parse` **auto-saves** the uploaded file under `C:\InvoiceOCRData\eval\invoices\` and a matching OCR pickle under `ocr_cache\` (timestamped name). `/health` reports `auto_save_dir`.

Optional one-shot setup:

```bat
scripts\setup_invoiceocr_data.bat
```

Then label gold under `C:\InvoiceOCRData\eval\gold\` (not the app checkout), run `python eval_accuracy.py`, and backup `C:\InvoiceOCRData` weekly. Supplier learning stays in Postgres `suppliers.ocr_memory`.
