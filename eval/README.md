# InvoiceOCR eval set

## Layout (durable on the OCR server)

Prefer a fixed path outside the git checkout (uses **C:** — no D: drive):

```
C:\InvoiceOCRData\
  ocr_cache\          # .pkl OCR boxes (do not commit)
  eval\
    invoices\         # auto-saved on every /parse + any manual copies
    gold\             # <stem>.json gold labels
    reports\          # baseline_report.json, latest_report.json
```

`start_ocr_windows*.bat` sets `INVOICEOCR_DATA_ROOT=C:\InvoiceOCRData` and
`OCR_AUTO_SAVE_INVOICES=true`. On a laptop without that folder, defaults stay
repo-relative: `.ocr_cache/` and `eval/`.

## Gold labels

Copy `gold/_schema.json` shape. Minimal fields used by `eval_accuracy.py`:

- `supplier.gstin`, `supplier.name`
- `invoice.number`, `invoice.date`
- `totals.base_amount`, `totals.tax_amount`, `totals.total_amount`
- `line_items[].total` (and ideally qty / unit_price)

Bootstrap drafts from current extractors (edit before trusting):

```bat
python eval_accuracy.py --bootstrap-gold
```

## Run accuracy

```bat
python eval_accuracy.py
python eval_accuracy.py --write-baseline
```

Pickles are reused from `OCR_CACHE_DIR`. Delete a `.pkl` only when OCR engine settings (DPI/model) change—not when extractors change.

## Backup

Weekly:

```bat
robocopy C:\InvoiceOCRData \\YOUR-SHARE\InvoiceOCRData /E
```

Always keep `eval\gold` backed up (tiny). `ocr_cache` is large but rebuildable.
Supplier learning lives in Postgres `suppliers.ocr_memory` (ERP), not here.
