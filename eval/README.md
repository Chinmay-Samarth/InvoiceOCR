# InvoiceOCR eval set

## Layout (durable on the OCR server)

Live data is **only** under `C:\InvoiceOCRData` — gold, reports, and invoices
together. The git checkout `apps/InvoiceOCR/eval/` is a **seed copy** (schema +
sample gold). On startup the API copies missing gold/reports into the data root.

```
C:\InvoiceOCRData\
  ocr_cache\          # .pkl OCR boxes (do not commit)
  eval\
    invoices\         # auto-saved on every /parse
    gold\             # <stem>.json gold labels  ← same tree as invoices
    reports\          # baseline_report.json, latest_report.json
```

Do not label gold inside the app folder. Put new JSON in
`C:\InvoiceOCRData\eval\gold\` using the invoice file stem.

`start_ocr_windows*.bat` sets `INVOICEOCR_DATA_ROOT=C:\InvoiceOCRData` and
`OCR_AUTO_SAVE_INVOICES=true`.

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
python eval_accuracy.py --from-cache
python eval_accuracy.py --from-cache --write-baseline
```

`--from-cache` also scores invoices that only exist as `ocr_cache\*.pkl` (with a
gold file), so the whole gold set is scored even when `eval\invoices` is partial.

Pickles are reused from `OCR_CACHE_DIR`. Delete a `.pkl` only when OCR engine settings (DPI/model) change—not when extractors change.

## Backup

Weekly:

```bat
robocopy C:\InvoiceOCRData \\YOUR-SHARE\InvoiceOCRData /E
```

Always keep `eval\gold` backed up (tiny). `ocr_cache` is large but rebuildable.
Supplier learning lives in Postgres `suppliers.ocr_memory` (ERP), not here.
