# Failure bucket ranking (business impact)

Use `eval_accuracy.py` histogram as the source of truth. Until the full 80-invoice gold set is labeled, prioritize in this order:

| Rank | Bucket | Why it hurts ERP | Typical fix area |
|------|--------|------------------|------------------|
| 1 | `line_econ` | Wrong qty/rate/amount blocks GIRN confirm | `_extract_line_items_from_page`, unit-glue, Disc%/GST bands |
| 2 | `supplier` | Wrong GSTIN/name → wrong ledger | `extract_supplier`, ocr_memory identity |
| 3 | `tax` / `hsn_summary_as_items` | Tax rows as items or missing tax | `_is_table_end`, `_is_tax_line_item_desc` |
| 4 | `totals` | Grand total mismatch | TOTAL_ANCHORS, reconciliation |
| 5 | `invoice_meta` | Dupes / hard to match PO | invoice# label anchors |
| 6 | `ocr_quality` | Garbage OCR | `OCR_REGION_PASSES`, DPI |
| 7 | `misclass` | Paper vs thermal wrong path | `classify_document` |

After each extractor change, re-run:

```bat
python eval_accuracy.py --from-cache
```

Compare `bucket_histogram` and `strict_pct` to `baseline_report.json`.
