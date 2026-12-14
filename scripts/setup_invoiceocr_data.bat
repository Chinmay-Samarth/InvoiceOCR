@echo off
REM Create durable InvoiceOCRData folders on the OCR Windows server.
REM Default root: C:\InvoiceOCRData  (override: setup_invoiceocr_data.bat E:\MyData)

set ROOT=%~1
if "%ROOT%"=="" set ROOT=C:\InvoiceOCRData

mkdir "%ROOT%\ocr_cache" 2>nul
mkdir "%ROOT%\eval\invoices" 2>nul
mkdir "%ROOT%\eval\gold" 2>nul
mkdir "%ROOT%\eval\reports" 2>nul

echo Created:
echo   %ROOT%\ocr_cache
echo   %ROOT%\eval\invoices
echo   %ROOT%\eval\gold
echo   %ROOT%\eval\reports
echo.
echo start_ocr_windows_gpu.bat already points here when OCR_USE_SERVER_DATA=true.
echo Or set in .env:
echo   INVOICEOCR_DATA_ROOT=%ROOT%
echo   OCR_CACHE_DIR=%ROOT%\ocr_cache
echo   EVAL_ROOT=%ROOT%\eval
echo   OCR_AUTO_SAVE_INVOICES=true
echo.
echo Every /parse upload is auto-saved under %ROOT%\eval\invoices
echo Backup tip (weekly):
echo   robocopy "%ROOT%" \\YOUR-SHARE\InvoiceOCRData /E
