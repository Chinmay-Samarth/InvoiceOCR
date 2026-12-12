@echo off
REM High-resource + GPU profile for the new Windows server
REM Expect ~8-20s for a typical 1-page invoice after warm-up (vs ~51s CPU).
REM REQUIRES: run install_gpu_windows.bat first (paddlepaddle-gpu, not CPU paddle).
cd /d "%~dp0"

REM OpenBLAS/Paddle on Windows: keep OMP at 1 (avoids the multi-thread warning)
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1

set OCR_LOW_MEMORY=false
set OCR_FAST_MODE=false
set OCR_HIGH_RESOURCE=true
set OCR_USE_GPU=true
set OCR_ENABLE_MKLDNN=false
set OCR_VERSION=PP-OCRv4
REM Quality profile (GPU is live ~2s — raise resolution for digits/spaces)
set OCR_DPI=250
set OCR_MAX_SIDE=3200
set OCR_DET_LIMIT=1600
REM With GPU, keep cpu_threads=1; throughput comes from GPU + rec batch
set OCR_CPU_THREADS=1
set OCR_REC_BATCH_NUM=8
set OCR_USE_ANGLE_CLS=false
set OCR_MAX_PAGES=5

set PY=C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe
if not exist "%PY%" (
  for /f "delims=" %%i in ('py -3.10 -c "import sys; print(sys.executable)" 2^>nul') do set PY=%%i
)
"%PY%" -m uvicorn app.main:app --host 0.0.0.0 --port 8080
