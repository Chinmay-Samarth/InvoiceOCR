@echo off
REM Inspect NVIDIA / CUDA / cuDNN / Paddle GPU readiness on Windows Server
cd /d "%~dp0"

set PY=C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe
if not exist "%PY%" (
  for /f "delims=" %%i in ('py -3.10 -c "import sys; print(sys.executable)" 2^>nul') do set PY=%%i
)

echo === nvidia-smi ===
nvidia-smi
if errorlevel 1 (
  echo nvidia-smi failed — install NVIDIA driver first.
  goto :cudnn
)

echo.
echo === nvcc --version ===
nvcc --version 2>nul
if errorlevel 1 echo nvcc not on PATH ^(CUDA toolkit may still be installed^)

:cudnn
echo.
echo === Looking for cudnn64_8.dll ^(required by paddlepaddle-gpu 2.6.2 / CUDA 11.8^) ===
where cudnn64_8.dll 2>nul
if errorlevel 1 (
  echo NOT FOUND on PATH.
  echo.
  echo FIX:
  echo  1. Download cuDNN 8.x for CUDA 11.8 from NVIDIA ^(needs free NVIDIA account^):
  echo     https://developer.nvidia.com/cudnn-downloads
  echo  2. Extract and copy:
  echo       bin\cudnn64_8.dll  -^>  C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\
  echo       include\*.h        -^>  ...\CUDA\v11.8\include\
  echo       lib\*.lib          -^>  ...\CUDA\v11.8\lib\x64\
  echo  3. Ensure this is on system PATH:
  echo       C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin
  echo  4. Open a NEW terminal, re-run this script, then restart uvicorn.
  echo.
  echo Ignore any paddle message about CUDA 10.0 / cudnn-10.0 — that text is outdated.
  echo You need cuDNN 8 for CUDA 11.8 ^(cudnn64_8.dll^), matching Runtime API 11.8.
) else (
  echo Found cudnn64_8.dll on PATH — good.
)

echo.
echo === Paddle GPU check ===
"%PY%" -c "import paddle; print('paddle', paddle.__version__); print('compiled_with_cuda', paddle.device.is_compiled_with_cuda());\nimport os\ntry:\n paddle.set_device('gpu:0'); paddle.zeros([1]); print('gpu_init', 'OK')\nexcept Exception as e:\n print('gpu_init FAILED:', e)"
if errorlevel 1 (
  echo Paddle import/init failed.
)

echo.
echo Tip: until gpu_init OK, OCR stays on CPU. Higher DPI/batch on CPU makes parses SLOWER.
pause
