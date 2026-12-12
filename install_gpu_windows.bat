@echo off
REM Install Paddle GPU stack for InvoiceOCR on Windows + Python 3.10
REM Keeps paddleocr==2.7.3; swaps CPU paddlepaddle for paddlepaddle-gpu 2.6.2 (CUDA 11.8)
cd /d "%~dp0"

set PY=C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe
if not exist "%PY%" (
  for /f "delims=" %%i in ('py -3.10 -c "import sys; print(sys.executable)" 2^>nul') do set PY=%%i
)
if not exist "%PY%" (
  echo Python 3.10 not found. Install Python 3.10.x, then re-run.
  exit /b 1
)

echo Using: %PY%
"%PY%" --version

echo.
echo Uninstalling CPU paddlepaddle if present...
"%PY%" -m pip uninstall -y paddlepaddle paddlepaddle-gpu 2>nul

echo.
echo Installing paddlepaddle-gpu==2.6.2 ^(CUDA 11.8 wheel^)...
"%PY%" -m pip install paddlepaddle-gpu==2.6.2 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
if errorlevel 1 (
  echo Official cu118 index failed — trying PyPI paddlepaddle-gpu==2.6.2 ...
  "%PY%" -m pip install paddlepaddle-gpu==2.6.2
)

echo.
echo Reinstalling project deps ^(paddleocr stays 2.7.3^)...
"%PY%" -m pip install -r requirements-gpu.txt

echo.
echo Verifying GPU...
"%PY%" -c "import paddle; print('paddle', paddle.__version__); print('compiled_with_cuda', paddle.device.is_compiled_with_cuda()); print('gpus', paddle.device.cuda.device_count() if paddle.device.is_compiled_with_cuda() else 0)"

echo.
echo IMPORTANT: paddlepaddle-gpu also needs cuDNN 8 ^(cudnn64_8.dll^) for CUDA 11.8.
echo If startup says cudnn64_8.dll error code 126, run check_gpu.bat and install cuDNN.
echo Do NOT use CUDA 10.0 cuDNN — that message from Paddle is outdated.
echo.
echo Done. Next: check_gpu.bat  then  start_ocr_windows_gpu.bat
pause
