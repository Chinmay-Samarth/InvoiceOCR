@echo off
REM Inspect NVIDIA / CUDA / Paddle GPU readiness on Windows Server
cd /d "%~dp0"

echo === nvidia-smi ===
nvidia-smi
if errorlevel 1 (
  echo nvidia-smi failed — install NVIDIA driver first.
  goto :paddle
)

echo.
echo === nvcc --version (CUDA toolkit, optional) ===
nvcc --version 2>nul
if errorlevel 1 echo nvcc not on PATH ^(driver CUDA version from nvidia-smi is enough for inference^)

:paddle
echo.
echo === Paddle GPU check ===
"C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe" -c "import paddle; print('paddle', paddle.__version__); print('compiled_with_cuda', paddle.device.is_compiled_with_cuda()); print('device_count', paddle.device.cuda.device_count() if paddle.device.is_compiled_with_cuda() else 0)"
if errorlevel 1 (
  echo Paddle import failed. Install paddlepaddle-gpu — see install_gpu_windows.bat
)

echo.
echo Tip: for paddlepaddle-gpu 2.6.2 on Windows, prefer CUDA 11.8 toolkit.
echo If nvidia-smi shows CUDA 12.x, the driver can still run a CUDA 11.8 Paddle build.
pause
