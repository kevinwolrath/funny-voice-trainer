@echo off
setlocal
cd /d "%~dp0"
title Funny Voice Trainer
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo Setting up for the first time...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist "%PY%" (
  echo.
  echo Python was not found. Install Python 3.11 or newer from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH", then run this again.
  goto failed
)
"%PY%" -c "import sys; sys.exit(sys.version_info < (3, 11))"
if errorlevel 1 (
  echo.
  echo Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/,
  echo delete the .venv folder here, then run this again.
  goto failed
)

if exist ".venv\installed.txt" goto run
echo Installing. The first time downloads about 3 GB and can take a while...
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
) else (
  "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu132
)
if errorlevel 1 goto failed
"%PY%" -m pip install -e ".[speech,web]"
if errorlevel 1 goto failed
"%PY%" -c "import torch; print('Graphics card ready: ' + torch.cuda.get_device_name() if torch.cuda.is_available() else 'NOTE: training will use the processor, which is very slow. If this computer has an NVIDIA card, update its driver.')"
echo done> ".venv\installed.txt"

:run
"%PY%" voice.py web
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Something went wrong. The messages above say what.
pause
exit /b 1
