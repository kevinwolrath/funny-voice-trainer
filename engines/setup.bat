@echo off
rem Installs experimental speech engines, each in its own environment. Usage: setup.bat [qwen3] [f5] [chatterbox] [fish]
setlocal
cd /d "%~dp0"
where uv >nul 2>nul || (echo Install uv first: winget install astral-sh.uv & exit /b 1)
where git >nul 2>nul || (echo Install Git first: winget install Git.Git & exit /b 1)
if "%~1"=="" (set "WANTED=qwen3 f5 chatterbox fish") else set "WANTED=%*"
for %%E in (%WANTED%) do (
  echo Installing %%E. This downloads several GB...
  if not exist "%%E\.venv" uv venv -p 3.11 "%%E\.venv" || exit /b 1
  uv pip install -p "%%E\.venv" --index-strategy unsafe-best-match -r "%%E\requirements.txt" || exit /b 1
  if exist "%%E\source.txt" call :source %%E || exit /b 1
)
echo Done. Restart the website to use them. The first use of an engine downloads its model.
exit /b 0

:source
for /f "tokens=1-3" %%A in (%1\source.txt) do (
  if not exist "%1\vendor\%%B" (
    git clone -q %%A "%1\vendor\%%B" || exit /b 1
    git -C "%1\vendor\%%B" checkout -q %%C || exit /b 1
  )
)
exit /b 0
