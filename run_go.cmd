@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "RUNNER=python"
if defined VIRTUAL_ENV set "RUNNER=%VIRTUAL_ENV%\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "RUNNER=%CD%\.venv\Scripts\python.exe"
if defined HW4_PYTHON set "RUNNER=%HW4_PYTHON%"
"%RUNNER%" -c "import matplotlib, scripts.hw3_cascade, scripts.hw3_cloud_literary"
if errorlevel 1 (
  echo Install the dependencies listed in README.md first.
  goto failed
)
"%RUNNER%" -m scripts.hw4_load route %*
if errorlevel 1 goto failed
"%RUNNER%" -m scripts.hw4_plot
if errorlevel 1 goto failed
echo Saved reports\hw4\route.csv, route.md and route.png
exit /b 0
:failed
echo The run did not complete.
exit /b 1
