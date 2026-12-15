@echo off
setlocal
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
if defined SO101_STATION_PYTHON goto run
set "SO101_STATION_PYTHON=python"
if exist "%USERPROFILE%\anaconda3\envs\lerobot\python.exe" set "SO101_STATION_PYTHON=%USERPROFILE%\anaconda3\envs\lerobot\python.exe"
:run
"%SO101_STATION_PYTHON%" -B "%~dp0station\so101_review_gui.py" %*
if errorlevel 1 pause
