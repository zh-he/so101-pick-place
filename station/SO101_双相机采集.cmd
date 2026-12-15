@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
if "%~1"=="" (
    python -B "%~dp0so101_review_gui.py" --collect
    exit /b
)
set "RECORDER=%~dp0record_so101.py"
python -B "%RECORDER%" %*
set "RECORD_EXIT=%ERRORLEVEL%"
exit /b %RECORD_EXIT%
