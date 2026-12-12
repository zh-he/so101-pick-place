@echo off
setlocal
set "PYTHONUTF8=1"
python -B "%~dp0so101_review_gui.py" --policy-test --remote-4090
