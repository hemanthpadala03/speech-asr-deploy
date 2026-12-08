@echo off
rem Downloads everything the speech benchmarks need, right now.
rem Safe to run while the benchmark window is open. Run it again to retry anything that failed.
rem Log: prefetch_<number>.log in the repo folder (a new file each run).
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set LOG=prefetch_%RANDOM%.log
call .venv\Scripts\activate.bat
python scripts\prefetch_all.py > %LOG% 2>&1
type %LOG%
echo.
echo Done. Close this window.
pause
