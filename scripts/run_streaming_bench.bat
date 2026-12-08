@echo off
rem One-click streaming ASR benchmark. Logs to streaming_run.log in the repo folder.
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set LOG=streaming_run.log

echo [%date% %time%] start > %LOG%
call .venv\Scripts\activate.bat >> %LOG% 2>&1

echo [%date% %time%] PHASE 1/3 install soundfile, sentencepiece >> %LOG%
python -m pip install -q -e ".[bench]" sentencepiece >> %LOG% 2>&1

echo [%date% %time%] PHASE 2/3 install torch + torchaudio 2.5.1 CPU for the Emformer model (about 250 MB) >> %LOG%
python -m pip install -q torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu >> %LOG% 2>&1

echo [%date% %time%] PHASE 3/3 streaming benchmark (Whisper base.en + small.en, Emformer RNN-T) >> %LOG%
python scripts\streaming_bench.py >> %LOG% 2>&1

echo [%date% %time%] ALL DONE >> %LOG%
echo.
echo Finished. Results: benchmarks\streaming\RESULTS.md   Log: %LOG%
pause
