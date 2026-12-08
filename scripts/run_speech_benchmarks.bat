@echo off
rem Runs both speech benchmarks one after the other: streaming ASR, then speaker diarization.
rem Logs: streaming_run.log and diarization_run.log in the repo folder. Leave it running (2-4 hours).
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
call .venv\Scripts\activate.bat

echo [%date% %time%] start > streaming_run.log
echo [%date% %time%] PHASE 1/3 install soundfile, sentencepiece >> streaming_run.log
python -m pip install -q -e ".[bench,diarization]" sentencepiece >> streaming_run.log 2>&1
echo [%date% %time%] PHASE 2/3 install torch + torchaudio 2.5.1 CPU for the Emformer model (about 250 MB) >> streaming_run.log
python -m pip install -q torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu >> streaming_run.log 2>&1
echo [%date% %time%] PHASE 3/3 streaming benchmark >> streaming_run.log
python scripts\streaming_bench.py >> streaming_run.log 2>&1
echo [%date% %time%] ALL DONE >> streaming_run.log

echo [%date% %time%] start > diarization_run.log
python scripts\diarization_bench.py >> diarization_run.log 2>&1
echo [%date% %time%] ALL DONE >> diarization_run.log

echo.
echo Finished. Results: benchmarks\streaming\RESULTS.md and benchmarks\diarization\RESULTS.md
pause
