@echo off
rem Low-data version of run_speech_benchmarks.bat (about 0.9 GB to download instead of about 2.5 GB).
rem Skips Whisper small.en, Titanet-large and the AMI meetings (run those later on wifi with run_diarization_bench.bat).
rem Already-downloaded files are reused. Logs: streaming_run.log and diarization_run.log.
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
call .venv\Scripts\activate.bat

echo [%date% %time%] start (light) > streaming_run.log
python scripts\streaming_bench.py --extra-model "" >> streaming_run.log 2>&1
echo [%date% %time%] ALL DONE >> streaming_run.log

echo [%date% %time%] start (light) > diarization_run.log
python scripts\diarization_bench.py --ami 0 --embeddings titanet-small,wespeaker-resnet34,wespeaker-campplus >> diarization_run.log 2>&1
echo [%date% %time%] ALL DONE >> diarization_run.log

echo.
echo Finished. Results: benchmarks\streaming\RESULTS.md and benchmarks\diarization\RESULTS.md
pause
