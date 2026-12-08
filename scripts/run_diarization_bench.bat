@echo off
rem Speaker diarization benchmark: LibriSpeech conversations + AMI meetings.
rem Downloads LibriSpeech test-clean (346 MB), the 16 AMI test meetings (~1 GB) and the ONNX models (~150 MB).
rem Logs to diarization_run.log in the repo folder. Takes 1-3 hours on a laptop CPU.
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set LOG=diarization_run.log

echo [%date% %time%] start > %LOG%
call .venv\Scripts\activate.bat >> %LOG% 2>&1

echo [%date% %time%] PHASE 1/2 install sherpa-onnx, scipy >> %LOG%
python -m pip install -q -e ".[bench,diarization]" >> %LOG% 2>&1

echo [%date% %time%] PHASE 2/2 diarization benchmark >> %LOG%
python scripts\diarization_bench.py >> %LOG% 2>&1

echo [%date% %time%] ALL DONE >> %LOG%
echo.
echo Finished. Results: benchmarks\diarization\RESULTS.md   Log: %LOG%
pause
