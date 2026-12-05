@echo off
rem One-click benchmark run for asrserve. Logs to benchmarks_run.log in this folder.
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set LOG=benchmarks_run.log
set AUDIO=C:\Users\heman\Downloads\resources_RC_Conversation_Sample.mp3

echo [%date% %time%] start > %LOG%
call .venv\Scripts\activate.bat >> %LOG% 2>&1

echo [%date% %time%] PHASE 1/5 install benchmark extras >> %LOG%
python -m pip install -q -e ".[dev,rag,bench]" >> %LOG% 2>&1

where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
  echo [%date% %time%] PHASE 2/5 NVIDIA GPU found, installing CUDA libraries for CTranslate2 >> %LOG%
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> %LOG% 2>&1
  python -m pip install -q nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" >> %LOG% 2>&1
) else (
  echo [%date% %time%] PHASE 2/5 no NVIDIA GPU found, CPU only >> %LOG%
)

echo [%date% %time%] PHASE 3/5 benchmark suite: Whisper, decoding, retrieval, agent >> %LOG%
python scripts\benchmark_suite.py --audio "%AUDIO%" --fresh >> %LOG% 2>&1

echo [%date% %time%] PHASE 4/5 local LLM quantization (llama.cpp, about 5 GB download) >> %LOG%
python -m pip install -q llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu >> %LOG% 2>&1
python scripts\benchmark_suite.py --only llm_quant --llm >> %LOG% 2>&1

echo [%date% %time%] PHASE 5/5 export usage tables >> %LOG%
python scripts\export_usage.py >> %LOG% 2>&1

echo [%date% %time%] ALL DONE >> %LOG%
echo.
echo Finished. Results: benchmarks\RESULTS.md   Log: %LOG%
pause
