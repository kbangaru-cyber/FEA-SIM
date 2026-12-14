@echo off
rem Trains geo8 (geometry in all 8 blocks, as in the paper) for a fair comparison with geo1:
rem same 100-epoch learning-rate plan, stopped after 23 epochs (276552 updates) like geo1.
rem Run it again after a stop: it continues from the last finished epoch.
rem One loader process keeps memory use low on this PC.
cd /d "%~dp0"
if not exist runs mkdir runs
set PYTHONUNBUFFERED=1
.venv\Scripts\python.exe sdf_cache.py >> runs\sdf_cache.log 2>&1 || exit /b 1
.venv\Scripts\python.exe train.py --variant geo8 --epochs 100 --max-steps 276552 --workers 1 >> runs\geo8_train.log 2>&1
