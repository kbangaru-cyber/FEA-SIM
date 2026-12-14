@echo off
rem Trains geo1: distance stencils first (kept, so only computed once), then the model.
rem Run it again after a stop: it continues from the last finished epoch.
rem One loader process keeps memory use low on this PC.
cd /d "%~dp0"
if not exist runs mkdir runs
set PYTHONUNBUFFERED=1
.venv\Scripts\python.exe sdf_cache.py >> runs\sdf_cache.log 2>&1 || exit /b 1
.venv\Scripts\python.exe train.py --variant geo1 --epochs 100 --workers 1 >> runs\geo1_train.log 2>&1
