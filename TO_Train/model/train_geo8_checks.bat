@echo off
rem Trains geo8 like train_geo8.bat (100-epoch learning-rate plan, stopped after 23 epochs = 276552 updates),
rem but pauses every 3 epochs to test the model on DeepJEB++ test and SimJEB, then continues.
rem 12024 updates per epoch. Each stage resumes from last.pt; a finished stage is skipped on a rerun.
rem Results: runs\geo8_sdf_q4096_s20261003\test_epochNN, and test_best at the end.
cd /d "%~dp0"
if not exist runs mkdir runs
set PYTHONUNBUFFERED=1
set RUN=runs\geo8_sdf_q4096_s20261003
.venv\Scripts\python.exe sdf_cache.py >> runs\sdf_cache.log 2>&1 || exit /b 1
call :stage 60120 05 || exit /b 1
call :stage 96192 08 || exit /b 1
call :stage 132264 11 || exit /b 1
call :stage 168336 14 || exit /b 1
call :stage 204408 17 || exit /b 1
call :stage 240480 20 || exit /b 1
call :stage 276552 23 || exit /b 1
.venv\Scripts\python.exe test.py --run %RUN% --which best --out %RUN%\test_best --workers 1 >> runs\geo8_test.log 2>&1
exit /b 0

:stage
if exist %RUN%\test_epoch%2\results.json exit /b 0
.venv\Scripts\python.exe train.py --variant geo8 --epochs 100 --max-steps %1 --workers 1 >> runs\geo8_train.log 2>&1 || exit /b 1
.venv\Scripts\python.exe test.py --run %RUN% --which last --out %RUN%\test_epoch%2 --workers 1 >> runs\geo8_test.log 2>&1
exit /b 0
