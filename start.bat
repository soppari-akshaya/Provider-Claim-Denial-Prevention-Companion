@echo off
cd /d %~dp0backend
if not exist ..\.venv\Scripts\python.exe (
  echo Creating virtual environment...
  py -m venv ..\.venv
)
call ..\.venv\Scripts\python.exe -m pip install -r requirements.txt
call ..\.venv\Scripts\python.exe scripts\train_model.py
call ..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
