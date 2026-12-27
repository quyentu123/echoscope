@echo off
chcp 65001 >nul
title EchoScope
cd /d "%~dp0Source"
if exist "venv\.da_cai" goto chay
echo [1/2] Tao moi truong Python...
if not exist "venv\Scripts\python.exe" (
  py -3 -m venv venv 2>nul || python -m venv venv
)
if not exist "venv\Scripts\python.exe" (
  echo Khong tim thay Python. Hay cai Python 3.10 tro len roi chay lai.
  pause
  exit /b 1
)
echo [2/2] Cai thu vien, lan dau co the mat nhieu phut...
"venv\Scripts\python.exe" -m pip install --upgrade pip
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Cai thu vien bi loi. Kiem tra mang roi chay lai tep nay.
  pause
  exit /b 1
)
"venv\Scripts\python.exe" -m pip install infomap
if errorlevel 1 echo Khong cai duoc infomap, phuong phap INF se ghi Khong ap dung.
echo xong> "venv\.da_cai"
:chay
echo Mo trinh duyet tai http://127.0.0.1:5000 , bam Ctrl+C de dung.
start "" cmd /c "timeout /t 12 >nul & start http://127.0.0.1:5000"
"venv\Scripts\python.exe" app\app.py
pause
