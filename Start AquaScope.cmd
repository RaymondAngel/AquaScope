@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. Follow README.md to set up AquaScope first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
