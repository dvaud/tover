@echo off
rem Windows: double-click this file to start datagen.
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo First run: installing uv, the tool that manages Python for this app...
  powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
echo Making sure everything is installed (fast after the first time)...
uv sync --extra ml --extra gui --quiet
if errorlevel 1 ( pause & exit /b 1 )
start "" /b cmd /c "timeout /t 4 >nul & start http://localhost:8501"
echo datagen is running at http://localhost:8501  (close this window to stop it)
uv run streamlit run gui/app.py --server.port 8501 --server.headless true
pause
