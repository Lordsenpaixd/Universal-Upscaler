@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Execute install.bat primeiro.
  pause
  exit /b 1
)
rem Interface WinUI 3 (nativa) quando compilada; senao, a interface PySide6.
if exist "app\UniversalUpscaler.exe" (
  start "" "app\UniversalUpscaler.exe"
) else (
  start "" ".venv\Scripts\pythonw.exe" -m universal_upscaler.gui
)
