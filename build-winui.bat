@echo off
setlocal
cd /d "%~dp0"
rem Compila a interface WinUI 3 em app\UniversalUpscaler.exe (requer .NET 10 SDK)
where dotnet >nul 2>nul
if errorlevel 1 (
  echo .NET SDK nao encontrado. Instale com: winget install Microsoft.DotNet.SDK.10
  if /i not "%~1"=="nopause" pause
  exit /b 1
)
dotnet publish "winui\UniversalUpscaler.WinUI\UniversalUpscaler.WinUI.csproj" -c Release -r win-x64 -o "app" --nologo
set ERR=%ERRORLEVEL%
if %ERR%==0 (echo. & echo Interface WinUI 3 pronta: app\UniversalUpscaler.exe)
if /i not "%~1"=="nopause" pause
exit /b %ERR%
