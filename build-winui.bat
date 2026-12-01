@echo off
setlocal
cd /d "%~dp0"
rem Compila a interface WinUI 3 em app\UniversalUpscaler.exe (requer .NET 10 SDK)
set "DOTNET=dotnet"
where dotnet >nul 2>nul
if errorlevel 1 (
  rem PATH desatualizado logo apos o winget: procura no local padrao
  if exist "%ProgramFiles%\dotnet\dotnet.exe" (set "DOTNET=%ProgramFiles%\dotnet\dotnet.exe") else (
    echo .NET SDK nao encontrado. Instalando o .NET 10 SDK via winget...
    winget install --id Microsoft.DotNet.SDK.10 -e --accept-source-agreements --accept-package-agreements
    if exist "%ProgramFiles%\dotnet\dotnet.exe" (set "DOTNET=%ProgramFiles%\dotnet\dotnet.exe") else (
      echo Nao foi possivel instalar o .NET SDK. Reinicie o PC e rode este arquivo de novo.
      if /i not "%~1"=="nopause" pause
      exit /b 1
    )
  )
)
"%DOTNET%" --list-sdks | findstr /b "10. 11." >nul
if errorlevel 1 (
  echo Instalando o .NET 10 SDK via winget...
  winget install --id Microsoft.DotNet.SDK.10 -e --accept-source-agreements --accept-package-agreements
)
"%DOTNET%" publish "winui\UniversalUpscaler.WinUI\UniversalUpscaler.WinUI.csproj" -c Release -r win-x64 -o "app" --nologo
set ERR=%ERRORLEVEL%
if %ERR%==0 (echo. & echo Interface WinUI 3 pronta: app\UniversalUpscaler.exe) else (echo. & echo ERRO na compilacao ^(codigo %ERR%^). Envie um print desta janela.)
if /i not "%~1"=="nopause" pause
exit /b %ERR%
