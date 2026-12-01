<#
  Empacota o Universal Upscaler para distribuição (usado pelo CI e pelo workflow de release).
    dist\UniversalUpscaler\                       pasta pronta (app WinUI compilado + motor Python)
    dist\UniversalUpscaler-<versão>-win-x64.zip  versão portátil
    dist\UniversalUpscaler-Setup-<versão>.exe     instalador (Inno Setup)
  Uso: powershell -File installer\package.ps1 -Version 1.0.0
#>
param(
    [string]$Version = "0.0.0",
    [string]$OutDir = "dist",
    [switch]$NoInstaller
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$OutDir = [IO.Path]::GetFullPath((Join-Path $root $OutDir))
$stage = Join-Path $OutDir "UniversalUpscaler"

function Annotate-Errors($log) {
    Get-Content $log | Where-Object { $_ -match '(?i)\berror\b' } | Select-Object -Unique -First 40 |
        ForEach-Object { "::error::$($_ -replace '%', '%25')" }
}

if (Test-Path $OutDir) { Remove-Item $OutDir -Recurse -Force }
New-Item -ItemType Directory -Path $stage | Out-Null

# 1) Interface WinUI 3 (self-contained: não exige .NET nem Windows App SDK instalados)
Write-Host "==> Compilando a interface WinUI 3 ($Version)"
$log = Join-Path $OutDir "build.log"
dotnet publish (Join-Path $root "winui\UniversalUpscaler.WinUI\UniversalUpscaler.WinUI.csproj") `
    -c Release -r win-x64 -o (Join-Path $stage "app") "-p:Version=$Version" -clp:NoSummary 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { Annotate-Errors $log; exit $LASTEXITCODE }

# 2) Motor Python + scripts
Write-Host "==> Copiando o motor Python"
Copy-Item (Join-Path $root "universal_upscaler") (Join-Path $stage "universal_upscaler") -Recurse
Get-ChildItem $stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Copy-Item (Join-Path $root "assets") (Join-Path $stage "assets") -Recurse
foreach ($f in "install.ps1", "install.bat", "UniversalUpscaler.bat", "uupscale.bat", "pyproject.toml", "README.md", "LICENSE") {
    Copy-Item (Join-Path $root $f) $stage
}

# 3) ZIP portátil
$zip = Join-Path $OutDir "UniversalUpscaler-$Version-win-x64.zip"
Write-Host "==> Gerando $zip"
Compress-Archive -Path $stage -DestinationPath $zip -CompressionLevel Optimal

# 4) Instalador
if (-not $NoInstaller) {
    $iscc = Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
    if (-not $iscc) {
        $iscc = Get-ChildItem "${env:ProgramFiles(x86)}\Inno Setup *\ISCC.exe", "$env:ProgramFiles\Inno Setup *\ISCC.exe" -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $iscc) {
        Write-Host "==> Instalando o Inno Setup"
        choco install innosetup -y --no-progress | Out-Null
        $iscc = Get-ChildItem "${env:ProgramFiles(x86)}\Inno Setup *\ISCC.exe", "$env:ProgramFiles\Inno Setup *\ISCC.exe" -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $iscc) { "::error::Inno Setup (ISCC.exe) não encontrado"; exit 1 }
    Write-Host "==> Gerando o instalador com $iscc"
    $ilog = Join-Path $OutDir "iscc.log"
    & $iscc /Qp "/DAppVersion=$Version" "/DSourceDir=$stage" "/DOutputDir=$OutDir" (Join-Path $PSScriptRoot "UniversalUpscaler.iss") 2>&1 | Tee-Object -FilePath $ilog
    if ($LASTEXITCODE -ne 0) { Annotate-Errors $ilog; exit $LASTEXITCODE }
}

Get-ChildItem $OutDir -File | Where-Object { $_.Extension -in ".zip", ".exe" } | ForEach-Object {
    "::notice::$($_.Name): $([math]::Round($_.Length / 1MB, 1)) MB"
}
