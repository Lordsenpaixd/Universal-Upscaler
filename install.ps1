<#
  Universal Upscaler - instalador para Windows 11 26H2 + NVIDIA RTX 4060.

  Uso:  clique duas vezes em install.bat
        ou: powershell -ExecutionPolicy Bypass -File install.ps1 [-NoTensorRT] [-SkipModels]
#>
param(
    [switch]$NoTensorRT,
    [switch]$SkipModels,
    [switch]$NoWinUI,
    # Executado pelo instalador (.exe): mantém a janela aberta ao final para leitura
    [switch]$FromSetup
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location -Path $PSScriptRoot

$TorchIndex = "https://download.pytorch.org/whl/cu132"   # PyTorch + CUDA 13.2 (sm_89 incluso)
$MinDriver  = 580                                         # CUDA 13.x exige driver R580+

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Fail($msg) {
    Write-Host "`n[ERRO] $msg" -ForegroundColor Red
    if ($FromSetup) { Read-Host "`nPressione Enter para fechar" | Out-Null }
    exit 1
}

# ---------------------------------------------------------------- Windows 11 26H2
Step "Verificando o Windows"
$cv = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
$build = [int]$cv.CurrentBuildNumber
$display = [string]$cv.DisplayVersion
if ($display -notmatch '^(\d{2})H([12])$') { Fail "Versão do Windows desconhecida ('$display'). Requer Windows 11 26H2." }
$ver = [int]$Matches[1] * 10 + [int]$Matches[2]
if ($build -lt 26100 -or $ver -lt 262) {
    Fail "Windows $display (build $build) não é suportado. Este programa requer Windows 11 26H2 ou superior."
}
Write-Host "Windows 11 $display (build $build.$($cv.UBR)) OK"

# ---------------------------------------------------------------- GPU + driver
Step "Verificando a GPU NVIDIA"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { Fail "nvidia-smi não encontrado. Instale o driver NVIDIA mais recente (Game Ready/Studio)." }
$gpus = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
$gpu = $gpus | Where-Object { $_ -match 'RTX\s*4060' } | Select-Object -First 1
if (-not $gpu) { Fail "Nenhuma GeForce RTX 4060 encontrada. GPUs: $($gpus -join '; ')" }
$parts = $gpu -split ',\s*'
$driverMajor = [int]($parts[1] -split '\.')[0]
if ($driverMajor -lt $MinDriver) { Fail "Driver $($parts[1]) é antigo. Atualize para a versão $MinDriver ou mais nova." }
Write-Host "GPU: $($parts[0]) | driver $($parts[1]) | $($parts[2]) OK"

# ---------------------------------------------------------------- Python 3.12
Step "Localizando o Python 3.12"
$py = $null
try { & py -3.12 -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-3.12") } } catch {}
if (-not $py) {
    Write-Host "Python 3.12 não encontrado; instalando via winget..."
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements --silent
    $py = @("py", "-3.12")
}

# ---------------------------------------------------------------- venv + dependências
Step "Criando ambiente virtual (.venv)"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $py[0] $py[1] -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail "Falha ao criar o ambiente virtual." }
}
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip wheel | Out-Null

Step "Instalando PyTorch com CUDA ($TorchIndex)"
& $vpy -m pip install --upgrade torch --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { Fail "Falha ao instalar o PyTorch." }
# O spandrel depende do torchvision: instala a variante CUDA correspondente.
& $vpy -m pip install --upgrade torchvision --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { Fail "Falha ao instalar o torchvision." }

Step "Instalando o Universal Upscaler"
$extras = if ($NoTensorRT) { "gui" } else { "gui,tensorrt" }
& $vpy -m pip install -e ".[$extras]" --extra-index-url https://pypi.nvidia.com
if ($LASTEXITCODE -ne 0) {
    if (-not $NoTensorRT) {
        Write-Host "TensorRT não pôde ser instalado; continuando só com PyTorch CUDA." -ForegroundColor Yellow
        & $vpy -m pip install -e ".[gui]"
        if ($LASTEXITCODE -ne 0) { Fail "Falha ao instalar o pacote." }
    } else { Fail "Falha ao instalar o pacote." }
}

# ---------------------------------------------------------------- FFmpeg (NVENC/NVDEC)
Step "Verificando FFmpeg"
# Usa um FFmpeg já instalado (PATH, winget, scoop, choco) ou baixa uma versão portátil
# verificada por SHA-256 para %LOCALAPPDATA%\UniversalUpscaler\ffmpeg (sem depender do PATH).
& $vpy -m universal_upscaler --install-ffmpeg
if ($LASTEXITCODE -ne 0) {
    Write-Host "Download direto falhou; tentando via winget..." -ForegroundColor Yellow
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements --silent
}

# ---------------------------------------------------------------- interface WinUI 3
$prebuilt = Test-Path (Join-Path $PSScriptRoot "app\UniversalUpscaler.exe")
if ($prebuilt -and -not (Test-Path (Join-Path $PSScriptRoot "winui"))) {
    Write-Host "`nInterface WinUI 3 já incluída (versão de release)."
} elseif (-not $NoWinUI) {
    Step "Compilando a interface WinUI 3"
    $hasSdk = $false
    try { $hasSdk = [bool]((& dotnet --list-sdks 2>$null) -match '^10\.') } catch {}
    if (-not $hasSdk) {
        Write-Host "Instalando o .NET 10 SDK via winget..."
        winget install --id Microsoft.DotNet.SDK.10 -e --accept-source-agreements --accept-package-agreements --silent
        $env:PATH = "$env:ProgramFiles\dotnet;$env:PATH"
    }
    & "$PSScriptRoot\build-winui.bat" nopause
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Não foi possível compilar a WinUI 3; a interface PySide6 será usada." -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------- modelos
if (-not $SkipModels) {
    Step "Baixando modelos gratuitos (Real-ESRGAN, ~230 MB)"
    & $vpy -m universal_upscaler --download-models
    if ($LASTEXITCODE -ne 0) { Write-Host "Falha no download; os modelos serão baixados no primeiro uso." -ForegroundColor Yellow }
}

Step "Diagnóstico"
& $vpy -m universal_upscaler --check

Write-Host "`nInstalação concluída!" -ForegroundColor Green
Write-Host "  Interface gráfica : UniversalUpscaler.bat (WinUI 3; recompile com build-winui.bat)"
Write-Host "  Linha de comando  : uupscale.bat arquivo.mkv --res 2160p"
Write-Host "Dica: Painel de Controle NVIDIA > Configurações 3D > 'CUDA - Política de fallback de memória do sistema' = 'Preferir sem fallback' para python.exe"
if ($FromSetup) {
    Write-Host "`nTudo pronto. Esta janela fecha em 10 segundos..." -ForegroundColor Green
    Start-Sleep -Seconds 10
}
