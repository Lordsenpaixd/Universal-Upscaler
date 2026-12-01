<#
  Abre o app WinUI e confere se ele continua aberto (pega falhas de XAML/recursos que
  só aparecem em tempo de execução). Também roda o autodiagnóstico do XAML.
#>
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = "Stop"
$log = Join-Path $env:LOCALAPPDATA "UniversalUpscaler\logs\winui-crash.log"

# 1) Autodiagnóstico do XAML (linha/posição de erros)
Remove-Item $log -ErrorAction SilentlyContinue
$env:UU_XAML_SELFTEST = "1"
$p = Start-Process -FilePath $Exe -PassThru
$p.WaitForExit(60000) | Out-Null
Remove-Item Env:UU_XAML_SELFTEST
$selftest = if (Test-Path $log) { Get-Content $log -Raw } else { "" }
if ($selftest -notmatch "XAML-SELFTEST OK") {
    "::error::Autodiagnóstico do XAML falhou"
    $selftest -split "`n" | Select-Object -First 15 | ForEach-Object { "::error::$($_ -replace '%','%25')" }
    exit 1
}

# 2) O app precisa continuar aberto
Remove-Item $log -ErrorAction SilentlyContinue
$since = Get-Date
$p = Start-Process -FilePath $Exe -PassThru
Start-Sleep -Seconds 20
if ($p.HasExited) {
    "::error::O app fechou sozinho (código $($p.ExitCode))"
    if (Test-Path $log) { Get-Content $log | Select-Object -First 30 | ForEach-Object { "::error::$($_ -replace '%','%25')" } }
    Get-WinEvent -FilterHashtable @{LogName = 'Application'; Level = 2; StartTime = $since } -ErrorAction SilentlyContinue |
        Select-Object -First 4 | ForEach-Object { "::error::[$($_.ProviderName)] $($_.Message -replace '%','%25' -replace "`r?`n",' | ')" }
    exit 1
}
"::notice::App aberto e respondendo após 20 s (janela: '$($p.MainWindowTitle)')"
Stop-Process -Id $p.Id -Force
