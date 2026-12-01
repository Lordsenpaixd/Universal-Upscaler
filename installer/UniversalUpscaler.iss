; Instalador do Universal Upscaler (Inno Setup 6+)
; Compilado por installer\package.ps1:  ISCC /DAppVersion=1.0.0 /DSourceDir=... /DOutputDir=...

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\UniversalUpscaler"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{8F3A2C61-5B7E-4E2D-9A41-2C7D0B6E9F15}
AppName=Universal Upscaler
AppVersion={#AppVersion}
AppVerName=Universal Upscaler {#AppVersion}
AppPublisher=Universal Upscaler
AppPublisherURL=https://github.com/Lordsenpaixd/Universal-Upscaler
AppSupportURL=https://github.com/Lordsenpaixd/Universal-Upscaler/issues
; Instalação por usuário: sem administrador, e o ambiente Python fica gravável
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\UniversalUpscaler
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 11 24H2+ (o próprio programa exige 26H2 e RTX 4060 ao iniciar)
MinVersion=10.0.26100
OutputDir={#OutputDir}
OutputBaseFilename=UniversalUpscaler-Setup-{#AppVersion}
SetupIconFile={#SourceDir}\assets\app.ico
UninstallDisplayIcon={app}\app\UniversalUpscaler.exe
UninstallDisplayName=Universal Upscaler
LicenseFile={#SourceDir}\LICENSE
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Tasks]
Name: "deps"; Description: "Baixar e instalar os componentes agora (PyTorch CUDA, TensorRT, FFmpeg e modelos — vários GB)"
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Universal Upscaler"; Filename: "{app}\app\UniversalUpscaler.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Universal Upscaler"; Filename: "{app}\app\UniversalUpscaler.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install.ps1"" -FromSetup"; WorkingDir: "{app}"; StatusMsg: "Instalando os componentes (pode levar de 10 a 30 minutos)..."; Flags: waituntilterminated; Tasks: deps
Filename: "{app}\app\UniversalUpscaler.exe"; Description: "Abrir o Universal Upscaler"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; ambiente Python e caches criados após a instalação
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\universal_upscaler"
Type: filesandordirs; Name: "{app}\*.egg-info"
Type: dirifempty; Name: "{app}"
