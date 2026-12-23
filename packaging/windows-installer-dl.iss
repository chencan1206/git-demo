; Inno Setup script — DL edition (PyTorch bundled, one-dir build).
; Requires: dist\PHS-Studio\PHS-Studio.exe  (PHS_DL=1 pyinstaller build)
; Build:    ISCC.exe /DAppVersion=1.0.19 packaging\windows-installer-dl.iss
;
; 独立的 AppId + 独立安装目录：与标准版并存，不会互相覆盖。

#define AppName "PHS Studio DL"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#define AppPublisher "PHS Team"
#define AppExe "PHS-Studio.exe"

[Setup]
AppId={{B73C5D14-9E2A-4F61-8C57-2A9D6E4F8B31}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\PHS Studio DL
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=PHS-Studio-{#AppVersion}-windows-dl-installer
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
; 解压后约 2.5 GB，安装时提示需要的磁盘空间
ExtraDiskSpaceRequired=0

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\PHS-Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\卸载 {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "启动 {#AppName}"; Flags: nowait postinstall skipifsilent
