#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef AppVariantLabel
  #define AppVariantLabel "Lite"
#endif
#ifndef BundleDir
  #define BundleDir "..\..\dist\ai-cover-workflow-lite"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\desktop-dist"
#endif
#ifndef OutputBaseFilename
  #define OutputBaseFilename "ai-cover-workflow-lite-setup"
#endif

[Setup]
AppId={{8D6E4A7B-41E7-4A84-9F1C-5C9A8033B021}
AppName=AI Cover Workflow ({#AppVariantLabel})
AppVersion={#AppVersion}
AppPublisher=pingshazikdjnd
AppPublisherURL=https://github.com/pingshazikdjnd/ai-cover-workflow
DefaultDirName={localappdata}\Programs\AI Cover Workflow
DefaultGroupName=AI Cover Workflow
AllowNoIcons=yes
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\AI Cover Workflow"; Filename: "{app}\ai-cover-workflow.exe"
Name: "{group}\{cm:UninstallProgram,AI Cover Workflow}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\AI Cover Workflow"; Filename: "{app}\ai-cover-workflow.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ai-cover-workflow.exe"; Description: "{cm:LaunchProgram,AI Cover Workflow}"; Flags: nowait postinstall skipifsilent
