; Inno Setup script.  Build with:  iscc /DAppVersion=0.1.0 packaging\installer.iss
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
[Setup]
AppId={{6E0F6C0B-4C27-4D0C-9A8E-6D1C2B7F52A1}
AppName=NewMotion
AppVersion={#AppVersion}
DefaultDirName={autopf}\NewMotion
DefaultGroupName=NewMotion
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=NewMotion-Setup
SetupIconFile=newmotion.ico
UninstallDisplayIcon={app}\NewMotion.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes
[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"
[Files]
Source: "..\dist\NewMotion\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\NewMotion"; Filename: "{app}\NewMotion.exe"
Name: "{autodesktop}\NewMotion"; Filename: "{app}\NewMotion.exe"; Tasks: desktopicon
[Registry]
Root: HKA; Subkey: "Software\Classes\.nmproj"; ValueType: string; ValueData: "NewMotion.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\NewMotion.Project"; ValueType: string; ValueData: "NewMotion project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\NewMotion.Project\shell\open\command"; ValueType: string; ValueData: """{app}\NewMotion.exe"" ""%1"""
[Run]
Filename: "{app}\NewMotion.exe"; Description: "Start NewMotion"; Flags: nowait postinstall skipifsilent
