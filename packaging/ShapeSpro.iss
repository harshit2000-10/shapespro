; Inno Setup script. Compile with:  ISCC packaging\ShapeSpro.iss /DAppVersion=1.19.0
; Input: build\dist\ShapeSpro (PyInstaller one-folder output).  Output: build\installer\ShapeSpro-Setup-<version>.exe
#ifndef AppVersion
  #define AppVersion "1.19.0"
#endif

[Setup]
AppId={{6F1A0C52-3B7E-4C57-9E0B-5A9D2B1C7E31}
AppName=ShapeSpro
AppVersion={#AppVersion}
AppVerName=ShapeSpro {#AppVersion}
AppPublisher=ShapeSpro
DefaultDirName={autopf}\ShapeSpro
DefaultGroupName=ShapeSpro
UninstallDisplayIcon={app}\ShapeSpro.exe
SetupIconFile=..\web\assets\ShapeSpro.ico
OutputDir=..\build\installer
OutputBaseFilename=ShapeSpro-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
DisableProgramGroupPage=yes
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "stlassoc"; Description: "Open .stl files with ShapeSpro (adds an 'Open with' entry)"; GroupDescription: "File types:"; Flags: unchecked

[InstallDelete]
; an upgrade replaces the program files completely, so modules removed in a newer version (old web pages, solvers)
; do not stay behind in the install folder; user data (Documents\ShapeSpro, %LOCALAPPDATA%\ShapeSpro) is not touched
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\build\dist\ShapeSpro\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\ShapeSpro"; Filename: "{app}\ShapeSpro.exe"
Name: "{autodesktop}\ShapeSpro"; Filename: "{app}\ShapeSpro.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.stl\OpenWithProgids"; ValueType: string; ValueName: "ShapeSpro.stl"; ValueData: ""; Flags: uninsdeletevalue; Tasks: stlassoc
Root: HKA; Subkey: "Software\Classes\ShapeSpro.stl"; ValueType: string; ValueData: "STL mesh (ShapeSpro)"; Flags: uninsdeletekey; Tasks: stlassoc
Root: HKA; Subkey: "Software\Classes\ShapeSpro.stl\DefaultIcon"; ValueType: string; ValueData: "{app}\ShapeSpro.exe,0"; Tasks: stlassoc
Root: HKA; Subkey: "Software\Classes\ShapeSpro.stl\shell\open\command"; ValueType: string; ValueData: """{app}\ShapeSpro.exe"" ""%1"""; Tasks: stlassoc

[Run]
Filename: "{app}\ShapeSpro.exe"; Description: "Launch ShapeSpro"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; user data (Documents\ShapeSpro) is deliberately kept
Type: filesandordirs; Name: "{localappdata}\ShapeSpro\window"
