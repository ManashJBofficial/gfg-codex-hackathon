#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef BundleDir
  #error BundleDir must point to the verified AskYourFootage onedir build.
#endif
#ifndef ReleaseDir
  #error ReleaseDir must point to the release output folder.
#endif
#ifndef IconFile
  #error IconFile must point to the generated application icon.
#endif
#ifdef CudaBuild
  #define ProductName "AskYourFootage CUDA"
  #define ProductId "{{8086D520-D9CC-4D2A-8C77-9A9FFCF94254}"
  #define SetupSuffix "-cuda"
#else
  #ifdef VulkanBuild
    #define ProductName "AskYourFootage Vulkan"
    #define ProductId "{{68ABCE15-E740-4A6C-A668-5FBB2D88EA03}"
    #define SetupSuffix "-vulkan"
  #else
    #define ProductName "AskYourFootage"
    #define ProductId "{{95D1FAE7-0E55-49DF-A5DF-2F3CA9FA520A}"
    #define SetupSuffix ""
  #endif
#endif

[Setup]
AppId={#ProductId}
AppName={#ProductName}
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\{#ProductName}
DefaultGroupName={#ProductName}
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#ReleaseDir}
OutputBaseFilename=AskYourFootage-Setup-{#AppVersion}{#SetupSuffix}
UninstallDisplayIcon={app}\AskYourFootage.exe
SetupIconFile={#IconFile}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: checkedonce

[Files]
Source: "{#BundleDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#ProductName}"; Filename: "{app}\AskYourFootage.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\{#ProductName}"; Filename: "{app}\AskYourFootage.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\AskYourFootage.exe"; Description: "Launch {#ProductName}"; Flags: nowait postinstall skipifsilent

; Catalogs, settings, DPAPI credentials and models live separately in
; {localappdata}\AskYourFootage and are deliberately preserved by the uninstaller.
