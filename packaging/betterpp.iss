; Inno Setup 安装包脚本：把 dist\BetterPP（PyInstaller 打好的文件夹）装进
; C:\Program Files\BetterPP（为所有用户）或 %LOCALAPPDATA%\Programs\BetterPP（只为我），
; 建开始菜单（可选桌面）快捷方式和卸载程序。
; 用 tools/build_installer.py 来编译，它会传 /DAppVersion=版本号 /DAppVersionNum=四段数字版本号 /DDistDir=dist 文件夹。

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef AppVersionNum
  #define AppVersionNum "0.0.0.0"
#endif
#ifndef DistDir
  #define DistDir "..\dist"
#endif

[Setup]
; AppId 定了就不要改：升级安装、卸载都靠它认出是同一个程序
AppId={{F391D2FA-5310-4540-8816-CE5A2A0F5E8C}
AppName=BetterPP
AppVersion={#AppVersion}
AppVerName=BetterPP {#AppVersion}
AppPublisher=antece1
AppPublisherURL=https://github.com/antece1/betterPP
AppSupportURL=https://github.com/antece1/betterPP/issues
AppUpdatesURL=https://github.com/antece1/betterPP/releases
; 文件属性里的版本号只能是数字（0.6.0rc1 这种由打包脚本转成 0.6.0.0）
VersionInfoVersion={#AppVersionNum}
; 默认为所有用户装进 Program Files（要管理员）：BetterPP.exe 每次都以管理员运行，装在普通程序也能改的文件夹里，
; 别的程序就能偷换里面的文件、借下一次 UAC 拿到管理员权限。也可以在开头的对话框里选「只为我安装」（不用管理员）。
; 程序本身以管理员运行，所以装在 Program Files 里也写得进设置文件（user\config.json）。
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog commandline
DefaultDirName={autopf}\BetterPP
DisableProgramGroupPage=yes
DefaultGroupName=BetterPP
OutputDir={#DistDir}
OutputBaseFilename=BetterPP-{#AppVersion}-Setup
SetupIconFile=..\src\betterpp\assets\betterpp.ico
UninstallDisplayIcon={app}\BetterPP.exe
UninstallDisplayName=BetterPP {#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0

[Languages]
Name: "chs"; MessagesFile: "ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; 升级时先删掉旧版的程序文件（_internal 里是 Python 和各种库），免得留下旧版本的文件；user 文件夹（设置、日志）不动
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#DistDir}\BetterPP\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\BetterPP"; Filename: "{app}\BetterPP.exe"
Name: "{group}\{cm:UninstallProgram,BetterPP}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\BetterPP"; Filename: "{app}\BetterPP.exe"; Tasks: desktopicon

[Run]
; BetterPP.exe 要管理员（会弹 UAC），所以用 shellexec 启动
Filename: "{app}\BetterPP.exe"; Description: "{cm:LaunchProgram,BetterPP}"; Flags: nowait postinstall skipifsilent shellexec

; 卸载时不删程序文件夹里运行时生成的 user 文件夹（设置、日志），重装后设置还在；要彻底删就手动删掉这个文件夹

[Code]
// BetterPP.exe 以管理员运行，安装 / 卸载程序（可能不是管理员）关不掉它，也删不掉它正在用的文件：
// 这时硬装会把旧版删掉一半、新版又装不进去。所以开始前先查有没有 BetterPP 在运行，有就让用户先关掉。
// 用 WMI 按进程名查：不管 BetterPP 是不是管理员都查得到。
function BetterPPRunning(): Boolean;
var
  Locator, Service, Processes: Variant;
begin
  Result := False;
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Processes := Service.ExecQuery('SELECT ProcessId FROM Win32_Process WHERE Name = ''BetterPP.exe'' OR Name = ''BetterPP-cli.exe''');
    Result := Processes.Count > 0;
  except
    // 查不了（WMI 服务坏了等）就当没在运行，不挡住安装
  end;
end;

// 有 BetterPP 在运行时一直问，直到关掉（返回 True）或用户点了「取消」（返回 False）。静默安装时直接当作取消。
function WaitUntilClosed(): Boolean;
begin
  Result := True;
  while BetterPPRunning() do
  begin
    if SuppressibleMsgBox('BetterPP 正在运行。请先关掉 BetterPP 窗口，再点「重试」。', mbError, MB_RETRYCANCEL, IDCANCEL) = IDCANCEL then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not WaitUntilClosed() then
    Result := 'BetterPP 正在运行，没有安装。关掉 BetterPP 后再运行一次安装程序。';
end;

function InitializeUninstall(): Boolean;
begin
  Result := WaitUntilClosed();
end;
