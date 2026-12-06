# 在桌面建一个「BetterPP」快捷方式：双击 → 弹 UAC → 以管理员身份打开 BetterPP 窗口（不带黑色命令行窗口）。
# 用法（在项目根目录）：powershell -ExecutionPolicy Bypass -File tools\make_shortcut.ps1
# 先运行过 uv sync --extra ocr，保证 .venv 已经建好。

$root = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) {
    Write-Error "没找到 $pythonw，请先在项目根目录运行 uv sync --extra ocr"
    exit 1
}
$lnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "BetterPP.lnk"

$shell = New-Object -ComObject WScript.Shell
$s = $shell.CreateShortcut($lnk)
$s.TargetPath = $pythonw
$s.Arguments = "-m betterpp"
$s.WorkingDirectory = $root
$s.IconLocation = (Join-Path $root "src\betterpp\assets\betterpp.ico") + ",0"
# WScript.Shell 存描述用的是系统 ANSI 编码，中文会变成问号，所以写英文
$s.Description = "BetterPP - Petit Planet auto dialogue"
$s.Save()

# 勾上「以管理员身份运行」：.lnk 文件第 0x15 字节的 0x20 位
$bytes = [IO.File]::ReadAllBytes($lnk)
$bytes[0x15] = $bytes[0x15] -bor 0x20
[IO.File]::WriteAllBytes($lnk, $bytes)

Write-Output "已创建 $lnk"
