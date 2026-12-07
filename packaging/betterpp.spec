# PyInstaller 打包配置：生成 dist/BetterPP 文件夹（不是单文件），里面两个程序共用同一套库：
#   BetterPP.exe      平时用的窗口程序，没有命令行窗口，一打开就要管理员
#   BetterPP-cli.exe  命令行版，给 --check / --ocr / --nogui / --help 用，输出打印在命令行里；不自动要管理员
# 用 tools/build_installer.py 来跑，它会设好下面这几个环境变量：
#   BETTERPP_VERSION   版本号，写进 exe 的文件属性
#   BETTERPP_CONSOLE=1 带命令行窗口（调试用，能看到 print 的输出）
#   BETTERPP_NO_UAC=1  不要求管理员（调试用，启动时不弹 UAC）
import os
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

ROOT = Path(SPECPATH).parent  # noqa: F821  SPECPATH 由 PyInstaller 提供
VERSION = os.environ.get("BETTERPP_VERSION", "0.0.0")
CONSOLE = os.environ.get("BETTERPP_CONSOLE") == "1"
UAC_ADMIN = os.environ.get("BETTERPP_NO_UAC") != "1"

datas = [(str(ROOT / "src" / "betterpp" / "assets"), "betterpp/assets")]
datas += copy_metadata("betterpp")  # betterpp.__version__ 从包信息里读版本号
datas += collect_data_files("rapidocr_onnxruntime")  # OCR 模型和配置文件


def version_numbers(version: str) -> tuple[int, int, int, int]:
    """exe 文件属性里的版本号要 4 个整数：取开头的数字部分（0.6.0rc1 → 0.6.0.0，1.0 → 1.0.0.0）。"""
    nums = [int(x) for x in re.findall(r"\d+", re.match(r"[\d.]*", version).group())[:4]]
    return tuple(nums + [0] * (4 - len(nums)))  # type: ignore[return-value]


def version_info(filename: str) -> VSVersionInfo:
    nums = version_numbers(VERSION)
    return VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums),
        kids=[
            StringFileInfo(
                [
                    StringTable(
                        "080404b0",
                        [
                            StringStruct("CompanyName", "antece1"),
                            StringStruct("FileDescription", "BetterPP 星布谷地辅助工具"),
                            StringStruct("FileVersion", VERSION),
                            StringStruct("InternalName", "BetterPP"),
                            StringStruct("LegalCopyright", "GPL-3.0-or-later"),
                            StringStruct("OriginalFilename", filename),
                            StringStruct("ProductName", "BetterPP"),
                            StringStruct("ProductVersion", VERSION),
                        ],
                    )
                ]
            ),
            VarFileInfo([VarStruct("Translation", [0x0804, 1200])]),
        ],
    )


a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    hiddenimports=["rapidocr_onnxruntime"],
    excludes=["tkinter", "pytest", "matplotlib", "IPython"],
    noarchive=False,
)


def _keep(dest: str) -> bool:
    """去掉用不到的大文件，安装包能小一大截：
    - opencv 的视频解码库（ffmpeg）：只用 opencv 处理截图，不读视频；
    - Qt 的软件 OpenGL、PDF 图片插件、虚拟键盘插件和它们拉进来的 Qt Quick / QML；
    - 中文以外的 Qt 翻译文件。
    """
    path = Path(dest)
    name = path.name.lower()
    if name.startswith("opencv_videoio_ffmpeg"):
        return False
    if name in {"opengl32sw.dll", "qpdf.dll", "qtvirtualkeyboardplugin.dll"}:
        return False
    if name.startswith(("qt6pdf", "qt6quick", "qt6qml", "qt6virtualkeyboard")):
        return False
    # 包信息（dist-info）只留版本号要用的 METADATA：开发环境是可编辑安装，direct_url.json 等文件里写着本机的源码路径
    if path.parent.name.endswith(".dist-info") and name in DIST_INFO_DROP:
        return False
    return not ("translations" in path.parts and name.endswith(".qm") and "zh_" not in name)


DIST_INFO_DROP = {"direct_url.json", "uv_cache.json", "uv_build.json", "record", "installer", "requested"}


a.binaries = [entry for entry in a.binaries if _keep(entry[0])]
a.datas = [entry for entry in a.datas if _keep(entry[0])]

pyz = PYZ(a.pure)  # noqa: F821
ICON = str(ROOT / "src" / "betterpp" / "assets" / "betterpp.ico")
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BetterPP",
    icon=ICON,
    version=version_info("BetterPP.exe"),
    console=CONSOLE,
    # 游戏是以管理员权限运行的，不是管理员发的按键会被 Windows 拦掉，所以一打开就要管理员
    uac_admin=UAC_ADMIN,
    upx=False,
)
cli = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BetterPP-cli",
    icon=ICON,
    version=version_info("BetterPP-cli.exe"),
    console=True,
    upx=False,
)
coll = COLLECT(exe, cli, a.binaries, a.datas, name="BetterPP", upx=False)  # noqa: F821
