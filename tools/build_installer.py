"""打包：PyInstaller 生成 dist/BetterPP/BetterPP.exe，再打成免安装 zip 和 Inno Setup 安装包。

先装好打包依赖：uv sync --extra ocr --group build
（安装包要 Inno Setup 6：winget install JRSoftware.InnoSetup）

    uv run python tools/build_installer.py              # 正式版：dist/BetterPP-版本-Setup.exe + dist/BetterPP-版本-portable.zip
    uv run python tools/build_installer.py --debug      # 调试版：带命令行窗口、不要求管理员，只出 dist/BetterPP 文件夹
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def read_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def numeric_version(version: str) -> str:
    """安装包文件属性要四段数字的版本号：0.6.0 → 0.6.0.0，0.6.0rc1 → 0.6.0.0，1.0 → 1.0.0.0。"""
    nums = re.findall(r"\d+", re.match(r"[\d.]*", version).group())[:4]
    return ".".join(nums + ["0"] * (4 - len(nums)))


def find_iscc() -> Path | None:
    """找 Inno Setup 的命令行编译器 ISCC.exe：PATH 里的、按用户装的、装在 Program Files 里的。"""
    found = shutil.which("ISCC")
    if found:
        return Path(found)
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Inno Setup 6" / "ISCC.exe",
    ]
    return next((p for p in candidates if p.is_file()), None)


def run_pyinstaller(version: str, debug: bool) -> Path:
    env = dict(os.environ, BETTERPP_VERSION=version)
    if debug:
        env.update(BETTERPP_CONSOLE="1", BETTERPP_NO_UAC="1")
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        str(ROOT / "packaging" / "betterpp.spec"),
        "--noconfirm",
        "--clean",
        "--distpath",
        str(DIST),
        "--workpath",
        str(ROOT / "build" / "pyinstaller"),
    ]
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    app_dir = DIST / "BetterPP"
    if not (app_dir / "BetterPP.exe").is_file():
        raise SystemExit(f"没有生成 {app_dir / 'BetterPP.exe'}")
    return app_dir


def make_zip(app_dir: Path, version: str) -> Path:
    """免安装版：zip 里是一个 BetterPP 文件夹，解压后直接运行 BetterPP.exe。"""
    base = DIST / f"BetterPP-{version}-portable"
    return Path(shutil.make_archive(str(base), "zip", root_dir=DIST, base_dir=app_dir.name))


def make_installer(iscc: Path, version: str) -> Path:
    cmd = [
        str(iscc),
        "/Q",
        f"/DAppVersion={version}",
        f"/DAppVersionNum={numeric_version(version)}",
        f"/DDistDir={DIST}",
        str(ROOT / "packaging" / "betterpp.iss"),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT / "packaging")
    setup = DIST / f"BetterPP-{version}-Setup.exe"
    if not setup.is_file():
        raise SystemExit(f"没有生成 {setup}")
    return setup


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 BetterPP")
    parser.add_argument("--debug", action="store_true", help="调试版：带命令行窗口、不要求管理员，不打 zip 和安装包")
    args = parser.parse_args()

    version = read_version()
    iscc = None if args.debug else find_iscc()
    if not args.debug and iscc is None:
        raise SystemExit("找不到 Inno Setup 6 的 ISCC.exe（winget install JRSoftware.InnoSetup）")

    # 先清掉上次的结果，免得旧文件混进新包里
    for old in DIST.glob("BetterPP*"):
        shutil.rmtree(old) if old.is_dir() else old.unlink()

    app_dir = run_pyinstaller(version, args.debug)
    outputs = [app_dir / "BetterPP.exe", app_dir / "BetterPP-cli.exe"]
    if iscc is not None:
        outputs += [make_zip(app_dir, version), make_installer(iscc, version)]
    for path in outputs:
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
