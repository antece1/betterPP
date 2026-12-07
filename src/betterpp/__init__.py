"""BetterPP：星布谷地辅助工具。"""

from importlib.metadata import PackageNotFoundError, version

# 版本号只在 pyproject.toml 里写一处，这里从安装信息读
try:
    __version__ = version("betterpp")
except PackageNotFoundError:  # 没安装（直接拷贝的源码文件夹）
    __version__ = "0.0.0"
