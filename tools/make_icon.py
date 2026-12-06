"""画 BetterPP 的图标（米色对话气泡 + 三个点），存成 src/betterpp/assets/betterpp.ico。

用法：uv run --with pillow python tools/make_icon.py
"""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "src" / "betterpp" / "assets" / "betterpp.ico"


def draw(size: int) -> Image.Image:
    s = size / 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # 气泡
    d.rounded_rectangle(
        (16 * s, 36 * s, 240 * s, 188 * s),
        radius=60 * s,
        fill=(236, 234, 212),
        outline=(110, 85, 55),
        width=max(1, round(10 * s)),
    )
    # 尾巴
    d.polygon([(70 * s, 180 * s), (60 * s, 236 * s), (120 * s, 184 * s)], fill=(236, 234, 212), outline=(110, 85, 55))
    d.line([(70 * s, 186 * s), (60 * s, 236 * s), (118 * s, 188 * s)], fill=(110, 85, 55), width=max(1, round(10 * s)))
    # 三个点：快进
    for i in range(3):
        cx = (84 + i * 44) * s
        d.ellipse((cx - 16 * s, 96 * s, cx + 16 * s, 128 * s), fill=(223, 160, 60))
    return img


def main() -> None:
    sizes = [16, 24, 32, 48, 64, 128, 256]
    draw(256).save(OUT, sizes=[(n, n) for n in sizes])
    print(OUT)


if __name__ == "__main__":
    main()
