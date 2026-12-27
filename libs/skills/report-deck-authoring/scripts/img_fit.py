"""按原图宽高比算版式里的宽高，避免 <img> 拉伸。

用法:
    python img_fit.py <图片> --width 470          # 给定宽，算高
    python img_fit.py <图片> --height 300         # 给定高，算宽
    python img_fit.py <图片> --box 470x260        # 放进框内，等比最大贴合
    python img_fit.py <图片> --width 470 --align left,152   # 额外打印 topLeft 建议（右对齐/垂直居中）

图片尺寸用 Pillow 读取；读不到就退回纯 Python 解析 PNG 头。
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path


def png_size(path: Path) -> tuple[int, int] | None:
    with path.open("rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", head[16:24])
    return int(w), int(h)


def jpeg_size(path: Path) -> tuple[int, int] | None:
    data = path.read_bytes()
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            h, w = struct.unpack(">HH", data[i + 5 : i + 9])
            return int(w), int(h)
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg = struct.unpack(">H", data[i + 2 : i + 4])[0]
        i += 2 + seg
    return None


def image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        pass
    for probe in (png_size, jpeg_size):
        size = probe(path)
        if size:
            return size
    raise SystemExit(f"无法读取图片尺寸: {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="按原图比例算版式宽高")
    ap.add_argument("image", type=Path)
    ap.add_argument("--width", type=float)
    ap.add_argument("--height", type=float)
    ap.add_argument("--box", help="如 470x260")
    ap.add_argument("--align", help="如 left,152，仅用于提示 topLeft，不计入计算")
    args = ap.parse_args()

    w0, h0 = image_size(args.image)
    ratio = w0 / h0
    print(f"原图 {args.image.name}: {w0}x{h0} 比例={ratio:.3f}")

    if args.box:
        bw, bh = (float(v) for v in args.box.lower().split("x"))
        if bw / bh > ratio:
            w, h = bh * ratio, bh
        else:
            w, h = bw, bw / ratio
        print(f"贴合框 {int(bw)}x{int(bh)} -> width={round(w)} height={round(h)}（框内居中）")
    elif args.width:
        print(f"width={round(args.width)} height={round(args.width / ratio)}")
    elif args.height:
        print(f"width={round(args.height * ratio)} height={round(args.height)}")
    else:
        ap.error("需给 --width / --height / --box 之一")

    if args.align:
        print(f"topLeft 参考: x={args.align.split(',')[0]}, y={args.align.split(',')[1] if ',' in args.align else '?'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
