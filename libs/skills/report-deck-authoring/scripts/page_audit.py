"""在线 Slides 全稿 XML 体检。

用法:
    python page_audit.py <raw.xml> [--canvas 960x540]

检查项:
    - 页数、逐页 slide id、眉标、页码
    - 页内重复文本（同一段文字出现 >=2 次，多为整页覆盖造成的双份）
    - 越界块（右界/下界超画布）与 wrap=false 但估算宽度溢出的单行块
    - 每页图片清单（src 前 8 位、宽高、坐标、宽高比），便于与原图比例对照

只读，不改文档。
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

SML = "{https://www.larkoffice.com/sml/2.0}"
PAGE_NO = re.compile(r"^(?:\d+\s*/\s*\d+|[A-Z]-\d+\s*/\s*\d+)$")


def char_width(ch: str) -> float:
    return 1.0 if unicodedata.east_asian_width(ch) in ("W", "F", "A") else 0.55


def est_width(text: str, font_size: float) -> float:
    return sum(char_width(c) for c in text) * font_size


def para_text(p: ET.Element) -> str:
    """段落文本，`<formula>` 子树用 □ 占位（LaTeX 源码不参与宽度估算）。"""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.tag == SML + "formula":
            parts.append("□")
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(p)
    return "".join(parts).strip()


def para_text(p: ET.Element) -> str:
    """段落文本，`<formula>` 子树用 □ 占位（LaTeX 源码不参与宽度估算）。"""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.tag == SML + "formula":
            parts.append("□")
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(p)
    return "".join(parts).strip()


def page_texts(slide: ET.Element) -> list[tuple[ET.Element, str]]:
    out: list[tuple[ET.Element, str]] = []
    for shape in slide.iter():
        if shape.tag not in (SML + "shape", SML + "img", SML + "line"):
            continue
        paras = [p for p in shape.iter(SML + "p")]
        text = "\n".join(para_text(p) for p in paras).strip()
        if text:
            out.append((shape, text))
    return out


def audit(path: Path, canvas: tuple[int, int]) -> int:
    width, height = canvas
    root = ET.parse(path).getroot()
    slides = root.findall(f"./{SML}slide")
    problems = 0
    print(f"file={path.name} pages={len(slides)} canvas={width}x{height}")

    for idx, slide in enumerate(slides, start=1):
        sid = slide.get("id", "?")
        items = page_texts(slide)
        masthead = next((t for s, t in items if "caption" in ET.tostring(s, encoding="unicode") and len(t) <= 24), "-")
        pageno = next((t for _, t in items if PAGE_NO.match(t)), "-")
        print(f"{idx:02d} {sid:5s} 眉标={masthead!r} 页码={pageno!r}")

        # 重复文本
        counts: dict[str, int] = {}
        for _, text in items:
            for line in text.split("\n"):
                line = line.strip()
                if len(line) >= 6:
                    counts[line] = counts.get(line, 0) + 1
        for line, n in counts.items():
            if n > 1:
                problems += 1
                print(f"    [dup x{n}] {line[:48]}")

        # 几何越界 / 单行溢出
        for shape, text in items:
            if shape.tag != SML + "shape":
                continue
            content = shape.find(f"./{SML}content")
            if content is None:
                continue
            x = int(float(shape.get("topLeftX", 0)))
            y = int(float(shape.get("topLeftY", 0)))
            w = int(float(shape.get("width", 0)))
            h = int(float(shape.get("height", 0)))
            fs = float(content.get("fontSize", 14))
            nowrap = content.get("wrap") == "false"
            if x + w > width + 1 or y + h > height:
                problems += 1
                print(f"    [超界] x={x} y={y} w={w} h={h} :: {text[:36]}")
            if nowrap and "□" not in text:
                over = est_width(text.replace("\n", ""), fs) - w
                if over > 0.05 * w:
                    problems += 1
                    print(f"    [单行溢出 ~{int(over)}px] {text[:36]}")

        # 图片清单
        for shape, _ in items:
            if shape.tag != SML + "img":
                continue
            w = int(float(shape.get("width", 0)))
            h = int(float(shape.get("height", 0)))
            ratio = w / h if h else 0
            print(
                f"    img {shape.get('src', '')[:8]} {w}x{h} "
                f"@({shape.get('topLeftX')},{shape.get('topLeftY')}) 比例={ratio:.3f}"
            )

    print(f"problems={problems}")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="在线 Slides 全稿 XML 体检")
    ap.add_argument("xml", type=Path)
    ap.add_argument("--canvas", default="960x540")
    args = ap.parse_args()
    width, height = (int(v) for v in args.canvas.lower().split("x"))
    return audit(args.xml, (width, height))


if __name__ == "__main__":
    sys.exit(main())
