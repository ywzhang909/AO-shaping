# -*- coding: utf-8 -*-
"""生成实验汇报用「模型演化结构图」（纯离线，不触碰硬件）。

输出：../figures/fig_variant_structure.png
画布 2400x1050，白底；配色/字体与 energy_utilization_20261126 现有图一致。
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "fig_variant_structure.png"

W, H = 2400, 1050
MARGIN = 70
CARD_X = (70, 883, 1696)
CARD_W = 633
CARD_Y = 190
CARD_H = 610

NAVY = "#1F3A5F"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
GRAY = "#7F8C8D"
CARD_BG = "#F4F6F8"
CARD_BORDER = "#D5DDE5"
TEAL_TINT = "#E7F5F2"
ORANGE_TINT = "#FCEAE5"
NAVY_TINT = "#EAF0F6"
BAND_TINT = "#EDF7F5"

REG_PATH = r"C:\Windows\Fonts\msyh.ttc"
BOLD_PATH = r"C:\Windows\Fonts\msyhbd.ttc"
MONO_PATH = r"C:\Windows\Fonts\consola.ttf"
MONO_BOLD_PATH = r"C:\Windows\Fonts\consolab.ttf"


@lru_cache(maxsize=None)
def f(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    """加载字体；中文用微软雅黑，技术标识符用 Consolas。"""
    path = (
        MONO_BOLD_PATH if mono and bold else
        MONO_PATH if mono else
        BOLD_PATH if bold else REG_PATH
    )
    return ImageFont.truetype(path, size)


class Span(NamedTuple):
    text: str
    font: ImageFont.FreeTypeFont
    color: str


def n(text: str, size: int = 28, color: str = NAVY, bold: bool = False) -> Span:
    return Span(text, f(size, bold=bold), color)


def m(text: str, size: int = 25, color: str = NAVY, bold: bool = False) -> Span:
    return Span(text, f(size, mono=True, bold=bold), color)


def tokenize(spans: list[Span]) -> list[Span]:
    """把 ASCII 标识符整体保留，中文按字断开，便于安全换行。"""
    out: list[Span] = []
    for span in spans:
        i = 0
        while i < len(span.text):
            ch = span.text[i]
            if ch.isascii() and (ch.isalnum() or ch in "_./+-"):
                j = i + 1
                while (
                    j < len(span.text)
                    and span.text[j].isascii()
                    and (span.text[j].isalnum() or span.text[j] in "_./+-")
                ):
                    j += 1
                out.append(Span(span.text[i:j], span.font, span.color))
                i = j
            elif ch == " ":
                out.append(Span(" ", span.font, span.color))
                i += 1
            else:
                out.append(Span(ch, span.font, span.color))
                i += 1
    return out


def wrap_spans(
    draw: ImageDraw.ImageDraw, spans: list[Span], max_width: int
) -> list[list[Span]]:
    lines: list[list[Span]] = []
    current: list[Span] = []
    width = 0.0
    for span in tokenize(spans):
        w = draw.textlength(span.text, font=span.font)
        if current and width + w > max_width:
            lines.append(current)
            current, width = [], 0.0
        if not current and span.text.isspace():
            continue
        if w > max_width and len(span.text) > 1:
            for ch in span.text:
                cw = draw.textlength(ch, font=span.font)
                if current and width + cw > max_width:
                    lines.append(current)
                    current, width = [], 0.0
                current.append(Span(ch, span.font, span.color))
                width += cw
            continue
        current.append(span)
        width += w
    if current:
        lines.append(current)
    return lines


def draw_rich(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    spans: list[Span],
    max_width: int,
    line_h: int,
) -> int:
    """绘制可换行富文本，返回实际行数。"""
    lines = wrap_spans(draw, spans, max_width)
    for idx, line in enumerate(lines):
        cx = float(x)
        for span in line:
            draw.text(
                (cx, y + idx * line_h),
                span.text,
                font=span.font,
                fill=span.color,
                anchor="lt",
            )
            cx += draw.textlength(span.text, font=span.font)
    return len(lines)


def rich_width(draw: ImageDraw.ImageDraw, spans: list[Span]) -> float:
    return sum(draw.textlength(s.text, font=s.font) for s in spans)


def draw_centered(
    draw: ImageDraw.ImageDraw, cx: float, y: int, spans: list[Span]
) -> None:
    x = cx - rich_width(draw, spans) / 2
    for span in spans:
        draw.text((x, y), span.text, font=span.font, fill=span.color, anchor="lt")
        x += draw.textlength(span.text, font=span.font)


def fit_size(
    draw: ImageDraw.ImageDraw,
    make: Callable[[int], list[Span]],
    max_width: int,
    sizes: tuple[int, ...],
) -> list[Span]:
    for size in sizes:
        spans = make(size)
        if rich_width(draw, spans) <= max_width:
            return spans
    return make(sizes[-1])


def badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    color: str,
    tint: str,
    size: int = 27,
) -> int:
    font = f(size, bold=True)
    w = int(draw.textlength(text, font=font)) + 44
    h = 44
    draw.rounded_rectangle(
        [x, y, x + w, y + h], radius=14, fill=tint, outline=color, width=2
    )
    draw.text((x + w / 2, y + h / 2), text, font=font, fill=color, anchor="mm")
    return w


def arrow(draw: ImageDraw.ImageDraw, x1: int, x2: int, y: int, color: str) -> None:
    head = 17
    draw.line([(x1, y), (x2 - head + 4, y)], fill=color, width=7)
    draw.ellipse([x1 - 4, y - 4, x1 + 4, y + 4], fill=color)
    draw.polygon(
        [(x2, y), (x2 - head, y - 13), (x2 - head, y + 13)], fill=color
    )


def card_body(variant: int) -> list[list[Span]]:
    """每张卡片正文的富文本段落（事实数值请勿改动）。"""
    if variant == 0:
        return [
            [n("控制网格 "), n("384×384", color=TEAL, bold=True),
             n(" · FFT "), n("1024", color=TEAL, bold=True)],
            [n("由同次采集（capture/）"), n(" 14 行参数拟合")],
            [n("（标定 calib 9 / 训练集 train 3 / 验证集 val 2）", size=26, color=GRAY)],
            [n("最佳迭代 "), n("136", color=TEAL, bold=True)],
            [n("角色：参数来源")],
        ]
    if variant == 1:
        return [
            [n("控制网格 "), n("640×640", color=TEAL, bold=True),
             n(" · FFT "), n("2048", color=TEAL, bold=True)],
            [n("只做重网格导出：")],
            [n("重网格导出 ", size=26), m("geometric_seed.export_frozen_parameters", size=19)],
            [n("不重拟合", color=TEAL, bold=True),
             n("：光学/辐射参数逐位继承原始模型")],
            [n("产出 ", size=26, color=GRAY),
             m("ab_validate_base/square_best.npy", size=24)],
        ]
    return [
        [n("控制网格 "), n("640×640", color=TEAL, bold=True),
         n(" · FFT "), n("2048", color=TEAL, bold=True),
         n("（架构不变）", size=26, color=GRAY)],
        [n("从冻结基线 A 热启动，仅训练集重拟合")],
        [n("（train-only）· 重拟合脚本 ", size=26), m("refit_transfer_forward.py", size=19, color=ORANGE),
         n(" · ≤100 迭代", size=26)],
        [n("最佳 ", size=26), n("27", color=ORANGE, bold=True)],
        [n("产出 ", size=26, color=GRAY),
         m("ab_validate_refit/square_best.npy", size=24)],
    ]


def main() -> None:
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    # 顶部总纲
    title_spans = fit_size(
        draw,
        lambda s: [Span("同一套可微物理预测，三个检查点；不是三种网络架构",
                        f(s, bold=True), NAVY)],
        W - 2 * MARGIN,
        (52, 48, 44),
    )
    draw_centered(draw, W / 2, 34, title_spans)

    def skeleton_spans(size: int) -> list[Span]:
        return [
            Span("共同骨架：", f(size, bold=True), NAVY),
            Span(
                "离焦模式 Noll 4（Z4）+ 像散模式 Noll 5 等 Zernike Noll 5–11 + 高斯照明 → "
                "快速傅里叶变换（FFT） → 161×161 相机采样 → 增益/背景/偏置（gain/background/bias）辐射定标",
                f(size), GRAY,
            ),
        ]

    draw_centered(draw, W / 2, 116, fit_size(draw, skeleton_spans, W - 2 * MARGIN, (27, 25, 23, 21)))

    # 三张卡片
    headers = [
        ("原始模型｜首轮拟合", "参数文件 fit/frozen_parameters.json", NAVY, NAVY_TINT, "参数来源", NAVY),
        ("冻结基线 A（model640）", "model640", TEAL, TEAL_TINT, "冻结 · 不重拟合", TEAL),
        ("训练集重拟合候选 B（refit_forward）", "refit_forward", ORANGE, ORANGE_TINT, "重拟合", ORANGE),
    ]
    inner_w = CARD_W - 64
    body_line_h = 60
    body_top = CARD_Y + 214
    max_lines = 0
    for i, (x, (heading, sub, accent, tint, badge_text, badge_color)) in enumerate(
        zip(CARD_X, headers)
    ):
        draw.rounded_rectangle(
            [x, CARD_Y, x + CARD_W, CARD_Y + CARD_H],
            radius=20, fill=CARD_BG, outline=CARD_BORDER, width=2,
        )
        # 顶部彩色识别条
        draw.rounded_rectangle(
            [x + 18, CARD_Y + 1, x + CARD_W - 18, CARD_Y + 10],
            radius=4, fill=accent,
        )
        draw_rich(
            draw, x + 32, CARD_Y + 28,
            fit_size(draw, lambda s, heading=heading: [Span(heading, f(s, bold=True), NAVY)],
                     CARD_W - 64, (36, 34, 32, 30, 28)),
            CARD_W - 64, 43,
        )
        draw.text((x + 32, CARD_Y + 79), sub, font=f(24), fill=GRAY, anchor="lt")
        badge(draw, x + 32, CARD_Y + 117, badge_text, badge_color, tint)
        draw.line(
            [(x + 32, CARD_Y + 181), (x + CARD_W - 32, CARD_Y + 181)],
            fill=CARD_BORDER, width=2,
        )
        used = 0
        for para in card_body(i):
            used += draw_rich(
                draw, x + 32, body_top + used * body_line_h,
                para, inner_w, body_line_h,
            )
        max_lines = max(max_lines, used)

    if body_top + max_lines * body_line_h > CARD_Y + CARD_H - 18:
        raise RuntimeError("卡片正文溢出，请缩小字号或减少行数")

    # 卡片间箭头与标注
    for left_x, label_lines, label_y in (
        (CARD_X[0], ["仅升控制分辨率"], 448),
        (CARD_X[1], ["仅更新", "物理参数数值"], 416),
    ):
        gap_center = left_x + CARD_W + 90
        for idx, label in enumerate(label_lines):
            font = f(25, bold=True)
            lw = draw.textlength(label, font=font)
            draw.text((gap_center - lw / 2, label_y + idx * 34),
                      label, font=font, fill=TEAL, anchor="lt")
        arrow(
            draw,
            left_x + CARD_W + 16,
            left_x + CARD_W + 164,
            495,
            TEAL,
        )

    # 底部结论带
    band_y, band_h = 824, 82
    draw.rounded_rectangle(
        [MARGIN, band_y, W - MARGIN, band_y + band_h],
        radius=16, fill=BAND_TINT, outline=TEAL, width=2,
    )
    draw.rounded_rectangle(
        [MARGIN, band_y + 8, MARGIN + 8, band_y + band_h - 8],
        radius=4, fill=TEAL,
    )

    def band_spans(size: int) -> list[Span]:
        return [
            Span("基线→候选→候选→基线交错四帧：同一光路、同一曝光、仅物理预测模型不同；",
                 f(size, bold=True), NAVY),
            Span("候选 B 的目标区不均匀度 CV 1.852745", f(size, bold=True), TEAL),
            Span(" < 基线 A 1.915007，", f(size), NAVY),
            Span("改善 0.062261 > 漂移 0.035982", f(size, bold=True), TEAL),
        ]

    band = fit_size(draw, band_spans, W - 2 * MARGIN - 100, (30, 28, 27, 26))
    draw_centered(draw, W / 2, band_y + (band_h - 30) / 2, band)

    # 末尾提醒
    note = [
        Span("冻结基线 A / 训练集重拟合候选 B 均非神经网络；14 个物理参数 + 解析辐射参数。图形界面（GUI）的 ", f(24), GRAY),
        Span("OnlineTransferAdapter.refit / refine_phase", f(24, mono=True), NAVY),
        Span(" 是同名不同函数。", f(24), GRAY),
    ]
    draw_centered(draw, W / 2, 938, note)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"wrote {OUT} ({img.width}x{img.height})")


if __name__ == "__main__":
    main()
