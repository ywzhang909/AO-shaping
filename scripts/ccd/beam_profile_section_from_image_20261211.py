"""由已保存的波束 PNG 生成「过椭圆拟合中心」的完整 X/Y 光强截面图。

背景: ``data/debug/slm200_perf_20261211/beam_20261211_193410.png`` 与
``beam_20261211_194415.png`` 是 2026-12-11 的 SLM-200 出光照片 (2592x1944,
8-bit 灰度)。本脚本对每一帧调用
:func:`ao_shaping.gui.ccd.beam_quality.analyzer.analyze_frame`:

* 椭圆: 以 ``背景 + 0.5 * (峰值 - 背景)`` 二值化取最大连通域, 由二阶矩给出
  半高椭圆的长短半轴与倾角; 截面中心取该椭圆的拟合中心 (``center_method="ellipse"``)。
* 截面: 过中心行/列、两侧各 ±1 像素取均值 (分析模块默认 ``profile_band=1``),
  横轴显示**整个画幅**, 不裁切窗口。
* 饱和补足: 8-bit 帧在 255 DN 处硬截断, 核区因此是平顶。对每一方向用固定阶数
  (``FIT_ORDER``) 的超高斯 ``offset + A * exp(-|(x - x0) / w| ** p)`` 拟合:
  饱和样本只施加「模型不得低于上限」的单侧约束, 未饱和样本按实测残差拟合。
  拟合曲线以虚线画在**拟合取样窗口**内 (窗口外模型无约束), 在饱和段给出高于
  上限的补足值; 拟合 FWHM 由 ``2 * w * (ln 2) ** (1 / p)`` 给出。
* 半高: 另按实测截面从中心向外找首次低于 ``背景 + 0.5 * (峰值 - 背景)`` 的位置
  并线性插值, 得到被截断口径下的半高跨度, 与拟合 FWHM 并列报告。

每帧输出一张三联图 (冷色热图 + 椭圆与截线 / 完整 X 截面 / 完整 Y 截面)。
图为呈现层, 数值以运行时的 stdout 与图内标注为准。

用法::

    uv run python scripts/ccd/beam_profile_section_from_image_20261211.py
    uv run python scripts/ccd/beam_profile_section_from_image_20261211.py \
        data/debug/slm200_perf_20261211/beam_20261211_193410.png --out-dir data/debug/slm200_perf_20261211
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

#: 仓库根目录: `scripts/` 是可导入包, 直接运行本文件时其父目录不在 sys.path。
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ao_shaping.gui.ccd.beam_quality.analyzer import analyze_frame

#: 8-bit 帧的饱和上限 (DN)。
SATURATION_LEVEL = 255.0
#: 补足饱和段所用超高斯的阶数: 4 阶已能给出平顶, 再高阶对峰值不敏感。
FIT_ORDER = 4.0
#: 拟合取样窗口 = 该倍数 × 半高半宽; 覆盖两侧肩部, 又不让远处衍射环主导。
FIT_SPAN_IN_HALF_WIDTHS = 2.5
#: ROI 面板半宽 (px): 让椭圆与截线位置一目了然。
ROI_HALF_WIDTH = 280
#: 椭圆与截线在热图上的绘制颜色 (与 inferno 底色对比明显)。
OVERLAY_COLOR = "#39d7ff"


@dataclass
class SectionFit:
    """一个方向的超高斯拟合 (像素坐标, 一维)。"""

    amplitude: float
    center: float
    width: float
    order: float
    offset: float
    #: 拟合取样窗口 (像素索引半径): 曲线只在该范围内有意义。
    window: float

    @property
    def peak(self) -> float:
        """拟合得到的中心强度 (DN)。"""
        return self.offset + self.amplitude

    @property
    def fwhm(self) -> float:
        """超高斯半高全宽 (px)。"""
        return 2.0 * self.width * float(np.log(2.0) ** (1.0 / self.order))

    def evaluate(self, index: np.ndarray) -> np.ndarray:
        """在给定像素索引上求值。"""
        scaled = np.abs((index - self.center) / self.width) ** self.order
        return self.offset + self.amplitude * np.exp(-scaled)


@dataclass
class SectionResult:
    """一帧的分析结果与截面数值 (像素坐标, (x=列, y=行))。"""

    source: Path
    image: np.ndarray
    center_x: float
    center_y: float
    semi_major: float
    semi_minor: float
    angle_deg: float
    x_profile: np.ndarray
    y_profile: np.ndarray
    background: float
    peak: float
    sat_ratio: float
    x_fwhm: float | None
    y_fwhm: float | None
    x_fit: SectionFit | None
    y_fit: SectionFit | None

    @property
    def half_level(self) -> float:
        """与椭圆二值化一致的一半高度电平。"""
        return self.background + 0.5 * (self.peak - self.background)


def _crossing(
    profile: np.ndarray,
    center_index: int,
    level: float,
    direction: int,
) -> float | None:
    """从中心向外找首次跌破 ``level`` 的位置, 线性插值返回亚像素索引。

    Args:
        profile: 一维截面。
        center_index: 中心所在的整数索引。
        level: 半高电平。
        direction: -1 向左, +1 向右。

    Returns:
        交叉点的浮点索引; 若到数组边界仍未跌破 ``level`` 则返回 ``None``。
    """
    index = center_index
    last_above = float(profile[index])
    last_index = index
    while 0 <= index + direction < profile.size:
        index += direction
        value = float(profile[index])
        if value <= level:
            span = last_above - value
            if span <= 0.0:
                return float(last_index)
            fraction = (last_above - level) / span
            return last_index + direction * fraction
        last_above = value
        last_index = index
    return None


def _fwhm(
    profile: np.ndarray,
    center: float,
    level: float,
) -> float | None:
    """返回过中心截面的半高全宽 (px); 两侧任一未闭合时为 ``None``。"""
    center_index = int(round(center))
    left = _crossing(profile, center_index, level, -1)
    right = _crossing(profile, center_index, level, +1)
    if left is None or right is None:
        return None
    return right - left


def _half_max_extent(profile: np.ndarray, center: int, level: float) -> float | None:
    """返回中心两侧 ``profile > level`` 连续区段的最大半宽 (px)。"""
    left = center
    while left > 0 and profile[left - 1] > level:
        left -= 1
    right = center
    while right < profile.size - 1 and profile[right + 1] > level:
        right += 1
    if left == center and right == center and profile[center] <= level:
        return None
    return float(max(center - left, right - center))


def _saturated_runs(profile: np.ndarray) -> list[tuple[int, int]]:
    """返回 ``profile >= 饱和上限`` 的连续区段 ``[(start, end), ...]``。"""
    saturated = profile >= SATURATION_LEVEL - 0.5
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(saturated):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, profile.size - 1))
    return runs


def _fit_saturated_section(
    profile: np.ndarray,
    center: float,
    level: float,
) -> SectionFit | None:
    """用超高斯拟合补足饱和段, 返回拟合参数; 不可拟合时返回 ``None``。

    拟合窗口取 ``FIT_SPAN_IN_HALF_WIDTHS`` 倍半高半宽。饱和样本的残差只取
    ``min(model - 上限, 0)``: 模型允许高于上限 (这是需要补足的部分), 但不允许
    低于上限, 从而让曲线贴合实测平顶两侧的肩部。
    """
    center_index = int(round(center))
    if profile[center_index] < SATURATION_LEVEL - 0.5:
        return None
    half_extent = _half_max_extent(profile, center_index, level)
    if half_extent is None or half_extent <= 0.0:
        return None

    index = np.arange(profile.size, dtype=np.float64)
    window = max(FIT_SPAN_IN_HALF_WIDTHS * half_extent, 20.0)
    selected = np.abs(index - center) <= window
    x = index[selected]
    y = profile[selected]
    saturated = y >= SATURATION_LEVEL - 0.5

    def model(params: np.ndarray, samples: np.ndarray) -> np.ndarray:
        amplitude, x0, width, offset = params
        scaled = np.abs((samples - x0) / width) ** FIT_ORDER
        return offset + amplitude * np.exp(-scaled)

    def residual(params: np.ndarray) -> np.ndarray:
        fitted = model(params, x)
        deviation = fitted - y
        return np.where(
            saturated,
            np.minimum(fitted - SATURATION_LEVEL, 0.0),
            deviation,
        )

    initial = [max(SATURATION_LEVEL - level, 1.0), float(center), half_extent, 0.0]
    bounds = (
        [0.0, center - 15.0, 5.0, 0.0],
        [5000.0, center + 15.0, 500.0, level + 5.0],
    )
    try:
        result = least_squares(
            residual,
            initial,
            bounds=bounds,
            loss="soft_l1",
            f_scale=5.0,
        )
    except (ValueError, RuntimeError):
        return None
    amplitude, x0, width, offset = (float(value) for value in result.x)
    fit = SectionFit(
        amplitude=amplitude,
        center=x0,
        width=width,
        order=FIT_ORDER,
        offset=offset,
        window=window,
    )
    return fit if fit.peak >= SATURATION_LEVEL else None


def analyze_image(path: Path) -> SectionResult:
    """读取灰度 PNG, 完成椭圆拟合、完整截面与饱和段补足拟合。"""
    image = np.asarray(Image.open(path).convert("L"))
    metrics = analyze_frame(image)
    ellipse = metrics.ellipse
    if ellipse is None:
        raise ValueError(f"{path}: 未找到可作为椭圆拟合的连通域")

    background = float(np.median(image))
    half_level = background + 0.5 * (metrics.max_value - background)
    x_profile = metrics.x_profile
    y_profile = metrics.y_profile
    center_x = float(ellipse.center[0])
    center_y = float(ellipse.center[1])
    return SectionResult(
        source=path,
        image=image,
        center_x=center_x,
        center_y=center_y,
        semi_major=float(ellipse.semi_major),
        semi_minor=float(ellipse.semi_minor),
        angle_deg=float(ellipse.angle_deg),
        x_profile=x_profile,
        y_profile=y_profile,
        background=background,
        peak=float(metrics.max_value),
        sat_ratio=float(metrics.sat_ratio),
        x_fwhm=_fwhm(x_profile, center_x, half_level),
        y_fwhm=_fwhm(y_profile, center_y, half_level),
        x_fit=_fit_saturated_section(x_profile, center_x, half_level),
        y_fit=_fit_saturated_section(y_profile, center_y, half_level),
    )


def render(result: SectionResult, out_path: Path) -> None:
    """绘制并保存三联图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    from scripts._common.plot_style import setup_cjk_font

    setup_cjk_font()

    cx = result.center_x
    cy = result.center_y
    half = ROI_HALF_WIDTH
    x0 = max(int(round(cx)) - half, 0)
    x1 = min(int(round(cx)) + half, result.image.shape[1])
    y0 = max(int(round(cy)) - half, 0)
    y1 = min(int(round(cy)) + half, result.image.shape[0])
    roi = result.image[y0:y1, x0:x1]

    fig, (ax_img, ax_x, ax_y) = plt.subplots(
        1,
        3,
        figsize=(16.5, 5.0),
        gridspec_kw={"width_ratios": [1.0, 1.25, 1.25]},
    )
    fig.suptitle(
        f"{result.source.name}: 椭圆拟合中心 "
        f"({cx:.1f}, {cy:.1f}) px, "
        f"半轴 {result.semi_major:.1f}/{result.semi_minor:.1f} px, "
        f"倾角 {result.angle_deg:.1f}°",
        fontsize=11,
    )

    # --- 面板 1: ROI + 半高椭圆 + 截面位置 ---
    heat = ax_img.imshow(
        roi,
        extent=(x0, x1, y1, y0),
        cmap="inferno",
        vmin=0.0,
        vmax=SATURATION_LEVEL,
        interpolation="nearest",
    )
    ellipse_patch = Ellipse(
        (cx, cy),
        width=2.0 * result.semi_major,
        height=2.0 * result.semi_minor,
        angle=result.angle_deg,
        fill=False,
        edgecolor=OVERLAY_COLOR,
        linewidth=1.4,
        label="半高椭圆",
    )
    ax_img.add_patch(ellipse_patch)
    ax_img.axhline(cy, color=OVERLAY_COLOR, linestyle="--", linewidth=0.9, alpha=0.85)
    ax_img.axvline(cx, color=OVERLAY_COLOR, linestyle="--", linewidth=0.9, alpha=0.85)
    ax_img.plot(cx, cy, marker="+", color=OVERLAY_COLOR, markersize=10, mew=1.6)
    ax_img.set_xlim(x0, x1)
    ax_img.set_ylim(y1, y0)
    ax_img.set_aspect("equal")
    ax_img.set_xlabel("CCD x (px)")
    ax_img.set_ylabel("CCD y (px)")
    ax_img.set_title("ROI 与截面位置")
    ax_img.legend(loc="upper right", fontsize=8, framealpha=0.55)
    fig.colorbar(heat, ax=ax_img, fraction=0.046, pad=0.03, label="灰度 (DN)")

    # --- 面板 2/3: 过中心完整截面 + 饱和段拟合补足 ---
    profile_specs = (
        (
            ax_x,
            result.x_profile,
            cx,
            result.x_fwhm,
            result.x_fit,
            "X 截面 (行均值)",
            "x",
        ),
        (
            ax_y,
            result.y_profile,
            cy,
            result.y_fwhm,
            result.y_fit,
            "Y 截面 (列均值)",
            "y",
        ),
    )
    for ax, profile, center, fwhm, fit, label, axis_name in profile_specs:
        index = np.arange(profile.size, dtype=np.float64)
        offsets = index - center
        ax.plot(
            offsets,
            profile,
            color="#d9432f",
            linewidth=0.9,
            label="实测 (±1 px 均值)",
        )
        for start, end in _saturated_runs(profile):
            ax.axvspan(
                offsets[start],
                offsets[end],
                color="0.55",
                alpha=0.18,
                linewidth=0.0,
            )
        ax.axhline(
            SATURATION_LEVEL,
            color="0.35",
            linestyle=":",
            linewidth=0.9,
            label=f"8-bit 上限 {SATURATION_LEVEL:.0f} DN",
        )
        if fit is not None:
            # 只在拟合取样窗口内画虚线: 窗口外该模型无约束, 其常数项会
            # 被衍射环台基拉起, 铺满全幅会被误读为「远处也是这个电平」。
            mask = np.abs(offsets) <= fit.window
            fitted = fit.evaluate(index)
            ax.plot(
                offsets[mask],
                fitted[mask],
                color="#123a7a",
                linestyle="--",
                linewidth=1.25,
                label=f"超高斯拟合 (峰值 {fit.peak:.0f} DN)",
            )
        ax.axvline(0.0, color="0.45", linestyle=":", linewidth=0.8)
        ax.set_xlim(offsets[0], offsets[-1])
        top = SATURATION_LEVEL if fit is None else max(SATURATION_LEVEL, fit.peak)
        ax.set_ylim(0.0, top * 1.08)
        ax.set_xlabel(f"相对椭圆中心的 {axis_name} 偏移 (px)")
        ax.set_ylabel("灰度 (DN)")
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.6)

        title = label
        if fit is not None:
            title += f", 拟合 FWHM = {fit.fwhm:.1f} px"
        elif fwhm is not None:
            title += f", 实测半高跨度 = {fwhm:.1f} px"
        ax.set_title(title)

        note = f"半高电平 {result.half_level:.1f} DN"
        if fit is not None:
            note += f"\n拟合峰值 {fit.peak:.0f} DN (+{fit.peak - SATURATION_LEVEL:.0f})"
        if fwhm is not None:
            note += f"\n实测半高跨度 {fwhm:.1f} px"
        ax.text(
            0.02,
            0.96,
            note,
            transform=ax.transAxes,
            fontsize=7.5,
            va="top",
            color="0.25",
        )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """命令行入口。"""
    default_assets = Path("data/debug/slm200_perf_20261211")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "images",
        nargs="*",
        type=Path,
        default=[
            default_assets / "beam_20261211_193410.png",
            default_assets / "beam_20261211_194415.png",
        ],
        help="输入灰度 PNG (默认: 2026-12-11 的两帧)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_assets,
        help="输出目录 (默认: 输入所在目录)",
    )
    args = parser.parse_args(argv)

    for image_path in args.images:
        result = analyze_image(image_path)
        out_dir = args.out_dir if args.out_dir is not None else image_path.parent
        out_path = out_dir / f"{image_path.stem}_section.png"
        render(result, out_path)
        x_fwhm = "n/a" if result.x_fwhm is None else f"{result.x_fwhm:.1f} px"
        y_fwhm = "n/a" if result.y_fwhm is None else f"{result.y_fwhm:.1f} px"
        x_fit = (
            "n/a"
            if result.x_fit is None
            else f"峰值 {result.x_fit.peak:.0f} DN, FWHM {result.x_fit.fwhm:.1f} px"
        )
        y_fit = (
            "n/a"
            if result.y_fit is None
            else f"峰值 {result.y_fit.peak:.0f} DN, FWHM {result.y_fit.fwhm:.1f} px"
        )
        print(
            f"{image_path.name}: 椭圆中心=({result.center_x:.1f}, {result.center_y:.1f}) px "
            f"半轴=({result.semi_major:.1f}, {result.semi_minor:.1f}) px "
            f"倾角={result.angle_deg:.1f}° "
            f"实测半高跨度 X={x_fwhm} Y={y_fwhm} | "
            f"拟合 X: {x_fit}; Y: {y_fit} | "
            f"饱和占比={result.sat_ratio:.4%} -> {out_path}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
