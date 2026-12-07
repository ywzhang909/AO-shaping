"""Find the Fresnel focal length that brings the detector back to focus.

Why measured: a plain (flat) phase puts the 0-order at the 2f plane; move the camera off
that plane and the spot becomes a diverging cone — the peak collapses and every downstream
metric (PIB, square shaping, Zernike response) is read on a defocused blob. A quadratic
phase restores focus, but its magnitude is a *bench fact*, not derivable from the nominal
125 mm lens: the effective offset is unmeasured, the panel's phase sign is not written down
authoritatively, and wrapped-lens diffraction efficiency depends on pixels-per-fringe the
panel can actually resolve. So it is measured.

The trap: brightness varies by orders of magnitude across the sweep — near focus the peak
clips at 255, a few dioptres away it is in the read noise. A fixed exposure cannot rank the
points, so **the exposure is re-armed at every point** and the comparison uses
``peak / exposure_ms`` (counts per ms), never the raw peak. The linearity assumption is
also *verified* at the winner (a second read at half exposure), not trusted.

What is scanned: dioptric power ``D = 1/f`` (defocus is quadratic in radius, so the
correction is linear in ``D``; ``D = 0`` is the plain-phase baseline), swept symmetrically
since the focus-pulling phase sign is unknown. A coarse sweep finds the basin; a parabolic
vertex plus re-measurement refines it; if the winner sits on the range edge the range is
extended outward once or twice.

Usage
-----
::

    python -m ao_shaping.tools.slm.panel.focus_probe --exposure-ms 0.1
    python -m ao_shaping.tools.slm.panel.focus_probe --steps 25 --frames 3

退出码: 0 = 找到焦面 (最佳 1/f 与焦距写进证据文件); 1 = 探测本身失败 (设备报错,
证据文件有 ``error``); 2 = 没找到焦面 (扫描范围内无一点落进可用曝光带);
3 = **光路受阻** (画面根本没有光, 不是「没对上焦」, 是光没到相机)。

🔴 **2 与 3 必须分开**: 光路被挡时画面同样「找不到光斑」, 且**只能靠结构看出**
(峰值停在读出噪声本底 + 无局域结构)。处置不同: 2 重扫焦距 / 挪相机, 3 查
光束→SLM 面板→2f 透镜→CCD 三段光路。判据见 :func:`ao_shaping.utils.image.frame_analysis.assess_spot`。

SLM 面板由实验系统后端工厂 (:func:`ao_shaping.drivers.slm.factory.open_slm`) 生成,
``--cam-type sim`` 在数字孪生 ``SimSLMPib`` 上跑同一扫描。仿真返回**孪生自己的**
最佳 1/f (由孪生几何决定), 不是实验系统测量值, 故证据文件带 ``backend: "sim"``
并显式标注, 防止误当实测。GUI 入口 :func:`probe_session_focus` (侧栏"探测焦面"),
其推荐焦距喂给侧栏离焦叠加块 (``ao_shaping.gui.slm.bench_settings.build_defocus_overlay``)。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Callable, Sequence

import click
import numpy as np
from loguru import logger

from ao_shaping.tools.kernels.bench_kernels import (
    BEAM_RADIUS_PANEL,
    SLM_PANEL_H,
    SLM_PANEL_W,
    fresnel_panel,
)
from ao_shaping.utils.cli.params import option, with_params
from ao_shaping.tools.slm.panel.exposure_adapt import (
    ACCEPT_HIGH as ACCEPT_HIGH,
    ACCEPT_LOW as ACCEPT_LOW,
    TARGET_FRACTION as TARGET_FRACTION,
    ExposureSetting as ExposureSetting,
    ExposureStep as ExposureStep,
    adapt_exposure as adapt_exposure,
    frame_full_scale as frame_full_scale,
    robust_peak as robust_peak,
)
from ao_shaping.utils.image.frame_analysis import (
    BLOCKED_PATH_REASON,
    SpotUsability,
    assess_spot,
)
from ao_shaping.utils.io import paths

#: Probe evidence, next to the exposure and radius probes. 源码检出下的字面量约定
#: (GUI 侧栏文案直接引用它); 实际落盘走 :func:`focus_probe_debug_dir`, 调用时经数据目录
#: 解析器求值 —— 打包成 exe 后 ``data/`` 在 exe 旁边, 不是双击时的 CWD。
FOCUS_PROBE_DEBUG_DIR = Path("data") / "debug" / "bench_settings" / "focus_probe"
#: 未被打补丁时 :data:`FOCUS_PROBE_DEBUG_DIR` 的原始值 (身份哨兵)。
_DEFAULT_FOCUS_PROBE_DEBUG_DIR = FOCUS_PROBE_DEBUG_DIR


def focus_probe_debug_dir() -> Path:
    """焦面探测证据目录 (调用时求值)。

    顺序: 被覆盖的模块常量 (测试 / 调用方 monkeypatch) → 数据目录解析器。
    """
    if FOCUS_PROBE_DEBUG_DIR != _DEFAULT_FOCUS_PROBE_DEBUG_DIR:
        return FOCUS_PROBE_DEBUG_DIR
    return paths.data_subdir("debug", "bench_settings", "focus_probe")

#: Daheng clamps below this; asking for less silently returns ~0.02 ms anyway.
FLOOR_MS = 0.02

#: Coarse sweep of dioptric power (m^-1), symmetric about the plain phase.
#: +-6 m^-1 covers focal lengths of +-167 mm, which corrects a detector offset
#: up to ~200 mm behind the 2f plane on this bench. Beyond that the wrapped
#: phase's fringe period drops under ~6 panel px and diffraction efficiency
#: collapses before the geometry does.
DEFAULT_DIOPTER_RANGE = 6.0
DEFAULT_COARSE_POINTS = 25

#: 曝光策略: ``adapt`` = 逐点自适应曝光 (老行为); ``fixed`` = 整段扫描用同一个曝光。
#:
#: 为什么需要 ``fixed``: 实测峰值不是 ``k*ms``, 而是 ``peak(ms) = k*ms + B`` ——
#: 帧里有一个与曝光无关的加性本底 (实验实测 B≈757 counts, k/B≈24)。所以
#: ``peak/ms`` 只在**同一曝光**下可比, 跨曝光归一化会把本底放大成假信号
#: (R3 证据: 0.05 ms 粗扫曲线干净单调, 混进 0.0935 ms 的细化点后比值必然
#: 偏离 1)。固定曝光扫描下排序用原始峰值, 等价于用常数分母的 ``peak/ms``。
EXPOSURE_MODE_ADAPT = "adapt"
EXPOSURE_MODE_FIXED = "fixed"

#: 固定曝光模式下, 一次 pass 里有点饱和 (clipped) 时最多重测的次数
#: (=> 最多 3 个 pass: 首测 + 2 次收缩曝光后的重测)。
FIXED_EXPOSURE_RETRIES = 2

#: 同曝光复测的守门带: 重显最优点并用**同一曝光**再测一次, 峰值比须落在
#: ``[0.90, 1.111]`` (即 1/0.90)。越界说明单曝光峰值本身不可重复, 排序不可信。
FIXED_REPEAT_MIN = 0.90
FIXED_REPEAT_MAX = 1.111

#: 仿真后端 (``--cam-type sim``) 的默认种子与远场 FFT 补零因子。
#:
#: 补零 4 = 仿真孪生的库默认值 (:data:`slm_pib_sim.FAR_FIELD_PADDING`): 远场
#: 像元够细, 代价可接受。``scripts/slm/run_gs_refine_zernike_sweep.py`` 用 16,
#: 因为它要的是**可分辨的方形目标框**; 本工具只要一个「最佳 1/f」, 4 足够。
SIM_SEED = 0
SIM_FAR_FIELD_PADDING = 4

#: 仿真结果的说明 —— 写进证据文件与日志, 免得它被当成实测焦距引用。
SIM_RESULT_NOTE = (
    "本结果来自仿真后端 (SimSLMPib + SimPibCCD): 它是**仿真几何**自己给出的最佳 "
    "1/f, 不是实验系统实测值, 也不等于实测标定出的焦距"
)


@dataclass(frozen=True)
class FocusPoint:
    """One Fresnel focal length's measurement.

    ``peak_per_ms`` is the only comparable number: ``peak`` alone is not, because
    every point is measured at its own exposure.

    ``spot`` carries the *structural* verdict for this frame (is there a localisable
    spot at all?). It is what lets the sweep tell "the path is blocked" apart from
    "the focus is not where we scanned" -- both look like "no usable point".
    """

    diopter_m1: float
    focal_mm: float
    exposure_ms: float
    peak: float
    peak_fraction: float
    peak_per_ms: float
    fwhm_px: float
    hollowness: float
    status: str
    spot: SpotUsability | None = None


@dataclass(frozen=True)
class FocusProbeResult:
    """The sweep, its winner, and the evidence needed to distrust it."""

    points: tuple[FocusPoint, ...]
    best: FocusPoint | None
    best_focal_mm: float | None
    best_diopter_m1: float | None
    gain_vs_flat: float | None
    linearity_ratio: float | None
    range_m1: tuple[float, float]
    exposure_bounds_ms: tuple[float, float]
    notes: tuple[str, ...]
    #: True when *every* measured point showed a structureless frame: the path is
    #: not delivering light at all. That is a different fault from "no focus" and
    #: gets its own exit code (3) so a caller can tell them apart.
    path_blocked: bool = False
    #: One Chinese sentence naming the fault (operator-facing).
    blockage_reason: str = ""
    #: 本次扫描的曝光策略 (``adapt`` / ``fixed``)。默认 ``adapt``, 老调用点无需改。
    exposure_mode: str = EXPOSURE_MODE_ADAPT
    #: 固定曝光模式下整段扫描用的那一个曝光 (ms); ``adapt`` 时为 ``None``。
    fixed_exposure_ms: float | None = None
    #: 固定曝光模式下的同曝光复测比 (alt_peak / best.peak); ``adapt`` 时为 ``None``。
    #: 固定模式下它就是守门值 —— ``linearity_ratio`` 在那里必须为 ``None``。
    repeat_ratio: float | None = None

    def as_evidence(self) -> dict[str, Any]:
        """JSON-able form, for the probe evidence file."""
        return {
            "best_focal_mm": self.best_focal_mm,
            "best_diopter_m1": self.best_diopter_m1,
            "gain_vs_flat": self.gain_vs_flat,
            "linearity_ratio": self.linearity_ratio,
            "range_m1": list(self.range_m1),
            "exposure_bounds_ms": list(self.exposure_bounds_ms),
            "notes": list(self.notes),
            "path_blocked": self.path_blocked,
            "blockage_reason": self.blockage_reason,
            "exposure_mode": self.exposure_mode,
            "fixed_exposure_ms": self.fixed_exposure_ms,
            "repeat_ratio": self.repeat_ratio,
            "points": [
                {
                    "diopter_m1": p.diopter_m1,
                    "focal_mm": p.focal_mm,
                    "exposure_ms": p.exposure_ms,
                    "peak": p.peak,
                    "peak_fraction": p.peak_fraction,
                    "peak_per_ms": p.peak_per_ms,
                    "fwhm_px": p.fwhm_px,
                    "hollowness": p.hollowness,
                    "status": p.status,
                    "spot": p.spot.as_dict() if p.spot is not None else None,
                }
                for p in self.points
            ],
        }


@dataclass(frozen=True)
class FocusVerdict:
    """在焦判定结论 (纯判定, 不含退出码语义)。

    ``kind`` 三态, 调用方自己映射成退出码:

    * ``"ok"`` —— 在焦, 可以测量;
    * ``"blocked"`` —— 画面里根本没有局域光斑 (光没到相机), 与"离焦"是不同的故障;
    * ``"not_in_focus"`` —— 有光斑但最佳点仍然太宽 (或扫描范围内没有可用测点)。

    ``best_*`` 只在有最佳点时填写, 供调用方写进证据文件。
    """

    kind: str
    verdict: str
    reason: str = ""
    best_fwhm_px: float | None = None
    best_focal_mm: float | None = None
    best_diopter_m1: float | None = None

    @property
    def ok(self) -> bool:
        """是否在焦 (``kind == "ok"``)。"""
        return self.kind == "ok"


def judge_focus(result: FocusProbeResult, *, fwhm_max_px: float) -> FocusVerdict:
    """按"最佳点 FWHM 是否超过门限"判在焦。**不碰设备**, 可离线自检。

    判定顺序 (先排除"根本没光", 再判宽度):

    1. ``result.path_blocked`` ⇒ ``kind="blocked"`` (光路受阻);
    2. ``result.best is None`` ⇒ ``kind="not_in_focus"`` (扫描范围内没有任何点
       落进可用曝光带, 无法判定);
    3. ``result.best.fwhm_px > fwhm_max_px`` ⇒ ``kind="not_in_focus"`` (离焦);
    4. 其余 ⇒ ``kind="ok"``。

    Args:
        result: :func:`sweep_focus` 的产物。
        fwhm_max_px: 在焦允许的最大零级光斑 FWHM (CCD 像素)。

    Returns:
        :class:`FocusVerdict`。
    """
    if result.path_blocked:
        return FocusVerdict(
            kind="blocked",
            verdict="光路受阻 —— 拒绝测量",
            reason=result.blockage_reason or "画面里没有局域光斑 (光没到相机)",
            best_fwhm_px=(float(result.best.fwhm_px) if result.best else None),
        )
    if result.best is None:
        return FocusVerdict(
            kind="not_in_focus",
            verdict="扫描范围内没有任何点落进可用曝光带 —— 拒绝测量",
            reason="无法判定在焦 (没有可用测点)",
        )
    best_fwhm = float(result.best.fwhm_px)
    best = {
        "best_fwhm_px": best_fwhm,
        "best_focal_mm": result.best_focal_mm,
        "best_diopter_m1": result.best_diopter_m1,
    }
    if best_fwhm > float(fwhm_max_px):
        return FocusVerdict(
            kind="not_in_focus",
            verdict=(
                f"不在焦 (最佳点 FWHM {best_fwhm:.2f} px > 门限 "
                f"{float(fwhm_max_px):.0f} px) —— 拒绝测量"
            ),
            reason=f"best_fwhm_px={best_fwhm:.3f} > {float(fwhm_max_px):.3f}",
            **best,
        )
    return FocusVerdict(
        kind="ok",
        verdict=(
            f"在焦 ✓ (最佳点 FWHM {best_fwhm:.2f} px ≤ {float(fwhm_max_px):.0f} px)"
        ),
        **best,
    )


def _measure_frame(
    read_frame: Callable[[], np.ndarray], frames: int
) -> np.ndarray:
    """Average ``frames`` raw frames (mean suppresses temporal noise)."""
    acc: np.ndarray | None = None
    for _ in range(max(int(frames), 1)):
        f = np.asarray(read_frame(), dtype=np.float64)
        acc = f if acc is None else acc + f
    assert acc is not None
    return acc / max(int(frames), 1)


def _measure_point(
    diopter: float,
    *,
    apply_phase: Callable[[np.ndarray], None],
    read_frame: Callable[[], np.ndarray],
    set_exposure_ms: Callable[[float], float],
    start_exposure_ms: float,
    floor_ms: float,
    ceiling_ms: float,
    full_scale: float,
    frames: int,
    discard: int,
    radius_px: float,
    centre_px: tuple[float, float],
    panel_shape: tuple[int, int],
    wavelength_nm: float,
    pixel_um: float,
    fixed_exposure_ms: float | None = None,
) -> FocusPoint:
    """Display one Fresnel focal length and measure it at its own exposure.

    给了 ``fixed_exposure_ms`` 就**只**用那一个曝光: 不跑 :func:`adapt_exposure`,
    也不做平均帧回退 —— 两者都会改变曝光, 而固定曝光扫描的全部意义就是所有点
    同曝光 (见 :data:`EXPOSURE_MODE_FIXED` 上方的本底说明)。
    """
    focal_mm = float("inf") if abs(diopter) < 1e-12 else 1000.0 / float(diopter)
    phase = fresnel_panel(
        focal_mm,
        radius=int(round(radius_px)),
        pupil_center=(int(round(centre_px[0])), int(round(centre_px[1]))),
        panel_shape=panel_shape,
        wavelength_nm=wavelength_nm,
        pixel_um=pixel_um,
    )
    apply_phase(phase)

    if fixed_exposure_ms is not None:
        # 固定曝光: 整段扫描的唯一曝光。没有自适应, 也没有平均帧回退 ——
        # 两者都会改曝光, 而固定曝光扫描的全部意义就是所有点同曝光。
        exposure = float(fixed_exposure_ms)
        set_exposure_ms(exposure)
        for _ in range(int(discard)):
            read_frame()
        frame = _measure_frame(read_frame, frames)
        peak = robust_peak(frame)
        fraction = peak / full_scale if full_scale else 0.0
        # 只把饱和当不可用: 单曝光扫描里离焦点本来就暗, 但暗点仍然可排序;
        # 饱和会把峰值压平, 那才真正毁掉排序。所以这里**没有** "dim" 状态。
        status = "clipped" if fraction > ACCEPT_HIGH else "ok"
    else:
        # A warm start from the previous point is deliberate: adjacent dioptres are
        # physically similar, so one correction step usually suffices. It is only a
        # start -- every point is re-armed, never carried over blindly.
        setting = adapt_exposure(
            set_exposure_ms,
            read_frame,
            start_ms=start_exposure_ms,
            floor_ms=floor_ms,
            ceiling_ms=ceiling_ms,
            full_scale=full_scale,
            discard=discard,
        )

        # Re-check with the averaged frame: averaging lowers noise, so the peak can
        # rise past the band the single-frame adaptation accepted. Backing off once
        # is cheaper than ranking a slightly clipped point as the winner.
        frame = _measure_frame(read_frame, frames)
        peak = robust_peak(frame)
        fraction = peak / full_scale if full_scale else 0.0
        exposure = setting.exposure_ms
        status = setting.status
        if fraction > ACCEPT_HIGH and exposure > floor_ms:
            exposure = max(floor_ms, exposure * TARGET_FRACTION / max(fraction, 1e-9))
            set_exposure_ms(exposure)
            for _ in range(int(discard)):
                read_frame()
            frame = _measure_frame(read_frame, frames)
            peak = robust_peak(frame)
            fraction = peak / full_scale if full_scale else 0.0
            status = "ok" if ACCEPT_LOW <= fraction <= ACCEPT_HIGH else "clipped"

    # 一次测量出**结构**判定: 光斑够不够亮、够不够集中、够不够窄。光路被挡住时
    # 这一步就已经能看出来 —— 那时每个点都只有读出噪声, 帧里没有任何局域结构。
    spot = assess_spot(frame)
    return FocusPoint(
        diopter_m1=float(diopter),
        focal_mm=focal_mm,
        exposure_ms=float(exposure),
        peak=peak,
        peak_fraction=fraction,
        peak_per_ms=peak / exposure if exposure > 0 else 0.0,
        fwhm_px=float(spot.fwhm_px),
        hollowness=float(spot.hollowness),
        status=status,
        spot=spot,
    )


def _parabolic_vertex(
    xs: Sequence[float], ys: Sequence[float]
) -> float | None:
    """Vertex of the parabola through three equally spaced points.

    Returns ``None`` when the middle point is not a maximum or the fit is
    degenerate, so the caller keeps its measured grid point instead of inventing
    an interpolation.
    """
    if len(xs) != 3 or len(ys) != 3:
        return None
    step = float(xs[1] - xs[0])
    if step == 0 or abs(float(xs[2] - xs[1]) - step) > 1e-9 * max(abs(step), 1.0):
        return None
    y0, y1, y2 = (float(v) for v in ys)
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12 or y1 < y0 or y1 < y2:
        return None
    offset = 0.5 * (y0 - y2) / denom
    if not (-1.0 <= offset <= 1.0):
        return None
    return float(xs[1] + offset * step)



def _fp_blocked_verdict(measured, notes):
# Blocked-path verdict block lifted verbatim
    blocked_reason = ""
    path_blocked = False
    if measured:
        verdicts = [p.spot.blocked for p in measured.values() if p.spot is not None]
        if verdicts and all(verdicts):
            path_blocked = True
            blocked_reason = BLOCKED_PATH_REASON
            notes.append(
                f"光路受阻: {len(measured)} 个测点全部没有局域光斑, "
                "画面停在读出噪声本底上"
            )
    return blocked_reason, path_blocked




def _fp_flat_gain(best, measured):
# Flat-reference peak-per-ms gain lifted verbatim
    flat = measured.get(0.0)
    gain: float | None = None
    if best is not None and flat is not None and flat.peak_per_ms > 0:
        gain = best.peak_per_ms / flat.peak_per_ms
    return gain




def _fp_exposure_alt(apply_phase, best, ceiling_ms, centre_px, discard, floor_ms, frames, notes, panel_shape, pixel_um, radius_px, read_frame, set_exposure_ms, wavelength_nm):
# Alternate-exposure linearity probe lifted verbatim
    linearity: float | None = None
    factor: float | None = None
    if best is not None:
        if best.exposure_ms * 0.5 >= floor_ms:
            factor = 0.5
        elif best.exposure_ms * 2.0 <= ceiling_ms:
            factor = 2.0
    if best is not None and factor is not None:
        try:
            apply_phase(
                fresnel_panel(
                    best.focal_mm,
                    radius=int(round(radius_px)),
                    pupil_center=(
                        int(round(centre_px[0])),
                        int(round(centre_px[1])),
                    ),
                    panel_shape=panel_shape,
                    wavelength_nm=wavelength_nm,
                    pixel_um=pixel_um,
                )
            )
            alt_ms = best.exposure_ms * factor
            set_exposure_ms(alt_ms)
            for _ in range(int(discard)):
                read_frame()
            alt_frame = _measure_frame(read_frame, frames)
            alt_peak = robust_peak(alt_frame)
            if alt_peak > 0:
                linearity = (alt_peak / alt_ms) / best.peak_per_ms
                if not (0.8 <= linearity <= 1.25):
                    notes.append(
                        f"曝光线性度 {linearity:.2f} 偏离 1（0.8–1.25；"
                        f"在 ×{factor:g} 曝光下复核）；"
                        "peak/ms 排序可能被相机增益破坏，结论需人工复核"
                    )
        except (RuntimeError, ValueError) as exc:  # pragma: no cover - device
            notes.append(f"线性度复核失败：{exc}")
    return linearity



def _fp_same_exposure_repeat(
    apply_phase,
    best,
    exp_ms,
    centre_px,
    discard,
    frames,
    notes,
    panel_shape,
    pixel_um,
    radius_px,
    read_frame,
    set_exposure_ms,
    wavelength_nm,
) -> float | None:
    """单曝光模式的守门: 重显最优点, 用**同一曝光**再测一次。

    为什么不是跨曝光线性度: 实测峰值含加性本底 (``peak(ms) = k*ms + B``),
    跨曝光比值天然偏离 1, 判不出好坏。单曝光下唯一能守的是「同一点、同曝光
    重测两次峰值差不差」; 差太多就说明排序不可信, 结论要人工复核。

    Returns:
        ``alt_peak / best.peak``; ``best`` 为 ``None`` 或峰值非正时返回 ``None``。
    """
    if best is None or best.peak <= 0:
        return None
    ratio: float | None = None
    try:
        apply_phase(
            fresnel_panel(
                best.focal_mm,
                radius=int(round(radius_px)),
                pupil_center=(
                    int(round(centre_px[0])),
                    int(round(centre_px[1])),
                ),
                panel_shape=panel_shape,
                wavelength_nm=wavelength_nm,
                pixel_um=pixel_um,
            )
        )
        set_exposure_ms(float(exp_ms))
        for _ in range(int(discard)):
            read_frame()
        alt_frame = _measure_frame(read_frame, frames)
        alt_peak = robust_peak(alt_frame)
        if alt_peak > 0:
            ratio = float(alt_peak / best.peak)
            if not (FIXED_REPEAT_MIN <= ratio <= FIXED_REPEAT_MAX):
                notes.append(
                    f"同曝光复测比 {ratio:.3f} 偏离 1（{FIXED_REPEAT_MIN:g}–"
                    f"{FIXED_REPEAT_MAX:g}）: 单曝光峰值本身不可重复, "
                    "整段扫描的排序不可信, 结论需人工复核"
                )
    except (RuntimeError, ValueError) as exc:  # pragma: no cover - device
        notes.append(f"同曝光复测失败：{exc}")
    return ratio



def _fp_fill_coarse_grid(
    measure,
    measured,
    notes,
    *,
    coarse_points: int,
    diopter_range: float,
    diopters: Sequence[float] | None,
    max_extends: int,
) -> tuple[list[float], float, int]:
    """填粗扫网格, 并按需向外扩展; 两种曝光模式共用同一份逻辑。

    Returns:
        ``(grid, step, half)`` —— 供调用方判断边界与重试。
    """
    if diopters is not None:
        grid = [float(d) for d in diopters]
        measured.update({round(d, 9): measure(d) for d in grid})
        return grid, 0.0, 0

    half = int(coarse_points) // 2
    step = float(diopter_range) / max(half, 1)
    grid = [step * k for k in range(-half, half + 1)]
    for d in grid:
        measure(d)

    # Extend outward while the best point is the last one on either side:
    # that means the optimum is outside the scanned range, not inside it.
    for _ in range(int(max_extends)):
        usable = [p for p in measured.values() if p.status == "ok"] or list(
            measured.values()
        )
        best = max(usable, key=lambda p: p.peak_per_ms)
        edge_lo, edge_hi = min(grid), max(grid)
        if best.diopter_m1 >= edge_hi - 1e-9:
            new = [edge_hi + step * k for k in range(1, half + 1)]
            notes.append(
                f"最优点在扫描右边界 {edge_hi:+.2f} m⁻¹，向右扩展到 "
                f"{new[-1]:+.2f} m⁻¹"
            )
        elif best.diopter_m1 <= edge_lo + 1e-9:
            new = [edge_lo - step * k for k in range(1, half + 1)]
            notes.append(
                f"最优点在扫描左边界 {edge_lo:+.2f} m⁻¹，向左扩展到 "
                f"{new[-1]:+.2f} m⁻¹"
            )
        else:
            break
        grid = new
        for d in new:
            if round(d, 9) not in measured:
                measure(d)
    return grid, step, half




def _fp_fine_refine(best, best_diopter, coarse_points, diopter_range, diopters, measure, measured, notes, refine_points):
    # 精扫块自 _fp_pick_best 逐字平移 (#205 第 192 批)
    # A fine sweep around the winner, so "the best of 7 refined points" is
    # really the best and not just the middle of a coarse bracket.
    if int(refine_points) > 2 and best_diopter is not None:
        winner_before_fine = best_diopter
        coarse_step = float(diopter_range) / max(int(coarse_points) // 2, 1)
        span = (
            float(diopter_range) / 10.0
            if diopters is not None
            else abs(coarse_step)
        )
        fine = np.linspace(
            best_diopter - span, best_diopter + span, int(refine_points)
        )
        for d in fine:
            key = round(float(d), 9)
            if key not in measured:
                measure(float(d))
        fine_usable = [p for p in measured.values() if p.status == "ok"]
        if fine_usable:
            fine_best = max(fine_usable, key=lambda p: p.peak_per_ms)
            if fine_best.peak_per_ms > best.peak_per_ms:
                best, best_diopter = fine_best, fine_best.diopter_m1
        # 上面的抛物线 note 记的是**精扫之前**的赢家; 精扫把赢家换掉时它就
        # 与返回的 best_diopter 对不上 (真实 R4: note 说 -0.500, 结果是
        # -0.583), 这里补一条, 让 notes 永远不跟返回值矛盾 (D5 可复算)。
        if abs(float(best_diopter) - float(winner_before_fine)) > 1e-9:
            notes.append(
                f"精扫后最优点改为 {best_diopter:+.3f} m⁻¹ "
                f"(精扫 {int(refine_points)} 点内最高 peak/ms)"
            )
    return best, best_diopter


def _fp_pick_best(coarse_points, diopter_range, diopters, measure, measured, notes, refine_points, usable):
# Best-diopter selection + parabolic refine lifted verbatim
    best: FocusPoint | None = None
    best_diopter: float | None = None
    if usable:
        grid_sorted = sorted(usable, key=lambda p: p.diopter_m1)
        grid_best = max(grid_sorted, key=lambda p: p.peak_per_ms)
        best = grid_best
        best_diopter = grid_best.diopter_m1

        # Refine: a parabola through the winner and its neighbours gives a
        # sub-step estimate; it is only kept if a measurement there confirms it.
        idx = grid_sorted.index(grid_best)
        if 0 < idx < len(grid_sorted) - 1:
            trio = grid_sorted[idx - 1 : idx + 2]
            vertex = _parabolic_vertex(
                [p.diopter_m1 for p in trio], [p.peak_per_ms for p in trio]
            )
            if vertex is not None:
                refined = measure(vertex)
                if refined.status == "ok" and refined.peak_per_ms > best.peak_per_ms:
                    best, best_diopter = refined, refined.diopter_m1
                notes.append(
                    f"抛物线顶点 {vertex:+.3f} m⁻¹，四点复测后取 "
                    f"{best_diopter:+.3f} m⁻¹"
                )

        best, best_diopter = _fp_fine_refine(
            best, best_diopter, coarse_points, diopter_range, diopters,
            measure, measured, notes, refine_points,
        )
    return best, best_diopter



def _fp_fixed_exposure_sweep(coarse_points, ceiling_ms, diopter_range, diopters, fixed_ms, fixed_ms_box, floor_ms, max_extends, measure, measured, notes):
    # 固定曝光重扫块自 sweep_focus 逐字平移 (#205 第 192 批)
    # 固定曝光: 一个 pass = 整张粗扫网格 + 外扩, 全部在同一个曝光下测。
    # 有点饱和就收缩整段曝光后重扫 (最多 FIXED_EXPOSURE_RETRIES 次) ——
    # 只重测饱和点是不够的: 换曝光就得整段重排, 否则又是跨曝光归一化。
    for attempt in range(FIXED_EXPOSURE_RETRIES + 1):
        # measure 闭包只认这只盒子: 收缩后的曝光必须写回去, 否则重试轮仍在旧曝光下测。
        fixed_ms_box[0] = fixed_ms
        measured.clear()
        _fp_fill_coarse_grid(
            measure,
            measured,
            notes,
            coarse_points=coarse_points,
            diopter_range=diopter_range,
            diopters=diopters,
            max_extends=max_extends,
        )
        max_fraction = max(
            (p.peak_fraction for p in measured.values()), default=0.0
        )
        n_clipped = sum(p.status == "clipped" for p in measured.values())
        if max_fraction <= ACCEPT_HIGH:
            break
        new_ms = min(
            max(fixed_ms * TARGET_FRACTION / max(max_fraction, 1e-9), floor_ms),
            ceiling_ms,
        )
        if new_ms >= fixed_ms:
            notes.append(
                f"固定曝光 {fixed_ms:g} ms 仍有过曝 ({n_clipped} 点, "
                f"最大占满量程 {max_fraction:.2f}), 但已到曝光窗口边界, "
                "无法再收缩, 后续结论需人工复核"
            )
            break
        notes.append(
            f"固定曝光扫描 {n_clipped} 个点饱和 (最大占满量程 "
            f"{max_fraction:.2f}), 整段曝光 {fixed_ms:g}→{new_ms:g} ms "
            f"后重扫 (第 {attempt + 1} 次重试)"
        )
        fixed_ms = new_ms
    fixed_ms_box[0] = fixed_ms
    return fixed_ms


def _fp_usable(measured, notes):
    # 跳过点说明块自 sweep_focus 逐字平移 (#205 第 192 批)
    usable = [p for p in measured.values() if p.status == "ok"]
    skipped = [p for p in measured.values() if p.status != "ok"]
    if skipped:
        notes.append(
            f"{len(skipped)} 个点落在可用曝光带之外"
            f"（clipped {sum(p.status == 'clipped' for p in skipped)} / "
            f"dim {sum(p.status == 'dim' for p in skipped)}），未参与排序"
        )
    return usable


def sweep_focus(
    *,
    apply_phase: Callable[[np.ndarray], None],
    read_frame: Callable[[], np.ndarray],
    set_exposure_ms: Callable[[float], float],
    panel_shape: tuple[int, int] = (SLM_PANEL_H, SLM_PANEL_W),
    radius_px: float = float(BEAM_RADIUS_PANEL),
    centre_px: tuple[float, float] = (SLM_PANEL_W / 2.0, SLM_PANEL_H / 2.0),
    coarse_points: int = DEFAULT_COARSE_POINTS,
    diopter_range: float = DEFAULT_DIOPTER_RANGE,
    diopters: Sequence[float] | None = None,
    refine_points: int = 7,
    start_exposure_ms: float = 0.1,
    floor_ms: float = FLOOR_MS,
    ceiling_ms: float = 20.0,
    frames: int = 3,
    discard: int = 2,
    full_scale: float | None = None,
    wavelength_nm: float = 1064.0,
    pixel_um: float = 8.0,
    max_extends: int = 2,
    exposure_mode: str = EXPOSURE_MODE_ADAPT,
) -> FocusProbeResult:
    """Sweep Fresnel focal lengths and return the one that focuses the spot.

    Device-free: every device interaction is a callable, so the whole search runs
    against a synthetic bench in tests. The hardware wrapper is
    :func:`probe_session_focus`.

    Args:
        apply_phase: Display a raw-radian panel phase (settle is the callee's job).
        read_frame: One raw camera frame.
        set_exposure_ms: Set the exposure and return what the device accepted.
        diopters: Explicit sweep in m^-1. When given, ``coarse_points`` and
            ``diopter_range`` are ignored and no outward extension happens.
        frames: Frames averaged per point (the ranking uses the average).
        discard: Frames dropped after every exposure change.
        max_extends: How many times to extend the range when the winner sits on
            its edge (meaning the answer is outside).
        exposure_mode: ``adapt`` (默认) 逐点自适应曝光; ``fixed`` 整段扫描用
            同一个曝光, 有饱和的 pass 收缩曝光后整段重扫 (最多
            ``FIXED_EXPOSURE_RETRIES`` 次)。

    Fixed mode (``EXPOSURE_MODE_FIXED``)
    ------------------------------------
    实测峰值是 ``peak(ms) = k*ms + B`` (B 是与曝光无关的加性本底), 所以跨曝光的
    ``peak/ms`` 归一化不能用来排序 —— 固定模式因此让所有点同曝光, 排序退化为
    原始峰值 (等价于常数分母的 ``peak/ms``), 并把 D3 的跨曝光线性度换成
    **同曝光复测** (:func:`_fp_same_exposure_repeat`)。固定模式下
    ``linearity_ratio`` **必须为 None** —— 调用方只能读 ``repeat_ratio``, 不要
    拿 ``linearity_ratio`` 做判断。
    """
    notes: list[str] = []
    if exposure_mode not in (EXPOSURE_MODE_ADAPT, EXPOSURE_MODE_FIXED):
        raise ValueError(f"未知 exposure_mode: {exposure_mode!r}")
    measured: dict[float, FocusPoint] = {}
    exposure_guess = min(max(float(start_exposure_ms), floor_ms), ceiling_ms)
    # One frame fixes the scale before anything is ranked. Integer frames carry
    # their own maximum; float frames do not, and this bench reports on 0-255.
    if full_scale is None:
        full_scale = frame_full_scale(read_frame())
    scale = float(full_scale)

    # 固定模式: 整段扫描共用这一个曝光; adapt 模式下 None = 逐点自适应。
    fixed_ms: float | None = (
        exposure_guess if exposure_mode == EXPOSURE_MODE_FIXED else None
    )
    # 共享可变单元: 重扫块 (#205 第 192 批) 在循环里收缩曝光, measure 闭包必须
    # 读到**当轮**的值 —— 返回后再同步对 fill_coarse_grid 逐点取帧已经太晚。
    fixed_ms_box: list[float | None] = [fixed_ms]

    def measure(d: float) -> FocusPoint:
        nonlocal exposure_guess
        point = _measure_point(
            d,
            apply_phase=apply_phase,
            read_frame=read_frame,
            set_exposure_ms=set_exposure_ms,
            start_exposure_ms=exposure_guess,
            floor_ms=floor_ms,
            ceiling_ms=ceiling_ms,
            full_scale=scale,
            frames=frames,
            discard=discard,
            radius_px=radius_px,
            centre_px=centre_px,
            panel_shape=panel_shape,
            wavelength_nm=wavelength_nm,
            pixel_um=pixel_um,
            fixed_exposure_ms=fixed_ms_box[0],
        )
        if fixed_ms_box[0] is None:
            exposure_guess = point.exposure_ms
        measured[round(float(d), 9)] = point
        return point

    if fixed_ms is None:
        _fp_fill_coarse_grid(
            measure,
            measured,
            notes,
            coarse_points=coarse_points,
            diopter_range=diopter_range,
            diopters=diopters,
            max_extends=max_extends,
        )
    else:
        fixed_ms = _fp_fixed_exposure_sweep(
            coarse_points, ceiling_ms, diopter_range, diopters, fixed_ms,
            fixed_ms_box, floor_ms, max_extends, measure, measured, notes,
        )

    usable = _fp_usable(measured, notes)

    best, best_diopter = _fp_pick_best(coarse_points, diopter_range, diopters, measure, measured, notes, refine_points, usable)

    gain = _fp_flat_gain(best, measured)

    if exposure_mode == EXPOSURE_MODE_FIXED:
        # D3 换成同曝光复测: 加性本底让跨曝光线性度失去意义 (见 sweep_focus
        # docstring)。固定模式下 linearity_ratio 必须保持 None。
        repeat_ratio: float | None = _fp_same_exposure_repeat(
            apply_phase,
            best,
            float(fixed_ms),
            centre_px,
            discard,
            frames,
            notes,
            panel_shape,
            pixel_um,
            radius_px,
            read_frame,
            set_exposure_ms,
            wavelength_nm,
        )
        linearity: float | None = None
    else:
        # Linearity check at the winner. The whole ranking is peak-per-ms, which is
        # only valid if the sensor is linear in exposure. One extra reading at a
        # different exposure either confirms it or tells the operator to distrust
        # the pick. Halving is preferred; when the winner already sits near the
        # floor (bright bench) there is no room below, so it doubles instead.
        linearity = _fp_exposure_alt(apply_phase, best, ceiling_ms, centre_px, discard, floor_ms, frames, notes, panel_shape, pixel_um, radius_px, read_frame, set_exposure_ms, wavelength_nm)
        repeat_ratio = None

    # 光路受阻的判定: **每个**测点都是一张没有局域结构的画面。
    #
    # 为什么要求「每个点」而不是「最亮的那一个」: 只有当整条扫描线上都找不到光时
    # 才能说「光没到相机」。有一个点还能看到光斑, 就说明光路是通的, 只是焦面不在
    # 扫到的范围里 —— 那是另一件事 (退出码 2), 处置完全不同。
    blocked_reason, path_blocked = _fp_blocked_verdict(measured, notes)

    return FocusProbeResult(
        points=tuple(sorted(measured.values(), key=lambda p: p.diopter_m1)),
        best=best,
        best_focal_mm=None if best is None else best.focal_mm,
        best_diopter_m1=best_diopter,
        gain_vs_flat=gain,
        linearity_ratio=linearity,
        range_m1=(
            (min(p.diopter_m1 for p in measured.values()),
             max(p.diopter_m1 for p in measured.values()))
            if measured
            else (0.0, 0.0)
        ),
        exposure_bounds_ms=(float(floor_ms), float(ceiling_ms)),
        notes=tuple(notes),
        path_blocked=path_blocked,
        blockage_reason=blocked_reason,
        exposure_mode=exposure_mode,
        fixed_exposure_ms=fixed_ms,
        repeat_ratio=repeat_ratio,
    )


# ---------------------------------------------------------------------------
# 硬件入口
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FocusProbeDeviceParams:
    """工厂 ``BenchDeviceParams`` 的结构化实现。

    ``BenchDeviceParams`` 是个 Protocol (结构化类型), 不能直接实例化 ——
    工厂只按属性取用, 所以给一个同形状的载体即可。

    ``video_mode`` 显式给 0 (memory 模式): DVI 模式的 ``open()`` 会挂死,
    驱动层明确禁止那条路。
    """

    cam_type: str
    cam_id: int
    exposure_time_ms: float
    cam_size: int
    slm_number: int
    slm_wavelength: int
    video_mode: int = 0


def _configure_sim_system(seed: int, far_field_padding: int) -> None:
    """把进程级的仿真系统重置到指定的种子与远场补零因子。

    ``reset_system`` 不接受 padding 参数, 所以 padding 是在**任何一次远场求值
    之前**改到新 system 上的 (那时 ``_far_field`` 与 ``_pad_buffer`` 还是
    ``None``, 改动安全)。已装的干扰项 (disturbance) 会被带过去。
    """
    from ao_shaping.drivers.sim.slm_pib_sim import get_system, reset_system

    existing = get_system()
    system = reset_system(seed=seed, disturbance=existing.disturbance)
    system.far_field_padding = int(far_field_padding)


def probe_session_focus(
    slm_number: int = 1,
    cam_type: str = "daheng",
    cam_id: int = 0,
    *,
    exposure_ms: float | None = None,
    radius_px: float | None = None,
    centre_px: tuple[float, float] | None = None,
    diopters: Sequence[float] | None = None,
    coarse_points: int = DEFAULT_COARSE_POINTS,
    diopter_range: float = DEFAULT_DIOPTER_RANGE,
    refine_points: int = 7,
    frames: int = 3,
    max_exposure_ms: float | None = None,
    wavelength_nm: int = 1064,
    debug_dir: Path | None = None,
    sim_seed: int = SIM_SEED,
    sim_far_field_padding: int = SIM_FAR_FIELD_PADDING,
) -> dict[str, Any]:
    """Open the bench, run :func:`sweep_focus`, and return JSON-able evidence.

    The panel is left showing a **plain** phase on exit, not the winner: every
    later run writes its own pattern, so leaving a lens in place would silently
    contaminate the next measurement. The winner is returned and stored by the
    caller, which is what actually applies it.

    The simulation backend's SLM comes from the bench factory
    (:func:`open_slm`), so ``cam_type "sim"`` runs the very same sweep on the
    digital twin. The simulation's winner is its **own** (geometry-decided)
    value, and the evidence says so: ``backend: "sim"`` plus a note.

    Failure never raises — the GUI calls this from a button — and comes back as
    ``{"error": ...}``, matching the radius probe's contract.
    """
    out: dict[str, Any] = {
        "slm_number": int(slm_number),
        "cam_type": cam_type,
        "cam_id": int(cam_id),
    }
    from ao_shaping.drivers.ccd.common import create_camera
    from ao_shaping.drivers.slm.factory import open_slm
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.utils.image.exposure_control import (
        configured_daheng_exposure_limit,
    )

    is_sim = str(cam_type).strip().lower() == "sim"
    if is_sim:
        # 仿真系统必须在**任何一次远场求值之前**就位 (种子 + 补零因子), 否则
        # 第一帧就已经用掉了默认系统的状态。
        _configure_sim_system(int(sim_seed), int(sim_far_field_padding))
        # 仿真产物必须自带「这是仿真给出的值」的标记, 否则它会被当成实测焦距
        # 引用。硬件分支**不加**这些键: 硬件那轮的证据文件字段集逐字不变。
        out["backend"] = "sim"
        out["result_kind"] = "simulation"
        out["sim_seed"] = int(sim_seed)
        out["sim_far_field_padding"] = int(sim_far_field_padding)

    ceiling = float(max_exposure_ms or 0.0) or 20.0
    configured = configured_daheng_exposure_limit()
    if configured > 0:
        ceiling = min(ceiling, configured)
    start = float(exposure_ms or 0.0) or 0.1
    radius = float(radius_px or BEAM_RADIUS_PANEL)
    centre = centre_px
    if centre is None:
        centre = (SLM_PANEL_W / 2.0, SLM_PANEL_H / 2.0)

    def apply_phase(slm: Any, phase: np.ndarray) -> None:
        # ``display_data`` rotates the memory slot itself and waits out the LCOS
        # flip; a fixed ``memory_number`` would be a firmware no-op.
        # 仿真面板没有翻转时间, 等待也没有物理含义 ⇒ 只把灰度图交下去。
        gray = slm.create_phase_from_array(phase)
        if is_sim:
            slm.display_data(gray)
        else:
            slm.display_data(gray, 0.4)

    device_params = _FocusProbeDeviceParams(
        cam_type=cam_type,
        cam_id=int(cam_id),
        exposure_time_ms=float(start),
        cam_size=0,
        slm_number=int(slm_number),
        slm_wavelength=int(wavelength_nm),
        video_mode=0,
    )
    try:
        # 面板: 仿真走后端工厂 (``cam_type="sim"`` ⇒ ``SimSLMPib``, 数字孪生
        # 面板), 硬件仍直接构造 Santec (memory 模式, video_mode=0)。
        #
        # 🔴 **硬件为什么不也走工厂**: ``tests/ao_shaping/tools/slm/
        # test_cli_argv_binding.py`` 的 R3 守卫把 ``Santec`` 这个**符号**换成一个
        # 没有 ``from_params`` 的函数, 用它拦截设备构造; 工厂走的是
        # ``Santec.from_params(params)``, 守卫拦不到, 反而会抛一个与该守卫无关的
        # AttributeError。所以硬件那条构造调用必须留在本文件里。
        if is_sim:
            slm_session = open_slm(device_params)
        else:
            slm_session = Santec(
                slm_number=int(slm_number), wavelength=int(wavelength_nm), video_mode=0
            )
        # 相机的构造与进入顺序逐字不变 (面板先开, 相机后开)。
        with slm_session as slm, create_camera(
            cam_type, int(cam_id), exposure_time_ms=start
        ) as cam:
            # Fact 2: the panel keeps the previous pattern, so start from a
            # *written* plain phase rather than whatever was on the LCOS.
            apply_phase(slm, np.zeros((SLM_PANEL_H, SLM_PANEL_W), dtype=np.float64))

            result = sweep_focus(
                apply_phase=lambda p: apply_phase(slm, p),
                read_frame=lambda: np.asarray(cam.get_numpy_image(n_sample=1)),
                set_exposure_ms=lambda ms: float(
                    cam.reset_exposure_time(float(ms)) or ms
                ),
                radius_px=radius,
                centre_px=(float(centre[0]), float(centre[1])),
                coarse_points=coarse_points,
                diopter_range=diopter_range,
                diopters=diopters,
                refine_points=refine_points,
                start_exposure_ms=start,
                ceiling_ms=ceiling,
                frames=frames,
                wavelength_nm=float(wavelength_nm),
            )
            # Restore a plain phase: see the docstring.
            apply_phase(slm, np.zeros((SLM_PANEL_H, SLM_PANEL_W), dtype=np.float64))
    except Exception as exc:  # 探测失败不该掀翻界面
        logger.exception("SLM {} 焦面探测失败", slm_number)
        out["error"] = str(exc)
        return out

    evidence = result.as_evidence()
    out.update(evidence)
    if is_sim:
        # 证据文件里必须能一眼看出这个「最佳 1/f」是仿真给的。
        out["notes"] = [*out.get("notes", []), SIM_RESULT_NOTE]
    out["radius_px"] = radius
    out["centre_panel_px"] = [float(centre[0]), float(centre[1])]
    target = Path(debug_dir) if debug_dir is not None else focus_probe_debug_dir()
    try:
        target.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        (target / f"slm{slm_number}_{stamp}.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:  # 证据落盘失败不否定已完成的测量
        logger.warning("焦面探测证据写入 {} 失败: {}", target, exc)

    if result.best is None:
        if result.path_blocked:
            # 光路受阻与「没找到焦面」是两件事: 前者要查三段光路, 后者要重扫焦距。
            logger.error(
                "SLM {} 焦面探测：光路受阻 —— {}", slm_number, result.blockage_reason
            )
        else:
            logger.warning("SLM {} 焦面探测：没有任何点落在可用曝光带内", slm_number)
    else:
        logger.info(
            "SLM {} 焦面探测{}：最佳 1/f = {:+.3f} m⁻¹ (f = {:.0f} mm)，"
            "峰值/曝光 {:.0f} counts/ms，相对平场 ×{:.2f}",
            slm_number,
            " (仿真后端)" if is_sim else "",
            result.best_diopter_m1 or 0.0,
            result.best_focal_mm or 0.0,
            result.best.peak_per_ms,
            result.gain_vs_flat or 0.0,
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@dataclass
class FocusProbeParams:
    """CLI surface. Field order is the ``--help`` order (frozen by golden)."""

    slm_number: Annotated[
        int, option("--slm-number", help="SLM 设备编号 (默认 1)")
    ] = 1
    slm_wavelength: Annotated[
        int, option("--slm-wavelength", help="SLM 波长 nm (默认 1064)")
    ] = 1064
    cam_type: Annotated[
        str, option("--cam-type", help="相机类型 (daheng/miicam, 默认 daheng)")
    ] = "daheng"
    cam_id: Annotated[int, option("--cam-id", help="相机 ID (默认 0)")] = 0
    exposure_ms: Annotated[
        float,
        option("--exposure-ms", help="起始曝光 ms (默认 0.1，每个点会自动调整)"),
    ] = 0.1
    radius_px: Annotated[
        float,
        option("--radius-px", help=f"照明半径 面板px (默认 {BEAM_RADIUS_PANEL})"),
    ] = float(BEAM_RADIUS_PANEL)
    centre_x: Annotated[
        float, option("--centre-x", help="入射中心 x 面板px (默认面板中心)")
    ] = SLM_PANEL_W / 2.0
    centre_y: Annotated[
        float, option("--centre-y", help="入射中心 y 面板px (默认面板中心)")
    ] = SLM_PANEL_H / 2.0
    steps: Annotated[
        int, option("--steps", help="粗扫点数 (默认 25，含平场)")
    ] = DEFAULT_COARSE_POINTS
    diopter_range: Annotated[
        float,
        option("--diopter-range", help="粗扫 1/f 半宽 m⁻¹ (默认 6.0)"),
    ] = DEFAULT_DIOPTER_RANGE
    refine: Annotated[
        int, option("--refine", help="最优点附近的细扫点数 (默认 7)")
    ] = 7
    frames: Annotated[
        int, option("--frames", help="每点平均帧数 (默认 3)")
    ] = 3
    max_exposure_ms: Annotated[
        float, option("--max-exposure-ms", help="曝光上限 ms (默认 20)")
    ] = 20.0
    debug_dir: Annotated[
        str,
        option(
            "--debug-dir",
            help=(
                "证据文件落盘目录 (默认 data/debug/bench_settings/focus_probe)。"
                "下一轮把本轮的标定证据放进一个**专属目录**, 报告才不会读到"
                "另一次实验留下的证据"
            ),
        ),
    ] = ""


@click.command()
@with_params(FocusProbeParams, kw_name="params")
def main(params: FocusProbeParams) -> None:
    """在 plain 相位上扫描菲涅尔焦距，找让焦面回到相机的 1/f。"""
    result = probe_session_focus(
        slm_number=params.slm_number,
        cam_type=params.cam_type,
        cam_id=params.cam_id,
        exposure_ms=params.exposure_ms,
        radius_px=params.radius_px,
        centre_px=(params.centre_x, params.centre_y),
        coarse_points=params.steps,
        diopter_range=params.diopter_range,
        refine_points=params.refine,
        frames=params.frames,
        max_exposure_ms=params.max_exposure_ms,
        wavelength_nm=params.slm_wavelength,
        debug_dir=Path(params.debug_dir) if params.debug_dir else None,
    )
    if result.get("error"):
        logger.error("焦面探测失败: {}", result["error"])
        raise SystemExit(1)
    if result.get("best_focal_mm") is None:
        if result.get("path_blocked"):
            # 退出码 3 = 光路受阻, 与 2 (没找到焦面) 区分开: 前者要查
            # 光束→SLM 面板 → 2f 透镜 → CCD 三段光路。
            logger.error("焦面探测：光路受阻 —— {}", result.get("blockage_reason"))
            raise SystemExit(3)
        logger.error("焦面探测：没有任何点落在可用曝光带内，见证据文件")
        raise SystemExit(2)
    logger.info(
        "最佳 1/f = {:+.3f} m⁻¹ (f = {:.0f} mm)，相对平场峰值/曝光 ×{:.2f}",
        result["best_diopter_m1"],
        result["best_focal_mm"],
        result["gain_vs_flat"] or 0.0,
    )
    for note in result.get("notes", []):
        logger.info("  · {}", note)


if __name__ == "__main__":
    main()
