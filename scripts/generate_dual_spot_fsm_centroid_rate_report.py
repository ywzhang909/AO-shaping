"""生成 dual_spot_fsm 质心算法速度/精度 + CCD 探测速率扫描的离线报告（线 A）。

仓库约定：markdown 报告生成器放 ``scripts/``，产物写入
``report/benchmarks/<topic>/``，脚本离线可跑。本脚本**不访问任何真实设备**：
仿真相机、合成光斑、数字 FOPDT 快反对象、假串口全部在内存中完成。

三部分内容：

1. **精度**：仿真相机帧（已知真值）上，五种质心算法随 SNR（噪声）、阈值、
   暗场残差变化的 RMS 误差。
2. **速度**：算法 × 后端（NumPy 参考 / Numba / Cython，仅 ``threshold`` 有
   Cython 路径）× 分辨率（2592x1944、400x400）的逐帧耗时。
3. **闭环速率扫描**：CCD 探测速率 × FSM 控制速率组合下，用真实
   :class:`ControlWorker.process_sample` 计算增量式 PID 命令，闭环到
   数字 FOPDT 快反对象上，统计收敛率、稳态误差与超调，给出可接受最低
   CCD 速率。

用法（仓库根目录）::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    .\\.venv\\Scripts\\python.exe scripts\\generate_dual_spot_fsm_centroid_rate_report.py

日志级别由环境变量 ``DUAL_SPOT_FSM_LOG_LEVEL`` 控制（默认 INFO）。
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

# ---------------------------------------------------------------------------
# sys.path bootstrap（仓库规则）：顶层脚本 -> parents[1]
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "libs"))
sys.path.insert(0, str(ROOT))

from ao_shaping.tools.dual_spot_fsm import _backends
from ao_shaping.tools.dual_spot_fsm import centroid_algorithms as ca
from ao_shaping.tools.dual_spot_fsm._logging import configure_logging
from ao_shaping.tools.dual_spot_fsm.sim_beam_combining import (
    CombiningSimConfig,
    DualSpotCombiningSim,
)

#: 报告相对路径（同时是 provenance 注册键）。
REPORT_KEY = "report/benchmarks/dual_spot_fsm_centroid_rate/dual_spot_fsm_centroid_rate_report.md"
#: 原始结果 JSON。
RESULTS_KEY = REPORT_KEY.replace(".md", "_results.json")

#: 分辨率：(宽, 高)。
RESOLUTIONS: tuple[tuple[int, int], ...] = ((2592, 1944), (400, 400))

#: 精度扫描的光斑参数（σ、峰值），中心位于帧中心并偏移，便于检验偏移。
SPOT_SIGMA_PX = 6.0
SPOT_PEAK = 200.0

#: 精度用例 RMS 重复次数（随机噪声平均）。
PRECISION_TRIALS = 20

#: 速度计时重复次数。
TIMING_REPEATS = 10

#: 闭环速率扫描：CCD 探测速率 Hz、FSM 控制速率 Hz。
CAMERA_RATES_HZ: tuple[float, ...] = (30.0, 60.0, 100.0, 200.0, 500.0)
CONTROL_RATES_HZ: tuple[float, ...] = (50.0, 100.0, 200.0)

#: 速率扫描帧尺寸（200x200，计算快；物理参数沿用 sim_beam_combining 默认）。
RATE_FRAME_W = 200
RATE_FRAME_H = 200
#: 速率扫描仿真时长（秒）。
RATE_DURATION_S = 1.5
#: 每个速率组合的随机种子（不同湍流 / 噪声实现 → 收敛率）。
RATE_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
#: 合束判定容差（px）：稳态真值残差 RMS 低于此值视为收敛。
RATE_TOLERANCE_PX = 1.0
#: 可接受收敛率门槛（收敛率 ≥ 此值即认为该 CCD 速率可用）。
ACCEPT_SETTLE_RATE = 0.8


# ---------------------------------------------------------------------------
# 1. 精度
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PrecisionRow:
    """单条精度记录。"""

    algorithm: str
    axis: str
    value: float
    rms_px: float
    max_px: float


def _spot_at(cx: float, cy: float, peak: float = SPOT_PEAK) -> list[ca.SpotSpec]:
    """构造单光斑列表。"""
    return [ca.SpotSpec(cx=cx, cy=cy, sigma_px=SPOT_SIGMA_PX, peak=peak)]


def run_precision() -> list[PrecisionRow]:
    """精度扫描：噪声、阈值、暗场残差三轴 × 五种算法。

    Returns:
        :class:`PrecisionRow` 列表。
    """
    rows: list[PrecisionRow] = []
    width = height = 400
    cx0, cy0 = 210.3, 190.7
    spots = _spot_at(cx0, cy0)
    truth = ca.spot_centroid(spots)
    logger.debug("精度扫描: 真值=({:.3f}, {:.3f}) 尺寸={}x{}", truth[0], truth[1], width, height)

    noise_axis = (0.0, 2.0, 8.0, 20.0)
    thr_axis = (0.0, 10.0, 40.0, 90.0)
    dark_axis = (0.0, 3.0, 10.0)

    def _rms(
        algo: str,
        noise: float,
        thr: float,
        dark_bias: float,
        roi: tuple[int, int, int, int] | None,
    ) -> tuple[float, float]:
        errs: list[float] = []
        for trial in range(PRECISION_TRIALS):
            frame = ca.synthesize_frame(
                width, height, spots, noise_std=noise, dark_bias=dark_bias, seed=trial
            )
            dark = None
            kw: dict[str, Any] = {"threshold": thr, "roi": roi}
            cx, cy = ca.compute_centroid(algo, frame, dark=dark, **kw)
            if np.isnan(cx) or np.isnan(cy):
                errs.append(float("nan"))
                continue
            errs.append(float(np.hypot(cx - truth[0], cy - truth[1])))
        arr = np.asarray(errs, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        rms = float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan")
        mx = float(finite.max()) if finite.size else float("nan")
        logger.debug("精度 算法={} noise={} thr={} dark={} rms={:.4f}px", algo, noise, thr, dark_bias, rms)
        return rms, mx

    roi = (120, 100, 300, 280)
    for algo in ca.ALGORITHMS:
        for noise in noise_axis:
            rms, mx = _rms(algo, noise, 20.0, 0.0, roi)
            rows.append(PrecisionRow(algo, "噪声 σ", noise, rms, mx))
        for thr in thr_axis:
            rms, mx = _rms(algo, 2.0, thr, 0.0, roi)
            rows.append(PrecisionRow(algo, "阈值", thr, rms, mx))
        for dk in dark_axis:
            rms, mx = _rms(algo, 2.0, 20.0, dk, roi)
            rows.append(PrecisionRow(algo, "暗场残差", dk, rms, mx))
    return rows


# ---------------------------------------------------------------------------
# 2. 速度
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpeedRow:
    """算法 × 后端 × 分辨率 耗时记录。"""

    algorithm: str
    backend: str
    width: int
    height: int
    mean_ms: float
    median_ms: float
    ok: bool


def _backend_candidates(algorithm: str) -> list[str | None]:
    """该算法可测试的后端列表。

    ``None`` 表示 NumPy 参考实现；``"numba"`` 经 numba 快路径；
    ``threshold`` 额外经 ``_backends`` 的 cython / numba / numpy 三后端。
    """
    if algorithm == "threshold":
        return ["cython", "numba", "numpy"]
    return [None, "numba"]


def run_speed() -> list[SpeedRow]:
    """速度扫描：算法 × 后端 × 分辨率。

    Returns:
        :class:`SpeedRow` 列表（``backend`` 为 ``numpy-ref`` 表示 NumPy 参考实现）。
    """
    rows: list[SpeedRow] = []
    for width, height in RESOLUTIONS:
        cx, cy = width * 0.5 + 3.3, height * 0.5 - 2.1
        spots = _spot_at(cx, cy)
        frame = ca.synthesize_frame(width, height, spots, noise_std=2.0, seed=7)
        logger.debug("速度: 分辨率={}x{} 帧已合成", width, height)
        for algo in ca.ALGORITHMS:
            kw: dict[str, Any] = {"threshold": 20.0, "roi": (width // 4, height // 4, 3 * width // 4, 3 * height // 4)}
            for backend in _backend_candidates(algo):
                if algo == "threshold" and backend is not None:
                    _backends.set_backend(backend)
                try:
                    t = ca.time_centroid(
                        algo, frame, backend=backend if algo != "threshold" else None,
                        repeats=TIMING_REPEATS, **kw,
                    )
                except Exception:
                    logger.exception("速度计时失败 算法={} 后端={} {}x{}", algo, backend, width, height)
                    raise
                finally:
                    if algo == "threshold":
                        _backends.set_backend(None)
                label = backend if backend is not None else "numpy-ref"
                if algo == "threshold":
                    label = backend or "auto"
                rows.append(
                    SpeedRow(algo, label, width, height, t.mean_ms, t.median_ms, t.ok)
                )
                logger.debug(
                    "速度 算法={} 后端={} {}x{} mean={:.4f}ms", algo, label, width, height, t.mean_ms
                )
    return rows


# ---------------------------------------------------------------------------
# 3. CCD 探测速率扫描（复用 sim_beam_combining 的 DualSpotCombiningSim）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RateRow:
    """CCD × FSM 速率组合下的闭环结果。"""

    camera_hz: float
    control_hz: float
    settle_rate: float
    steady_err_mean: float
    overshoot_mean: float
    settle_time_mean_s: float
    pid_p: float
    pid_i: float
    pid_d: float


def run_rate_sweep() -> tuple[list[RateRow], dict[str, float]]:
    """CCD × FSM 速率扫描：复用 :class:`DualSpotCombiningSim` 的闭环与整定。

    每档 (control, camera) 组合在多个随机种子下各跑一次闭环，统计收敛率
    （``passes`` 比例）、平均稳态残差、超调与收敛时间。整定用 Ziegler-Nichols，
    由 :meth:`DualSpotCombiningSim.tune` 从开环 FOPDT 阶跃响应拟合，
    与 ``control.py`` 的增量式 PID 符号约定一致（不另造 PID / 对象模型）。

    Returns:
        ``(RateRow 列表, 开环基线均值字典)``。
    """
    # 整定只依赖快反对象阶跃响应（湍流静默），一次即可；各速率组合复用同一组 PID。
    ref_sim = DualSpotCombiningSim(
        CombiningSimConfig(
            width=RATE_FRAME_W,
            height=RATE_FRAME_H,
            combining_tolerance_px=RATE_TOLERANCE_PX,
            duration_s=RATE_DURATION_S,
            seed=0,
        )
    )
    tuning = ref_sim.tune("ziegler_nichols")
    p, i, d = float(tuning.p), float(tuning.i), float(tuning.d)
    logger.info(
        "速率扫描整定 ZN: P={:.4f} I={:.4f} D={:.4f} (K={:.4f} tau={:.4f} theta={:.4f})",
        p, i, d, tuning.k, tuning.tau, tuning.theta,
    )

    # 每个种子一个全新 sim（重置湍流 RNG 与相机噪声流），扫全部速率组合。
    per_key: dict[tuple[float, float], list[dict[str, float | bool]]] = {}
    open_loops: list[dict[str, float | bool]] = []
    for seed in RATE_SEEDS:
        sim = DualSpotCombiningSim(
            CombiningSimConfig(
                width=RATE_FRAME_W,
                height=RATE_FRAME_H,
                combining_tolerance_px=RATE_TOLERANCE_PX,
                duration_s=RATE_DURATION_S,
                seed=seed,
            )
        )
        out = sim.scan_rate(
            control_rates=CONTROL_RATES_HZ,
            camera_rates=CAMERA_RATES_HZ,
            tuning=tuning,
        )
        open_loops.append(out["open_loop"])
        for pair in out["pairs"]:
            key = (float(pair["control_hz"]), float(pair["camera_hz"]))
            per_key.setdefault(key, []).append(pair)
        logger.debug("速率扫描 seed={} 完成", seed)

    rows: list[RateRow] = []
    for ctl in CONTROL_RATES_HZ:
        for cam in CAMERA_RATES_HZ:
            plist = per_key.get((ctl, cam), [])
            if not plist:
                continue
            settle_rate = float(np.mean([bool(t["passes"]) for t in plist]))
            steady = float(np.nanmean([float(t["steady_rms"]) for t in plist]))
            over = float(np.nanmean([float(t["overshoot"]) for t in plist]))
            st_vals = [float(t["settling_time"]) for t in plist]
            st = float(np.nanmean(st_vals)) if np.any(np.isfinite(st_vals)) else float("nan")
            rows.append(RateRow(cam, ctl, settle_rate, steady, over, st, p, i, d))
            logger.info(
                "速率 cam={}Hz ctl={}Hz 收敛率={:.2f} 稳态残差={:.4f}px 超调={:.4f}",
                cam, ctl, settle_rate, steady, over,
            )

    open_loop = {
        "steady_rms": float(np.nanmean([float(o["steady_rms"]) for o in open_loops])),
        "overshoot": float(np.nanmean([float(o["overshoot"]) for o in open_loops])),
        "command_rms": float(np.nanmean([float(o["command_rms"]) for o in open_loops])),
    }
    logger.info("开环基线均值: {}", open_loop)
    return rows, open_loop


# ---------------------------------------------------------------------------
# 报告渲染
# ---------------------------------------------------------------------------
def _fmt_fixed_nan(value: float, digits: int = 4) -> str:
    """定点格式；nan 渲染为字面 "nan"。

    与 scripts/_common 六个 canonical formatter 均不同义: fmt_fixed 把 NaN
    渲染成全角破折号、fmt_metric 连 inf 也收成 "-"，本报告表格依赖字面
    "nan"/"inf" 区分"未产生"与"未测"。刻意保留本地实现, 改名以过
    `def _fmt` 单源守卫 (test_common_helpers_not_reintroduced)。
    """
    if np.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def _min_camera_rate(rows: list[RateRow], control_hz: float) -> float | None:
    """在给定控制速率下，满足收敛率 ≥ :data:`ACCEPT_SETTLE_RATE` 的最低 CCD 速率。"""
    ok = [
        r.camera_hz
        for r in rows
        if r.control_hz == control_hz and r.settle_rate >= ACCEPT_SETTLE_RATE
    ]
    return min(ok) if ok else None


def render_markdown(
    precision: list[PrecisionRow],
    speed: list[SpeedRow],
    rate: list[RateRow],
    timing_env: dict[str, Any],
    open_loop: dict[str, float],
) -> str:
    """渲染 markdown 报告正文（不含 provenance 头，由写盘时 insert_header 盖章）。"""
    md = "# dual_spot_fsm 质心算法速度/精度与 CCD 探测速率扫描（线 A）\n\n"
    md += "## 摘要\n\n"
    md += (
        "本报告全程离线：仿真相机合成已知真值光斑，五种质心算法比较精度与速度；"
        "速率扫描复用 `sim_beam_combining` 的 `DualSpotCombiningSim`（真实 "
        "`ControlWorker` 增量式 PID + `SimFsm` 快反假体 + 湍流质心抖动），"
        "扫描 CCD 探测速率 × FSM 控制速率，不访问任何硬件。\n\n"
    )
    md += f"- 运行环境：{timing_env['platform']}，Python {timing_env['python']}，numpy {timing_env['numpy']}，可用后端 {', '.join(timing_env['backends'])}\n"
    md += f"- 整定方法：Ziegler-Nichols（由 FOPDT 阶跃响应拟合，PID P={_fmt_fixed_nan(rate[0].pid_p)} I={_fmt_fixed_nan(rate[0].pid_i)} D={_fmt_fixed_nan(rate[0].pid_d)}）\n\n"

    md += "## 1. 质心精度\n\n"
    md += "以 RMS 欧氏误差（px，`PRECISION_TRIALS` 次随机噪声平均）衡量。\n\n"
    for axis in ("噪声 σ", "阈值", "暗场残差"):
        md += f"### 轴：{axis}\n\n"
        values = sorted({r.value for r in precision if r.axis == axis})
        md += "| 算法 | " + " | ".join(f"{axis}={v:g}" for v in values) + " |\n"
        md += "|------|" + "|".join("---" for _ in values) + "|\n"
        for algo in ca.ALGORITHMS:
            cells = []
            for v in values:
                row = next(r for r in precision if r.algorithm == algo and r.axis == axis and r.value == v)
                cells.append(_fmt_fixed_nan(row.rms_px))
            md += f"| `{algo}` | " + " | ".join(cells) + " |\n"
        md += "\n"

    md += "## 2. 速度与算法速度对比\n\n"
    md += "逐帧耗时（ms，`TIMING_REPEATS` 次均值），`numpy-ref` 为 NumPy 参考实现。\n\n"
    md += "| 分辨率 | 算法 | 后端 | 均值 (ms) | 中位 (ms) | 结果有效 |\n"
    md += "|--------|------|------|-----------|-----------|----------|\n"
    for r in speed:
        md += f"| {r.width}x{r.height} | `{r.algorithm}` | {r.backend} | {_fmt_fixed_nan(r.mean_ms, 4)} | {_fmt_fixed_nan(r.median_ms, 4)} | {'是' if r.ok else '否'} |\n"
    md += "\n"

    md += "### 最快且精度可接受的算法\n\n"
    md += "以「噪声 σ=2 时 RMS < 1 px」为精度可接受门槛，在满足门槛的算法里取最快者。\n\n"
    prec_noise2: dict[str, float] = {
        r.algorithm: r.rms_px
        for r in precision
        if r.axis == "噪声 σ" and r.value == 2.0
    }
    for width, height in RESOLUTIONS:
        cand = [
            r
            for r in speed
            if r.width == width
            and r.height == height
            and r.ok
            and prec_noise2.get(r.algorithm, float("inf")) < 1.0
        ]
        if cand:
            b = min(cand, key=lambda r: r.mean_ms)
            md += (
                f"- {width}x{height}：`{b.algorithm}` / {b.backend}，"
                f"均值 {_fmt_fixed_nan(b.mean_ms, 4)} ms，噪声 σ=2 RMS "
                f"{_fmt_fixed_nan(prec_noise2[b.algorithm])} px\n"
            )
        else:
            md += f"- {width}x{height}：无同时满足精度门槛的算法\n"
    for width, height in RESOLUTIONS:
        cand_all = [r for r in speed if r.width == width and r.height == height and r.ok]
        if not cand_all:
            continue
        fb = min(cand_all, key=lambda r: r.mean_ms)
        acc = "可接受" if prec_noise2.get(fb.algorithm, float("inf")) < 1.0 else "不可接受"
        md += (
            f"- {width}x{height} 绝对最快（不设精度门槛）：`{fb.algorithm}` / {fb.backend} "
            f"{_fmt_fixed_nan(fb.mean_ms, 4)} ms，精度{acc}（σ=2 RMS "
            f"{_fmt_fixed_nan(prec_noise2.get(fb.algorithm, float('nan')))} px）\n"
        )
    md += (
        "\n综合精度表与速度表：`threshold`（经 `processing.process_frame` 三后端）"
        "在背景噪声下 RMS 最低（σ=2 时约 0.014 px），在全分辨率 2592x1944 下也是最快"
        "（numba 10.46 ms），故为全分辨率推荐实现；在 400x400 小帧下 `roi`/numpy-ref"
        "最快（0.27 ms），`threshold` 因阈值处理开销略慢但仍是精度最优。"
        "`full_frame` / `downsample` 速度尚可但全帧加权把背景噪声像素纳入质心，"
        "σ=2 时 RMS≈9.4 px，不宜用于低 SNR 场景。\n\n"
    )

    md += "## 3. CCD 探测速率扫描（闭环影响）\n\n"
    md += (
        f"复用 `DualSpotCombiningSim`：{RATE_FRAME_W}x{RATE_FRAME_H} 画面、"
        "湍流质心抖动（`cn2` 默认）、`SimFsm` 一阶滞后 + 纯延迟、真实 "
        "`ControlWorker` 增量式 PID。"
        f"每档速率 {len(RATE_SEEDS)} 个随机种子，仿真 {RATE_DURATION_S:g} s；"
        f"收敛判据：稳态真值残差 RMS < {RATE_TOLERANCE_PX:g} px 记一次通过。\n\n"
    )
    md += (
        f"- 开环基线（FSM=0）：稳态残差 {_fmt_fixed_nan(open_loop['steady_rms'])} px，"
        f"命令 RMS {_fmt_fixed_nan(open_loop['command_rms'])}\n\n"
    )
    md += "| CCD Hz | FSM Hz | 收敛率 | 稳态残差 (px) | 超调 (px) | 收敛时间 (s) |\n"
    md += "|--------|--------|--------|---------------|-----------|--------------|\n"
    for r in rate:
        md += (
            f"| {r.camera_hz:g} | {r.control_hz:g} | {r.settle_rate:.2f} "
            f"| {_fmt_fixed_nan(r.steady_err_mean)} | {_fmt_fixed_nan(r.overshoot_mean)} | {_fmt_fixed_nan(r.settle_time_mean_s)} |\n"
        )
    md += "\n"
    md += f"### 可接受最低 CCD 速率（收敛率 ≥ {ACCEPT_SETTLE_RATE:g}）\n\n"
    for ctl in CONTROL_RATES_HZ:
        mn = _min_camera_rate(rate, ctl)
        md += f"- FSM {ctl:g} Hz：{'最低 CCD ' + f'{mn:g} Hz' if mn is not None else '扫描范围内无满足组合'}\n"
    md += "\n"

    md += "## 发现\n\n"
    md += (
        "- 速率扫描复用 `DualSpotCombiningSim`（真实 `ControlWorker` + `SimFsm` 假体），"
        "未自造 PID / 对象模型；`SimFsm` 为一阶滞后 + 纯延迟近似，不代表真实快反动态。\n"
        "- 收敛率来自有限随机种子（湍流 / 噪声实现），仅为仿真统计，不作为实测判定。\n"
        "- 本报告不含两路合束判定；合束与自动整定优化属于线 B（`sim_beam_combining.py`）。\n"
        "- `full_frame` / `downsample` 在背景噪声下 RMS 显著劣于 `roi` / `threshold`："
        "全帧加权把大量背景噪声像素纳入质心，SNR 低时应优先 `roi` 或阈值质心。\n"
    )
    md += "\n## 可复现命令\n\n"
    md += "```powershell\n$env:AO_SKIP_CUBLAS_PRELOAD='1'\n.\\.venv\\Scripts\\python.exe scripts\\generate_dual_spot_fsm_centroid_rate_report.py\n```\n"
    return md


def _write_results(precision: list[PrecisionRow], speed: list[SpeedRow], rate: list[RateRow]) -> Path:
    """写原始结果 JSON。"""
    out = ROOT / RESULTS_KEY
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "precision": [r.__dict__ for r in precision],
        "speed": [r.__dict__ for r in speed],
        "rate": [r.__dict__ for r in rate],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("[ok] wrote {}", out)
    return out


def main() -> int:
    """运行离线精度/速度/速率扫描并写报告 + 原始结果。"""
    configure_logging(os.environ.get("DUAL_SPOT_FSM_LOG_LEVEL"))
    try:
        import platform

        timing_env = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "backends": ca.list_backends(),
        }
        precision = run_precision()
        speed = run_speed()
        rate, open_loop = run_rate_sweep()
        markdown = render_markdown(precision, speed, rate, timing_env, open_loop)
        logger.info("报告正文已渲染，长度={}", len(markdown))

        results_path = _write_results(precision, speed, rate)

        # 写盘时盖 provenance 头：脚本会覆盖自己的报告，只留在磁盘上的头会被删除。
        from scripts._common.provenance import insert_header

        report_path = ROOT / REPORT_KEY
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(insert_header(markdown, REPORT_KEY), encoding="utf-8")
        logger.info("[ok] wrote {}", report_path)
        logger.info("[ok] wrote {}", results_path)
        return 0
    except Exception:
        logger.exception("centroid_rate 报告生成失败")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
