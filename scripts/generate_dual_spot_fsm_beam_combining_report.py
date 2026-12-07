"""生成 dual_spot_fsm 双光斑 FSM 合束离线仿真报告（线 B）。

仓库约定：markdown 报告生成器放 ``scripts/``（``generate_*_report.py``），产物
写入 ``report/benchmarks/<topic>/``，脚本离线可跑。本脚本**不访问任何真实设备**：
湍流相位屏、仿真相机、数字 FOPDT 快反对象、假串口全部在内存中完成。

内容：

1. **物理假设与合束判据**：湍流（Kolmogorov/von Karman 相位屏 → 圆盘最小二乘
   倾斜 → OU 时间相关）、FSM 动力学（一阶滞后 + 纯延迟）、判据容差。
2. **开环基线**：无控制时两路光斑的稳态残差。
3. **自动整定**：开环阶跃响应 → FOPDT 拟合 → ZN / Cohen-Coon / AMIGO，
   各自的闭环稳态残差与合束通过情况。
4. **优化**：以整定值为基点的网格搜索与 Nelder-Mead，比较收敛时间与目标值。
5. **速率扫描**：CCD 探测速率 × FSM 控制速率组合下的收敛率与最低可接受速率。
6. **算法速度与实时预算**：质心变体 × 后端、整定公式、优化收敛、湍流/渲染的
   耗时对照，并按 CCD / FSM 速率换算每帧/每步预算，标注实时瓶颈。

用法（仓库根目录）::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    .\\.venv\\Scripts\\python.exe scripts\\generate_dual_spot_fsm_beam_combining_report.py

日志级别由环境变量 ``DUAL_SPOT_FSM_LOG_LEVEL`` 控制（默认 INFO）。
"""

from __future__ import annotations

import json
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

from scripts._common import fmt_signed

from ao_shaping.tools.dual_spot_fsm.sim_beam_combining import (
    CombiningSimConfig,
    DualSpotCombiningSim,
    benchmark_tuning_formulas,
    configure_logging,
    run_speed_benchmark,
)

#: 报告相对路径（同时是 provenance 注册键）。
REPORT_KEY = (
    "report/benchmarks/dual_spot_fsm_beam_combining/"
    "dual_spot_fsm_beam_combining_report.md"
)

#: 与报告同目录的原始结果（正文以 inline code 引用，不做链接）。
RESULTS_KEY = REPORT_KEY.replace(".md", "_results.json")

#: 整定方法（与 tuning.TUNING_METHODS 对齐）。
METHODS = ("ziegler_nichols", "cohen_coon", "amigo")

#: 报告口径的仿真主参数（与默认 ``CombiningSimConfig`` 一致）。
BASE_CFG: dict[str, Any] = {
    "width": 200,
    "height": 200,
    "duration_s": 2.0,
    "control_rate_hz": 100.0,
    "camera_rate_hz": 50.0,
    "noise_std": 2.0,
    "cn2": 1e-13,
    "turbulence_decorrelation_s": 1.0,
}

#: 速率扫描的 CCD 探测速率与 FSM 控制速率（Hz）。
SCAN_CAMERA_RATES: tuple[float, ...] = (25.0, 50.0, 100.0)
SCAN_CONTROL_RATES: tuple[float, ...] = (50.0, 100.0, 200.0)

#: 收敛判据：稳态真值残差 RMS < 该值（px）记一次通过。
COMBINING_TOLERANCE_PX = 1.0

#: 收敛率阈值：速率组合的通过比例 ≥ 该值视为可接受。
ACCEPT_SETTLE_RATE = 0.8

#: 每帧/每步实时预算判定阈值：耗时占周期比例超过该值视为瓶颈。
BUDGET_RATIO = 0.5


@dataclass
class TuningRow:
    """一种整定方法的闭环结果行。"""

    method: str
    p: float
    i: float
    d: float
    k: float
    tau: float
    theta: float
    steady_rms: float
    command_rms: float
    passes: bool


def _fmt_signed(value: float, digits: int = 4) -> str:
    """统一数值格式（带符号，便于看方向）；单一事实源 = scripts._common.fmt_signed。"""
    return fmt_signed(value, spec=f"+.{digits}f")


def _run() -> dict[str, Any]:
    """跑全部离线用例；返回可序列化结果字典。"""
    t0 = time.perf_counter()
    cfg = CombiningSimConfig(**BASE_CFG)
    sim = DualSpotCombiningSim(cfg)

    # 开环基线。
    logger.info("运行开环基线（FSM=0）")
    open_loop = sim.run_open_loop()
    open_summary = open_loop.summary()

    # 自动整定：开环阶跃 → FOPDT → 三公式。
    sr = sim.step_response(step_size=100.0, step_time=0.5)
    tuning_rows: list[TuningRow] = []
    for method in METHODS:
        tuning = sim.tune(method)
        cl = sim.run_closed_loop(tuning.p, tuning.i, tuning.d)
        tuning_rows.append(
            TuningRow(
                method=method,
                p=tuning.p,
                i=tuning.i,
                d=tuning.d,
                k=tuning.k if tuning.k is not None else float("nan"),
                tau=tuning.tau if tuning.tau is not None else float("nan"),
                theta=tuning.theta if tuning.theta is not None else float("nan"),
                steady_rms=cl.steady_rms,
                command_rms=cl.command_rms,
                passes=cl.passes,
            )
        )
        logger.info("整定 {}: PID=({},{},{}) 闭环稳态残差 {:.4f} px",
                    method, tuning.p, tuning.i, tuning.d, cl.steady_rms)

    # 优化：以 AMIGO 为基点（在默认湍流下最稳），网格 vs Nelder-Mead。
    base = sim.tune("amigo")
    t_opt0 = time.perf_counter()
    grid_best, grid_obj, grid_evals = sim.optimize_grid(
        base=base, duration_s=1.0, n_points=7,
    )
    grid_wall = time.perf_counter() - t_opt0
    grid_cl = sim.run_closed_loop(grid_best[0], grid_best[1], grid_best[2])

    t_opt1 = time.perf_counter()
    nm_best, nm_obj, nm_evals = sim.optimize_nelder_mead(
        base=base, duration_s=1.0,
    )
    nm_wall = time.perf_counter() - t_opt1
    nm_cl = sim.run_closed_loop(nm_best[0], nm_best[1], nm_best[2])

    # 速率扫描：用整定出的 PID 在 CCD × FSM 组合下统计收敛率。
    tuning_for_scan = sim.tune("amigo")
    scan = sim.scan_rate(
        control_rates=SCAN_CONTROL_RATES,
        camera_rates=SCAN_CAMERA_RATES,
        tuning=tuning_for_scan,
    )
    # 收敛率按控制速率聚合（同一控制速率下不同 CCD 速率的通过比例）。
    per_control: dict[float, list[bool]] = {}
    for pair in scan["pairs"]:
        per_control.setdefault(pair["control_hz"], []).append(bool(pair["passes"]))
    settle_by_control: dict[float, float] = {
        ctrl: sum(flags) / len(flags) for ctrl, flags in per_control.items()
    }

    # 算法速度与实时预算。
    speed = run_speed_benchmark(cfg)

    return {
        "open_loop": open_summary,
        "tuning": [r.__dict__ for r in tuning_rows],
        "optimization": {
            "grid": {
                "name": "grid",
                "p": grid_best[0],
                "i": grid_best[1],
                "d": grid_best[2],
                "objective": grid_obj,
                "evals": grid_evals,
                "wall_s": grid_wall,
                "steady_rms": grid_cl.steady_rms,
                "passes": grid_cl.passes,
            },
            "nelder_mead": {
                "name": "nelder_mead",
                "p": nm_best[0],
                "i": nm_best[1],
                "d": nm_best[2],
                "objective": nm_obj,
                "evals": nm_evals,
                "wall_s": nm_wall,
                "steady_rms": nm_cl.steady_rms,
                "passes": nm_cl.passes,
            },
        },
        "rate_scan": {
            "pairs": scan["pairs"],
            "open_loop": scan["open_loop"],
            "settle_by_control": settle_by_control,
        },
        "speed": speed,
        "wall_s": time.perf_counter() - t0,
        "params": {
            "width": cfg.width,
            "height": cfg.height,
            "spot_sigma_px": cfg.spot_sigma_px,
            "peak_intensity": cfg.peak_intensity,
            "noise_std": cfg.noise_std,
            "cn2": cfg.cn2,
            "n_grid": cfg.n_grid,
            "aperture_size": cfg.aperture_size,
            "wavelength": cfg.wavelength,
            "l_max": cfg.l_max,
            "l_min": cfg.l_min,
            "propagation_distance": cfg.propagation_distance,
            "disc_fraction": cfg.disc_fraction,
            "turbulence_decorrelation_s": cfg.turbulence_decorrelation_s,
            "k_tilt_px_per_rad": cfg.k_tilt_px_per_rad,
            "tau_fsm_s": cfg.tau_fsm_s,
            "fsm_delay_s": cfg.fsm_delay_s,
            "k_plant_px_per_command": cfg.k_plant_px_per_command,
            "command_limit": cfg.command_limit,
            "control_rate_hz": cfg.control_rate_hz,
            "camera_rate_hz": cfg.camera_rate_hz,
            "duration_s": cfg.duration_s,
            "combining_tolerance_px": cfg.combining_tolerance_px,
            "seed": cfg.seed,
        },
    }


def _render(data: dict[str, Any]) -> str:
    """渲染 markdown 报告正文（不含 provenance 头）。"""
    p = data["params"]
    md: str = "## 物理假设与合束判据\n\n"
    md += (
        "- **湍流模型**：单薄屏 Kolmogorov/von Karman 相位屏（复用 "
        "`drivers/sim/beam_backend.py::turbulence_phase`，方形网格，numpy 分支无"
        "亚谐波补偿），中央圆盘最小二乘拟合取倾斜（tip/tilt）→ 焦面质心位移。"
        "标定常数 `k_tilt_px_per_rad = {}` px/rad（标定值，非解析推导）。\n"
        "- **湍流强度**：`cn2 = {}`（m^{{-2/3}}），等效外尺度 `l_max = {}` m、"
        "内尺度 `l_min = {}` m，传播距离 `{}` m；相位屏口径由 `n_grid = {}` 决定。"
        "湍流相位屏的统计口径以实测为准，不引用解析方差公式。\n"
        "- **时间相关性**：质心抖动为离散 OU（Ornstein-Uhlenbeck）过程，"
        "自相关时间 `turbulence_decorrelation_s = {}` s（真实大气去相关时间 "
        "~10–50 ms；本报告取较长值以保证默认控制率下可控）。稳态方差由相位屏"
        "瞬时倾斜决定，与 `τ_c` 无关；`α = dt/τ_c`，`α→1` 退化为白噪声。\n"
        "- **FSM 动力学**：一阶滞后（`tau_fsm_s = {}` s）+ 纯延迟"
        "（`fsm_delay_s = {}` s）+ 限幅（±{:.0f}）+ 0.05 量化，拟合 FOPDT。\n"
        "- **相机**：仿真高斯光斑（σ = {} px，峰值 {}），读出噪声 σ = {}，"
        "探测速率 {} Hz，控制速率 {} Hz，时长 {} s。\n"
        "- **合束判据**：稳态（最后 50% 时长）真值残差 RMS < "
        "`combining_tolerance_px = {}` px 记一次通过。\n"
    ).format(
        p["k_tilt_px_per_rad"], p["cn2"], p["l_max"], p["l_min"],
        p["propagation_distance"], p["n_grid"], p["turbulence_decorrelation_s"],
        p["tau_fsm_s"], p["fsm_delay_s"], p["command_limit"],
        p["spot_sigma_px"], p["peak_intensity"], p["noise_std"],
        p["camera_rate_hz"], p["control_rate_hz"], p["duration_s"],
        p["combining_tolerance_px"],
    )

    md += "\n## 开环基线（FSM=0）\n\n"
    md += (
        f"无控制时两路光斑的稳态真值残差 RMS = **{_fmt_signed(data['open_loop']['steady_rms'])} px**"
        f"（判据 {COMBINING_TOLERANCE_PX:g} px），通过 = {data['open_loop']['passes']}。\n\n"
    )

    md += "## 自动整定\n\n"
    md += (
        "开环阶跃（命令 +100，0.5 s 施加）→ FOPDT 拟合（带符号 `K`，符号约定与 "
        "`control.py` 的误差方向一致）→ ZN / Cohen-Coon / AMIGO 换算成增量式 "
        "`(P, I, D)`，各自闭环。\n\n"
    )
    md += "| 整定方法 | P | I | D | K | τ (s) | θ (s) | 稳态残差 (px) | 命令 RMS | 通过 |\n"
    md += "|----------|---|---|---|---|-------|-------|---------------|----------|------|\n"
    for r in data["tuning"]:
        md += (
            f"| {r['method']} | {_fmt_signed(r['p'])} | {_fmt_signed(r['i'])} | {_fmt_signed(r['d'])} "
            f"| {_fmt_signed(r['k'])} | {_fmt_signed(r['tau'])} | {_fmt_signed(r['theta'])} "
            f"| {_fmt_signed(r['steady_rms'])} | {_fmt_signed(r['command_rms'])} | {r['passes']} |\n"
        )
    md += "\n"

    md += "## 优化（网格 vs Nelder-Mead）\n\n"
    md += (
        "以 AMIGO 整定值为基点，目标函数 = 稳态真值残差 RMS + "
        "`lambda_cmd ×` 命令方差；网格搜索与 Nelder-Mead 各跑一遍。\n\n"
    )
    md += "| 优化方法 | P | I | D | 目标值 | 评估次数 | 优化耗时 (s) | 闭环稳态残差 (px) | 通过 |\n"
    md += "|----------|---|---|---|--------|----------|--------------|-------------------|------|\n"
    for r in data["optimization"].values():
        md += (
            f"| {r['name']} | {_fmt_signed(r['p'])} | {_fmt_signed(r['i'])} | {_fmt_signed(r['d'])} "
            f"| {_fmt_signed(r['objective'])} | {r['evals']} | {r['wall_s']:.4f} "
            f"| {_fmt_signed(r['steady_rms'])} | {r['passes']} |\n"
        )
    md += "\n"

    md += "## CCD × FSM 速率扫描\n\n"
    md += (
        f"用 AMIGO 整定出的 PID 扫描 CCD 探测速率 {SCAN_CAMERA_RATES} Hz × "
        f"FSM 控制速率 {SCAN_CONTROL_RATES} Hz；判据同上。\n\n"
    )
    md += "| CCD Hz | FSM Hz | 稳态残差 (px) | 命令 RMS | 通过 |\n"
    md += "|--------|--------|---------------|----------|------|\n"
    for r in data["rate_scan"]["pairs"]:
        md += (
            f"| {r['camera_hz']:g} | {r['control_hz']:g} "
            f"| {_fmt_signed(r['steady_rms'])} | {_fmt_signed(r['command_rms'])} "
            f"| {'✓' if r['passes'] else '✗'} |\n"
        )
    md += "\n"
    md += f"### 可接受最低 CCD 速率（收敛率 ≥ {ACCEPT_SETTLE_RATE:g}）\n\n"
    # 按控制速率聚合收敛率后给出最低可接受 CCD 速率。
    for ctrl in SCAN_CONTROL_RATES:
        passes = [
            row["passes"] for row in data["rate_scan"]["pairs"]
            if row["control_hz"] == ctrl
        ]
        rate = sum(passes) / len(passes) if passes else 0.0
        lowest = None
        for cam in SCAN_CAMERA_RATES:
            row = next(
                (r for r in data["rate_scan"]["pairs"]
                 if r["control_hz"] == ctrl and r["camera_hz"] == cam),
                None,
            )
            if row and row["passes"]:
                lowest = cam if lowest is None else min(lowest, cam)
        md += (
            f"- FSM {ctrl:g} Hz：组合收敛率 {rate:.2f}，"
            f"{'最低 CCD ' + f'{lowest:g} Hz' if lowest is not None else '扫描范围内无满足组合'}\n"
        )
    md += "\n"

    md += "## 算法速度与实时预算\n\n"
    speed = data["speed"]
    md += (
        "在仿真环境实测各算法路径耗时（中位数）。实时预算按控制率 / 探测率换算：\n\n"
        "- 每控制步预算 = `1 / control_rate_hz` s；每帧预算 = `1 / camera_rate_hz` s。\n"
        "- 耗时占对应预算比例 > `BUDGET_RATIO`（{}）视为**实时瓶颈**。\n\n"
    ).format(BUDGET_RATIO)

    md += "### 质心变体 × 后端（单帧，秒）\n\n"
    variants = list(next(iter(speed["centroid_variants"].values())).keys())
    backends = list(speed["centroid_variants"].keys())
    md += "| 后端 | " + " | ".join(variants) + " |\n"
    md += "|------|" + "|".join(["--------"] * len(variants)) + "|\n"
    for b in backends:
        row = speed["centroid_variants"][b]
        md += f"| {b} | " + " | ".join(f"{row[v]:.6f}" for v in variants) + " |\n"
    md += "\n"

    md += "### 整定公式与优化收敛（秒）\n\n"
    md += "| 项目 | 耗时 (s) | 评估次数 |\n"
    md += "|------|----------|----------|\n"
    for method, secs in speed["tuning_formulas"].items():
        md += f"| 整定 {method} | {secs:.6f} | — |\n"
    for name in ("grid", "nelder_mead"):
        opt = speed["optimization"][name]
        md += f"| 优化 {name} | {opt['wall_s']:.4f} | {opt['evals']} |\n"
    tr = speed["turbulence_render"]
    md += f"| 湍流相位屏 | {tr['turbulence_screen_s']:.6f} | — |\n"
    md += f"| 单帧渲染 | {tr['render_frame_s']:.6f} | — |\n"
    md += "\n"

    md += "### 实时预算判定\n\n"
    cam_hz = p["camera_rate_hz"]
    ctl_hz = p["control_rate_hz"]
    frame_budget = 1.0 / cam_hz
    step_budget = 1.0 / ctl_hz
    bottlenecks: list[str] = []
    md += (
        "在线控制回路只承担**每帧质心计算**与**每控制步 PID 增量**；"
        "整定、优化、相位屏生成为一次性离线计算，不占在线预算，单独列出仅作参考。\n\n"
    )
    md += "| 算法路径 | 类别 | 实测耗时 (s) | 周期预算 (s) | 占用比例 | 判定 |\n"
    md += "|----------|------|---------------|--------------|----------|------|\n"
    # 在线回路以 numpy 参考后端为准（cython/numba 为加速对照，一并列出）。
    full_backend = "numpy"
    full_t = speed["centroid_variants"][full_backend]["full"]
    ratio = full_t / frame_budget
    judge = "瓶颈" if ratio > BUDGET_RATIO else "达标"
    if ratio > BUDGET_RATIO:
        bottlenecks.append(f"质心 full（{ratio:.2f}×帧预算）")
    md += f"| 质心 full（numpy） | 在线·每帧 | {full_t:.6f} | {frame_budget:.4f} | {ratio:.2f} | {judge} |\n"
    for method, secs in speed["tuning_formulas"].items():
        ratio = secs / step_budget
        md += f"| 整定 {method} | 离线·一次性 | {secs:.6f} | {step_budget:.4f} | {ratio:.2f} | 离线参考 |\n"
    for name in ("grid", "nelder_mead"):
        w = speed["optimization"][name]["wall_s"]
        ratio = w / step_budget
        md += f"| 优化 {name} | 离线·一次性 | {w:.4f} | {step_budget:.4f} | {ratio:.2f} | 离线参考 |\n"
    screen = tr["turbulence_screen_s"]
    ratio = screen / step_budget
    md += f"| 湍流相位屏 | 离线·一次性 | {screen:.6f} | {step_budget:.4f} | {ratio:.2f} | 离线参考 |\n"
    # 单帧渲染也在在线帧预算内：实测单帧渲染耗时（相位屏冻结后逐帧渲染）。
    render_t = tr["render_frame_s"]
    ratio = render_t / frame_budget
    judge = "瓶颈" if ratio > BUDGET_RATIO else "达标"
    if ratio > BUDGET_RATIO:
        bottlenecks.append(f"单帧渲染（{ratio:.2f}×帧预算）")
    md += f"| 单帧渲染 | 在线·每帧 | {render_t:.6f} | {frame_budget:.4f} | {ratio:.2f} | {judge} |\n"
    md += "\n"
    md += (
        "**结论**："
        + ("在线回路存在实时瓶颈：" + "；".join(bottlenecks) + "。"
           if bottlenecks else "在线回路所测算法路径（质心、渲染）在默认速率下均满足实时预算。")
        + " 整定、优化与相位屏生成为一次性离线计算，其耗时不进入在线控制回路，"
        "表中比例仅作量级参考；在线回路只关心质心计算（每帧）与 PID 增量（每控制步）。\n\n"
    )

    md += "## 发现\n\n"
    md += (
        "- 闭环复用真实 `ControlWorker.process_sample`（增量式 PID）与 `SimFsm` 假体，"
        "未自造 PID / 对象模型；`SimFsm` 为一阶滞后 + 纯延迟近似，不代表真实快反动态。\n"
        "- FOPDT 符号约定：`control.py` 误差为输出−目标，与整定公式标准约定（目标−输出）"
        "相反，故阶跃响应记录 `−k_plant·actual`，使整定输出的 PID 符号能稳定 `control.py` 闭环。\n"
        "- 收敛率来自有限随机种子（湍流 / 噪声实现），仅为仿真统计，不作为实测判定。\n"
        "- 湍流相位屏为单薄屏、方形网格、numpy 分支无亚谐波补偿，实测倾斜方差低于解析 "
        "von Karman 方差；报告一律以实测 σ 为准。\n"
    )
    md += "\n## 可复现命令\n\n"
    md += (
        "```powershell\n"
        "$env:AO_SKIP_CUBLAS_PRELOAD='1'\n"
        "$env:DUAL_SPOT_FSM_LOG_LEVEL='INFO'\n"
        ".\\.venv\\Scripts\\python.exe scripts\\generate_dual_spot_fsm_beam_combining_report.py\n"
        "```\n"
    )
    return md


def _write_results(data: dict[str, Any]) -> Path:
    """写原始结果 JSON。"""
    out = ROOT / RESULTS_KEY
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return out


def main() -> int:
    """脚本入口。"""
    configure_logging()
    logger.info("生成 dual_spot_fsm 双光斑 FSM 合束离线报告")
    data = _run()
    results_path = _write_results(data)
    logger.info("原始结果写入 {}", results_path.relative_to(ROOT))

    md = _render(data)
    report_path = ROOT / REPORT_KEY
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # 写盘时盖 provenance 头：脚本会覆盖自己的报告，只留在磁盘上的头会被删除。
    from scripts._common.provenance import insert_header

    report_path.write_text(insert_header(md, REPORT_KEY), encoding="utf-8")
    logger.info("报告写入 {}", report_path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
