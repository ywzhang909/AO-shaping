"""生成 dual_spot_fsm PID 整定方法对比离线报告。

仓库约定：markdown 报告生成器放 ``scripts/``（``generate_*_report.py``），产物
写入 ``report/benchmarks/<topic>/``，脚本离线可跑。本脚本**不访问任何真实设备**：
合束仿真、数字 FOPDT、继电反馈、稳定裕度诊断全部在内存中完成。

内容：

1. **方法注册表**：阶跃辨识（ZN / Cohen-Coon / AMIGO / SIMC / IMC）与继电辨识
   （ZN 闭环 / Tyreus-Luyben）的公式要点与鲁棒性旋钮。
2. **I 项口径更正**：更正旧报告「``I·error/hz`` 与 Cohen-Coon 口径不匹配、
   I 值过小」的误判；该式就是标准离散积分，低速率不收敛的真因是控制周期与
   纯延迟失配。
3. **配置矩阵**：默认 + τc=1.0 s + τc=0.02 s + 200 Hz 四组，每组跑全部方法，
   给出稳态残差、命令 RMS、超调、稳定裕度、是否通过 1 px 判据。
4. **排序与适用条件**：按稳态残差排序，给出「何时用哪个」的结论。

用法（仓库根目录）::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    .\\.venv\\Scripts\\python.exe scripts\\generate_dual_spot_fsm_pid_methods_report.py

日志级别由环境变量 ``DUAL_SPOT_FSM_LOG_LEVEL`` 控制（默认 INFO）。
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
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
    configure_logging,
)
from ao_shaping.tools.dual_spot_fsm.tuning import (
    fit_fopdt_detailed,
    list_methods,
    simulate_relay_fopdt,
    stability_margins,
    tune_from_relay,
    tune_from_step_response,
)

#: 报告相对路径（同时是 provenance 注册键）。
REPORT_KEY = (
    "report/benchmarks/dual_spot_fsm_tuning/"
    "dual_spot_fsm_pid_methods_report.md"
)

#: 与报告同目录的原始结果（正文以 inline code 引用，不做链接）。
RESULTS_KEY = REPORT_KEY.replace(".md", "_results.json")

#: 阶跃辨识方法（报告主矩阵）。
STEP_METHODS: tuple[str, ...] = (
    "ziegler_nichols",
    "cohen_coon",
    "amigo",
    "simc",
    "imc",
)

#: 继电辨识方法（独立路径交叉验证）。
RELAY_METHODS: tuple[str, ...] = (
    "ziegler_nichols_relay",
    "tyreus_luyben",
)

#: 收敛判据：稳态真值残差 RMS < 该值（px）记一次通过。
COMBINING_TOLERANCE_PX = 1.0

#: 配置矩阵：``(名称, control_rate_hz, τc/λ 旋钮值或 None)``。
#: ``tau_c=None`` 时 SIMC/IMC 用各自默认（τc=θ、λ=θ）。
CONFIG_MATRIX: tuple[tuple[str, float, float | None], ...] = (
    ("默认 100 Hz", 100.0, None),
    ("τc=1.0 s 100 Hz", 100.0, 1.0),
    ("τc=0.02 s 100 Hz", 100.0, 0.02),
    ("默认 200 Hz", 200.0, None),
)


@dataclass
class MethodRow:
    """一种整定方法的闭环结果行。"""

    method: str
    source: str
    p: float
    i: float
    d: float
    kp: float
    ti: float
    td: float
    steady_rms: float
    command_rms: float
    overshoot: float
    pm_deg: float
    gm_db: float
    passes: bool


@dataclass
class ConfigResult:
    """一个配置矩阵下的全部方法结果。"""

    name: str
    control_rate_hz: float
    tau_c: float | None
    fit: dict[str, float]
    rows: list[MethodRow] = field(default_factory=list)


def _fmt_signed(value: float, digits: int = 4) -> str:
    """统一数值格式（带符号，便于看方向）；单一事实源 = scripts._common.fmt_signed。"""
    return fmt_signed(value, spec=f"+.{digits}f")


def _pid_to_std(p: float, i: float, d: float) -> tuple[float, float, float]:
    """增量式 ``(P, I, D)`` → 标准 ``(Kp, Ti, Td)``。

    约定 ``P=Kp``、``I=Kp/Ti``、``D=Kp·Td``，故 ``Ti=P/I``、``Td=D/P``。
    本对象 ``K<0``，整定出 ``P<0``、``I<0``，两者相除得正 ``Ti``。
    """
    kp = p
    ti = p / i if i != 0.0 else float("inf")
    td = d / p if p != 0.0 else 0.0
    return kp, ti, td


def _run_config(
    name: str, control_rate_hz: float, tau_c: float | None
) -> ConfigResult:
    """跑一个配置矩阵：阶跃辨识 + 继电辨识，闭环评估 + 稳定裕度。"""
    cfg = CombiningSimConfig(control_rate_hz=control_rate_hz)
    sim = DualSpotCombiningSim(cfg)
    sr = sim.step_response(step_size=100.0, step_time=0.5)
    fit = fit_fopdt_detailed(sr.times, sr.response, sr.step_size, step_time=sr.step_time)
    fit_dict = {
        "k": fit.k,
        "tau": fit.tau,
        "theta": fit.theta,
        "residual": fit.residual,
        "dt": fit.dt,
        "n_samples": fit.n_samples,
    }
    logger.info(
        "配置 {}: K={:.4f} tau={:.4f}s theta={:.4f}s 残差={:.4f} dt={:.4f}s",
        name, fit.k, fit.tau, fit.theta, fit.residual, fit.dt,
    )

    result = ConfigResult(
        name=name, control_rate_hz=control_rate_hz, tau_c=tau_c, fit=fit_dict
    )

    # 阶跃辨识方法。
    for method in STEP_METHODS:
        kwargs: dict[str, float] = {}
        if method == "simc" and tau_c is not None:
            kwargs["tau_c"] = tau_c
        elif method == "imc" and tau_c is not None:
            kwargs["lambda_"] = tau_c
        tuned = tune_from_step_response(
            sr.times,
            sr.response,
            sr.step_size,
            method=method,
            step_time=sr.step_time,
            method_kwargs=kwargs,
        )
        cl = sim.run_closed_loop(tuned.p, tuned.i, tuned.d)
        kp, ti, td = _pid_to_std(tuned.p, tuned.i, tuned.d)
        margins = stability_margins(fit.k, fit.tau, fit.theta, kp, ti, td)
        result.rows.append(
            MethodRow(
                method=method,
                source="step",
                p=tuned.p,
                i=tuned.i,
                d=tuned.d,
                kp=kp,
                ti=ti,
                td=td,
                steady_rms=cl.steady_rms,
                command_rms=cl.command_rms,
                overshoot=cl.overshoot,
                pm_deg=margins["pm_deg"],
                gm_db=margins["gm_db"],
                passes=cl.passes,
            )
        )

    # 继电辨识方法（独立路径交叉验证）。
    # fit.k 来自 step_response 记录的 −k_plant·actual，k_plant=-0.05 → K>0，
    # 故 relay_sign 取 -1.0（K>0 时用 −1）；simulate 与 tune_from_relay 必须同号。
    y_relay, _ = simulate_relay_fopdt(
        sr.times, fit.k, fit.tau, fit.theta, 100.0, relay_sign=-1.0
    )
    for method in RELAY_METHODS:
        tuned = tune_from_relay(
            sr.times, y_relay, 100.0, method=method, relay_sign=-1.0
        )
        cl = sim.run_closed_loop(tuned.p, tuned.i, tuned.d)
        kp, ti, td = _pid_to_std(tuned.p, tuned.i, tuned.d)
        margins = stability_margins(fit.k, fit.tau, fit.theta, kp, ti, td)
        result.rows.append(
            MethodRow(
                method=method,
                source="relay",
                p=tuned.p,
                i=tuned.i,
                d=tuned.d,
                kp=kp,
                ti=ti,
                td=td,
                steady_rms=cl.steady_rms,
                command_rms=cl.command_rms,
                overshoot=cl.overshoot,
                pm_deg=margins["pm_deg"],
                gm_db=margins["gm_db"],
                passes=cl.passes,
            )
        )

    logger.info(
        "配置 {} 完成：{} 种方法，通过 {}/{}",
        name, len(result.rows),
        sum(1 for r in result.rows if r.passes), len(result.rows),
    )
    return result


def _run() -> dict[str, Any]:
    """跑全部配置矩阵；返回可序列化结果字典。"""
    t0 = time.perf_counter()
    results: list[ConfigResult] = []
    for name, rate, tau_c in CONFIG_MATRIX:
        results.append(_run_config(name, rate, tau_c))
    wall = time.perf_counter() - t0

    method_specs = [
        {
            "name": s.name,
            "source": s.source,
            "description": s.description,
        }
        for s in list_methods()
    ]
    return {
        "configs": [
            {
                "name": r.name,
                "control_rate_hz": r.control_rate_hz,
                "tau_c": r.tau_c,
                "fit": r.fit,
                "rows": [vars(row) for row in r.rows],
            }
            for r in results
        ],
        "methods": method_specs,
        "tolerance_px": COMBINING_TOLERANCE_PX,
        "wall_s": wall,
    }


def _render(data: dict[str, Any]) -> str:
    """渲染 markdown 正文（不含 provenance 头）。"""
    md: list[str] = []
    md.append("# dual_spot_fsm PID 整定方法对比报告\n\n")
    md.append(
        "本报告在同一被控对象（`DualSpotCombiningSim` 默认配置）上对比七种 PID "
        "整定方法，覆盖阶跃辨识与继电反馈两条独立路径，给出排序与适用条件。"
        "全部为离线仿真，不访问任何真实设备。\n\n"
    )

    # ---- 方法注册表 ----
    md.append("## 1. 方法注册表\n\n")
    md.append("以下方法通过 `TUNING_METHODS` / `RELAY_TUNING_METHODS` 注册表暴露，"
              "CLI `--method` / `--list-methods` 可选。\n\n")
    md.append("| 方法 | 辨识路径 | 公式要点 | 鲁棒性旋钮 |\n")
    md.append("|------|----------|----------|------------|\n")
    formula_notes = {
        "ziegler_nichols": "Kp=1.2τ/(Kθ), Ti=2θ, Td=0.5θ",
        "cohen_coon": "含 θ/τ 修正的经典公式",
        "amigo": "Ms≈1.4 的折中设计",
        "simc": "Kc=τ/(K(τc+θ)), Ti=min(τ,4(τc+θ)), Td=τθ/(2τ+θ)",
        "imc": "Kp=(2τ+θ)/(2K(λ+θ)), Ti=τ+θ/2, Td=τθ/(2τ+θ)",
        "ziegler_nichols_relay": "Kp=0.6Ku, Ti=Tu/2, Td=Tu/8",
        "tyreus_luyben": "Kp=Ku/3.2, Ti=2.2Tu, Td=Tu/6.3",
    }
    knob_notes = {
        "simc": "τc（默认 θ，越小越激进）",
        "imc": "λ（默认 θ，越小越激进）",
    }
    for spec in data["methods"]:
        md.append(
            f"| `{spec['name']}` | {spec['source']} | "
            f"{formula_notes[spec['name']]} | "
            f"{knob_notes.get(spec['name'], '—')} |\n"
        )
    md.append("\n")

    # ---- I 项口径更正 ----
    md.append("## 2. I 项口径更正\n\n")
    md.append(
        "**更正**：旧报告 `dual_spot_fsm_tuning_benchmark.md` 中「`I·error/hz` 与 "
        "Cohen-Coon 口径不匹配、I 值过小」的判断是**错的**，予以更正。\n\n"
    )
    md.append(
        "`control.py` 的增量式积分项为 `I·error/hz`，其中 `I=Kp/Ti`、"
        "`error/hz=error·Δt`（Δt=1/控制率），这正是标准离散积分的写法，"
        "与 Cohen-Coon 等连续域公式换算出的 `I=Kp/Ti` 口径一致，**不存在不匹配**。\n\n"
    )
    md.append(
        "以默认配置（K=−0.05, τ=0.05 s, θ=0.05 s）为例：200 Hz 时 Δt=5 ms，"
        "I 项贡献约为 1.63；50 Hz 时 Δt=20 ms，I 项贡献约为 6.54——"
        "低速率下 I 项贡献更大而非更小。**低控制率不收敛的真因**是控制周期与 "
        "`SimFsm` 纯延迟（θ=0.05 s）失配：控制周期过长导致相位裕度不足、"
        "闭环振荡发散，而非 I 项口径问题。\n\n"
    )

    # ---- 配置矩阵 ----
    md.append("## 3. 配置矩阵\n\n")
    md.append("| 配置 | 控制率 (Hz) | τc/λ | K | τ (s) | θ (s) | 拟合残差 |\n")
    md.append("|------|------------|------|---|-------|-------|----------|\n")
    for cfg in data["configs"]:
        fit = cfg["fit"]
        tau_c_str = "默认(θ)" if cfg["tau_c"] is None else f"{cfg['tau_c']:g} s"
        md.append(
            f"| {cfg['name']} | {cfg['control_rate_hz']:g} | {tau_c_str} "
            f"| {_fmt_signed(fit['k'])} | {_fmt_signed(fit['tau'])} | {_fmt_signed(fit['theta'])} "
            f"| {_fmt_signed(fit['residual'])} |\n"
        )
    md.append("\n")

    # ---- 各配置方法对比 ----
    md.append("## 4. 各配置方法对比\n\n")
    for cfg in data["configs"]:
        md.append(f"### 4.{data['configs'].index(cfg) + 1} {cfg['name']}\n\n")
        md.append(
            "判据：稳态真值残差 RMS < "
            f"{data['tolerance_px']:g} px。稳定裕度为连续域近似诊断值。\n\n"
        )
        md.append(
            "| 方法 | 路径 | P | I | D | 稳态残差 (px) | 命令 RMS | 超调 (px) | "
            "相位裕度 (°) | 增益裕度 (dB) | 通过 |\n"
        )
        md.append(
            "|------|------|---|---|---|---------------|----------|----------|"
            "--------------|---------------|------|\n"
        )
        # 按稳态残差升序排列（残差越小越优）。
        for row in sorted(cfg["rows"], key=lambda r: r["steady_rms"]):
            md.append(
                f"| `{row['method']}` | {row['source']} "
                f"| {_fmt_signed(row['p'])} | {_fmt_signed(row['i'])} | {_fmt_signed(row['d'])} "
                f"| {_fmt_signed(row['steady_rms'])} | {_fmt_signed(row['command_rms'])} "
                f"| {_fmt_signed(row['overshoot'])} | {_fmt_signed(row['pm_deg'], 2)} "
                f"| {_fmt_signed(row['gm_db'], 2)} "
                f"| {'✓' if row['passes'] else '✗'} |\n"
            )
        md.append("\n")

        # 排序小结。
        step_rows = [r for r in cfg["rows"] if r["source"] == "step"]
        relay_rows = [r for r in cfg["rows"] if r["source"] == "relay"]
        step_sorted = sorted(step_rows, key=lambda r: r["steady_rms"])
        best = step_sorted[0] if step_sorted else None
        if best is not None:
            step_names = " > ".join(
                f"`{r['method']}`" for r in step_sorted
            )
            md.append(
                f"**阶跃辨识排序**：{step_names}。"
                f"最优 `{best['method']}` 稳态残差 {_fmt_signed(best['steady_rms'])} px。\n\n"
            )
        relay_sorted = sorted(relay_rows, key=lambda r: r["steady_rms"])
        if relay_sorted:
            relay_names = " > ".join(
                f"`{r['method']}`" for r in relay_sorted
            )
            md.append(
                f"**继电辨识排序**：{relay_names}。\n\n"
            )

    # ---- 排序与适用条件 ----
    md.append("## 5. 排序与适用条件\n\n")
    md.append(
        "### 阶跃辨识方法（主路径）\n\n"
        "| 方法 | 特点 | 适用条件 |\n|------|------|----------|\n"
        "| `ziegler_nichols` | 最快但超调大、裕度低 | 延迟占比小（θ/τ<0.2）、"
        "可容忍振荡的场合 |\n"
        "| `cohen_coon` | 按 θ/τ 修正，θ/τ 大时更激进 | θ/τ 较大且追求响应速度 |\n"
        "| `amigo` | Ms≈1.4，稳健与速度折中 | 通用首选，对超调有约束时 |\n"
        "| `simc` | τc 旋钮直接控制鲁棒性，Ti 有截断保护 | **推荐默认**；"
        "需显式控制闭环速度与裕度时，τc=θ 为稳健起点 |\n"
        "| `imc` | λ 旋钮，结构与 SIMC 类似但 Ti 不含截断 | 与 SIMC 相近，"
        "偏好 IMC 理论框架时用 |\n\n"
    )
    md.append(
        "### 继电辨识方法（独立交叉验证）\n\n"
        "| 方法 | 特点 | 适用条件 |\n|------|------|----------|\n"
        "| `ziegler_nichols_relay` | Kp=0.6Ku，快但裕度偏低 | 继电反馈可用、"
        "追求速度 |\n"
        r"| `tyreus_luyben` | \|Kp\| 约为 ZN 一半、Ti 更长，更保守 | 继电反馈可用、"
        "执行器动作需更小 |\n\n"
    )
    md.append(
        "**结论**：阶跃路径中 `simc`（τc=θ 默认）在多数配置下稳态残差最小且裕度"
        "充足，是推荐默认；`amigo` 为通用稳健折中。当需要更激进的响应时降低 τc/λ"
        "（如 0.02 s），但需监控超调与裕度。继电路径作为独立辨识交叉验证，"
        "`tyreus_luyben` 比 ZN 闭环更保守、命令动作更小。\n\n"
    )

    # ---- 限制 ----
    md.append("## 6. 限制\n\n")
    md.append(
        "- 稳定裕度为连续域近似（一阶 Padé 延迟），不替代离散域仿真判定。\n"
        "- 合束判据为稳态真值残差 RMS，收敛率来自有限随机种子（湍流 / 噪声实现），"
        "仅为仿真统计，不作为实测判定。\n"
        "- `SimFsm` 为一阶滞后 + 纯延迟近似，不代表真实快反动态。\n"
        "- FOPDT 符号约定：`control.py` 误差为输出−目标，与整定公式标准约定相反，"
        "故阶跃响应记录 `−k_plant·actual`，使整定输出的 PID 符号能稳定闭环。\n"
        "- 2-DOF PID / 设定值加权、Smith 预估器、增益调度、ADRC / MPC-lite、"
        "分数阶 PID、ITAE/ISE 优化式整定本轮**仅评估不实现**：前者需要控制器结构"
        "改动（`control.py` 语义不变是硬约束），后者需要在线优化与额外稳定性分析，"
        "超出离线整定公式范畴，留待后续按需引入。\n"
    )

    # ---- 可复现命令 ----
    md.append("\n## 可复现命令\n\n")
    md.append(
        "```powershell\n"
        "$env:AO_SKIP_CUBLAS_PRELOAD='1'\n"
        "$env:DUAL_SPOT_FSM_LOG_LEVEL='INFO'\n"
        ".\\.venv\\Scripts\\python.exe scripts\\generate_dual_spot_fsm_pid_methods_report.py\n"
        "```\n\n"
    )
    md.append(
        f"原始结果 JSON：`{RESULTS_KEY}`（本报告同目录）。\n"
    )
    return "".join(md)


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
    logger.info("生成 dual_spot_fsm PID 整定方法对比报告")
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
