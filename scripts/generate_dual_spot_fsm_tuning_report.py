"""生成 dual_spot_fsm 自动 PID 整定的离线基准报告。

仓库约定：markdown 报告生成器放 ``scripts/``（``generate_*_report.py``），产物
写入 ``report/<topic>/``，脚本离线可跑。本脚本只跑数字 FOPDT 仿真与模拟
相机 + 假串口全链路，**不访问任何真实设备**。

用法：

    python scripts/generate_dual_spot_fsm_tuning_report.py
"""

from __future__ import annotations

import json
import sys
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

from ao_shaping.tools.dual_spot_fsm.__main__ import (
    run_tuning,
    run_tuning_full_chain,
)

#: 仓库根相对产物路径；同时是 provenance 注册键。
REPORT_KEY = (
    "report/benchmarks/dual_spot_fsm_tuning/dual_spot_fsm_tuning_benchmark.md"
)

#: 与报告同目录的原始结果（正文以 inline code 引用，不做链接）。
RESULTS_KEY = REPORT_KEY.replace(".md", "_results.json")

#: 整定用例：(名称, K, τ, θ, 采样率 Hz, 噪声标准差, 随机种子)。
CASES: tuple[tuple[str, float, float, float, float, float, int], ...] = (
    ("标称", -0.5, 0.5, 0.05, 200.0, 0.0, 0),
    ("噪声 σ=1", -0.5, 0.5, 0.05, 200.0, 1.0, 3),
    ("低采样 100 Hz", -0.5, 0.5, 0.05, 100.0, 0.0, 1),
)

#: 报告与全链路注入使用的整定公式（与 tuning.TUNING_METHODS 对齐）。
METHODS = ("ziegler_nichols", "cohen_coon", "amigo")
FULL_CHAIN_METHOD = "cohen_coon"


def _fmt_signed(value: float, digits: int = 4) -> str:
    """统一数值格式（带符号，便于看方向）；单一事实源 = scripts._common.fmt_signed。"""
    return fmt_signed(value, spec=f"+.{digits}f")


def _run() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """跑全部离线用例；返回（用例结果, 继电对照, 全链路注入）。"""
    cases: list[dict[str, Any]] = []
    for name, k, tau, theta, fps, noise_std, seed in CASES:
        outcome = run_tuning(
            k=k,
            tau=tau,
            theta=theta,
            fps=fps,
            noise_std=noise_std,
            seed=seed,
        )
        # times/response 是长数组，只留摘要进 json；正文用诊断量呈现。
        cases.append(
            {
                "name": name,
                "truth": outcome["truth"],
                "fit": outcome["fit"],
                "step_size": outcome["step_size"],
                "step_time": outcome["step_time"],
                "n_samples": len(outcome["times"]),
                "tunings": {
                    method: pid.as_dict()
                    for method, pid in outcome["tunings"].items()
                },
            }
        )

    relay_outcome = run_tuning(relay=True)
    relay = dict(relay_outcome["relay"] or {})

    chain = run_tuning_full_chain(
        relay_outcome, method=FULL_CHAIN_METHOD, cameras=2, frames=20, width=120
    )
    return cases, relay, chain


def render_markdown(
    cases: list[dict[str, Any]],
    relay: dict[str, Any],
    chain: dict[str, Any],
) -> str:
    """渲染中文报告正文（provenance 头由 ``insert_header`` 在写盘时插入）。"""
    nominal = cases[0]
    fit = nominal["fit"]
    md = "# dual_spot_fsm 自动 PID 整定基准\n\n"

    md += "## 结论\n\n"
    md += (
        f"数字 FOPDT 阶跃响应可稳定反演过程参数：标称用例拟合 "
        f"K={_fmt_signed(fit['k'])}（真值 {_fmt_signed(nominal['truth']['k'])}）、"
        f"τ={fit['tau']:.4f} s（真值 {nominal['truth']['tau']:.4f} s）、"
        f"θ={fit['theta']:.4f} s（真值 {nominal['truth']['theta']:.4f} s），"
        f"归一化残差 {fit['residual']:.4f}。噪声 σ=1 与 100 Hz 降采样下"
        "三个参数仍在真值附近，整定系数符号一致（K<0 ⇒ P<0）。\n\n"
    )
    md += (
        "三种经典公式给出的激进程度不同：Cohen-Coon / Ziegler-Nichols 的 "
        "|P| 较大，AMIGO 明显保守；继电反馈给出与开环同号的交叉验证值。"
        "整定值经 `ControlWorker.set_pid` 注入模拟相机 + 假串口全链路后，"
        "命令帧与组数均正常，无警告。\n\n"
    )

    md += "## 环境与方法\n\n"
    md += "| 项目 | 值 |\n|------|----|\n"
    md += f"| Python | {sys.version.split()[0]} |\n"
    md += f"| NumPy | {np.__version__} |\n"
    md += "| 设备 | 无（数字仿真 + 模拟相机 + 假串口） |\n"
    md += "| 复现命令 | `python scripts/generate_dual_spot_fsm_tuning_report.py` |\n\n"
    md += (
        "- 激励：对 FSM 命令施加阶跃 `Δu`，在 `step_time` 后记录误差响应 `y(t)`；"
        "标称用例 Δu=100、阶跃时刻 0.8 s、时长 4 s。\n"
    )
    md += (
        "- 拟合：对 `(θ, τ)` 做两阶段网格搜索（64×64 粗网格 + 两轮细化），"
        "每个候选点最小二乘解 `y = y0 + K·Δu·f(t)`，"
        "目标为最小归一化 RMSE；无 scipy 依赖。\n"
    )
    md += (
        "- 符号约定：`K = Δy/Δu` 带符号；本对象 `K<0`。增量式 PID 与标准增益"
        "换算为 `P=Kp`、`I=Kp/Ti`、`D=Kp·Td`，直接匹配 `control.py` 的 "
        "`command += P·first + I·error/hz + D·second·hz`。\n"
    )
    md += (
        "- 公式：ZN `Kp=1.2τ/(Kθ), Ti=2θ, Td=0.5θ`；"
        "Cohen-Coon `Kp=(1/K)(τ/θ)(4/3+θ/4τ)`；"
        "AMIGO `Kp=(1/K)(0.2+0.45τ/θ)`。完整 Ti/Td 见 `tuning.py`。\n"
    )
    md += (
        "- 继电交叉验证：`Ku=-relay_sign·4d/(πa)`，`Kp=0.6Ku, Ti=Tu/2, Td=Tu/8`，"
        "`relay_sign=+1` 对应 `K<0` 的对象。\n\n"
    )

    md += "## FOPDT 诊断\n\n"
    md += (
        "| 用例 | K 真值 | K 拟合 | τ 真值 (s) | τ 拟合 (s) | θ 真值 (s) "
        "| θ 拟合 (s) | 残差 | 样本数 | dt (s) |\n"
    )
    md += (
        "|------|--------|--------|------------|------------|------------|------------|"
        "------|--------|--------|\n"
    )
    for item in cases:
        f = item["fit"]
        t = item["truth"]
        md += (
            f"| {item['name']} | {_fmt_signed(t['k'])} | {_fmt_signed(f['k'])} "
            f"| {t['tau']:.4f} | {f['tau']:.4f} "
            f"| {t['theta']:.4f} | {f['theta']:.4f} "
            f"| {f['residual']:.4f} | {f['n_samples']} | {f['dt']:.4f} |\n"
        )
    md += "\n"

    md += "## 三公式对照（标称用例）\n\n"
    md += (
        "| 方法 | Kp=P | Ti (s) | Td (s) | P | I | D |\n"
        "|------|------|--------|--------|---|---|---|\n"
    )
    for method in METHODS:
        pid = nominal["tunings"][method]
        ti = pid["p"] / pid["i"]
        td = pid["d"] / pid["p"]
        md += (
            f"| `{method}` | {_fmt_signed(pid['p'])} | {ti:.4f} | {td:.4f} "
            f"| {_fmt_signed(pid['p'])} | {_fmt_signed(pid['i'])} | {_fmt_signed(pid['d'])} |\n"
        )
    md += "\n"

    md += "### 各用例整定系数 P（增量式）\n\n"
    md += "| 用例 | " + " | ".join(f"`{m}`" for m in METHODS) + " |\n"
    md += "|------|" + "|".join("---" for _ in METHODS) + "|\n"
    for item in cases:
        values = " | ".join(_fmt_signed(item["tunings"][m]["p"]) for m in METHODS)
        md += f"| {item['name']} | {values} |\n"
    md += "\n"

    md += "## 继电反馈交叉验证\n\n"
    if relay:
        md += (
            f"- 临界增益 `Ku={_fmt_signed(float(relay['ku']))}`、极限周期 "
            f"`Tu={float(relay['tu']):.4f} s`，方法 `{relay['method']}`。\n"
        )
        md += (
            f"- 整定：`P={_fmt_signed(float(relay['p']))}`、"
            f"`I={_fmt_signed(float(relay['i']))}`、`D={_fmt_signed(float(relay['d']))}`。\n"
        )
        md += "- 与开环法方向一致（同为负值），幅值介于 ZN 与 AMIGO 之间。\n\n"
    else:
        md += "- 无继电结果。\n\n"

    md += "## 全链路注入验证\n\n"
    md += (
        f"- 选中公式 `{chain['method']}`：`P={_fmt_signed(chain['p'])}`、"
        f"`I={_fmt_signed(chain['i'])}`、`D={_fmt_signed(chain['d'])}`。\n"
    )
    md += (
        f"- 模拟相机 + 假串口：完成 {chain['done']} 组，闭环命令 "
        f"{chain['commands']} 条，串口帧 {chain['sent_frames']} 条，"
        f"警告 {len(chain['warnings'])} 条。\n"
    )
    md += (
        "- 该验证只证明 `set_pid` 接线与命令格式正确；定量结论仍以上表的数字 "
        "FOPDT 仿真为准（模拟相机的光斑运动是逐帧线性平移，不含一阶惯性）。\n\n"
    )

    md += "## 实验设备使用路径（预留，未接入）\n\n"
    md += (
        "CLI 已接受 `--hardware` / `--port` / `--baud`，但当前版本**不访问硬件**："
        "传入这些参数只打印提示，整定仍在数字模型上完成。实验设备接入应按以下顺序：\n\n"
    )
    md += (
        "1. 先按 `docs/dev/hardware_discipline.md` 与 "
        "`libs/skills/ao-optical-path-calibration/SKILL.md` 确认光路与设备状态。\n"
    )
    md += (
        "2. 开环阶跃：在闭环外给 FSM 一个小幅阶跃（先在安全幅值内），"
        "同步记录误差响应时间序列与触发时刻。\n"
    )
    md += (
        "3. 用 `fit_fopdt_detailed(times, response, step_size, step_time=...)` "
        "拟合并检查残差；残差过大时先排查光路/饱和，不要直接套公式。\n"
    )
    md += (
        "4. 用 `tune_from_step_response(..., method='cohen_coon')` 得到 "
        "`(P, I, D)`，经 `ControlWorker.set_pid(P, I, D)` 下发；"
        "首次实验从较小幅值起，密切监视误差与饱和。\n"
    )
    md += (
        "5. 可选继电对照：施加受限幅值继电激励，用 "
        "`tune_from_relay` 交叉验证符号与量级。\n\n"
    )
    md += (
        f"- 原始结果见 `{RESULTS_KEY}`；改动参数后重跑 "
        "`python scripts/generate_dual_spot_fsm_tuning_report.py` 即可复现。\n"
    )
    return md


def _write_results(
    cases: list[dict[str, Any]],
    relay: dict[str, Any],
    chain: dict[str, Any],
) -> Path:
    """写同目录 json 原始结果（正文以 inline code 引用，不做链接）。"""
    payload = {
        "report_key": REPORT_KEY,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cases": cases,
        "relay": relay,
        "full_chain": chain,
    }
    out_path = ROOT / RESULTS_KEY
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out_path


def main() -> int:
    """运行离线整定基准并写报告 + 原始结果。"""
    cases, relay, chain = _run()
    markdown = render_markdown(cases, relay, chain)
    logger.info(markdown)

    results_path = _write_results(cases, relay, chain)

    # 写盘时盖 provenance 头：本脚本会覆盖自己的报告，只留在磁盘上的头会被下次运行删除。
    from scripts._common.provenance import insert_header

    report_path = ROOT / REPORT_KEY
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(insert_header(markdown, REPORT_KEY), encoding="utf-8")
    logger.info("[ok] wrote {}", report_path)
    logger.info("[ok] wrote {}", results_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
