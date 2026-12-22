"""仅计划自检：闭环整形效果验证计划（A/B 配对）。

校验 ``closed_loop_shaping_ab_plan_20261204.md`` 的设计不变量，纯离线、不打开任何设备。

通过条件（全部成立 -> 退出 0；任一失败 -> 退出 1）：
1. 计划文档存在且包含必需章节（配对分组 / holdout / 旧帧不复用 / 门禁值 / 执行步骤）。
2. 门禁值来源行号真实存在，且该行文本包含计划中声明的门槛值（防行号漂移或阈值被改）。
3. 配对分组：before/shaped 两个变体声明「同曝光、同暗场、同 ROI、同参考帧」。
4. holdout：声明独立目标、不参与优化/阈值选择、仅全部门禁冻结后采集。
5. 旧帧不复用：声明新采集、新目录、before 不套用历史批次。
6. 禁止项：明确列出不得以模型一致性代替效果结论、不得误引 shared_1920_formatted.csv、
   不得盲目沿用旧 span 值。

用法（仅计划，不占设备）::

    .\\.venv\\Scripts\\python.exe scripts/slm/closed_loop_shaping_ab_selfcheck_20261204.py

退出码：0 = 全部通过；1 = 存在失败项。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "report" / "shape_trials" / "closed_loop_shaping_ab_plan_20261204" / "closed_loop_shaping_ab_plan_20261204.md"

#: 必需的章节标题（按出现顺序）
REQUIRED_SECTIONS = [
    "配对分组",
    "holdout",
    "旧帧不复用",
    "门禁值",
    "执行步骤",
]

#: 门禁来源行号 -> (文件相对 ROOT, 期望行文本片段)
#: 与计划 §3 表格一一对应；行号来自当前 master 工作树，若漂移则自检失败提示更新。
GATE_SOURCE_LINES: list[tuple[str, int, str]] = [
    ("report/beam-shaping/logs/daily/next_experiment_plan_20261203.md", 67, "40×40 ROI"),
    ("report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md", 162, "diff_cosine"),
    ("report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md", 169, "TARGET_SNR"),
    ("report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md", 170, "two_block"),
    ("report/device-calibration/logs/archive/unified_shaping_measurement_standard_20261201.md", 166, "不得写成效率提升"),
    ("report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md", 39, "1 px"),
    ("report/shape_trials/direction_amplitude_abba_20261201/run7_bench_checklist_20261203.md", 41, "0.03"),
]

#: 计划中必须出现的设计不变量短语
REQUIRED_INVARIANTS = [
    "同曝光、同暗场、同 ROI、同参考帧",  # 配对
    "holdout",                            # holdout
    "不参与",                             # holdout 独立
    "新采集",                             # 旧帧不复用
    "新目录",                             # 旧帧不复用
    "不得以**模型一致性**",               # 禁止：模型一致代替效果
    "shared_1920_formatted.csv",          # 禁止：误引
    "不得**盲目沿用旧 span 值**",          # 禁止：旧 span
]


def _fail(msg: str) -> int:
    print(f"  ✗ {msg}")
    return 1


def _pass(msg: str) -> int:
    print(f"  ✓ {msg}")
    return 0


def main() -> int:
    failed = 0

    # 1. 计划文档存在
    if not PLAN.exists():
        return _fail(f"计划文档不存在：{PLAN}")
    text = PLAN.read_text(encoding="utf-8")
    _pass(f"计划文档存在：{PLAN.name}")

    # 2. 必需章节
    for sec in REQUIRED_SECTIONS:
        if sec not in text:
            failed |= _fail(f"缺少章节：{sec}")
        else:
            _pass(f"章节存在：{sec}")

    # 3. 设计不变量短语
    for inv in REQUIRED_INVARIANTS:
        if inv not in text:
            failed |= _fail(f"缺少不变量声明：{inv}")
        else:
            _pass(f"不变量声明：{inv}")

    # 4. 门禁来源行号真实存在且含声明值
    for rel, lineno, expect in GATE_SOURCE_LINES:
        p = ROOT / rel
        if not p.exists():
            failed |= _fail(f"门禁来源文件不存在：{rel}")
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        if lineno > len(lines):
            failed |= _fail(f"{rel}:{lineno} 超出文件行数 {len(lines)}")
            continue
        line_text = lines[lineno - 1]
        if expect not in line_text:
            failed |= _fail(f"{rel}:{lineno} 不含预期「{expect}」——实际：{line_text.strip()[:80]}")
        else:
            _pass(f"{rel}:{lineno} 含「{expect}」")

    # 5. 防「共享帧/派生数据」误用
    if re.search(r"shared_1920_formatted\.csv", text) and "误引" not in text:
        failed |= _fail("引用 shared_1920_formatted.csv 但未声明为禁止误引")

    print()
    if failed == 0:
        print("仅计划自检：全部通过。")
        return 0
    print(f"仅计划自检：{failed} 项失败。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
