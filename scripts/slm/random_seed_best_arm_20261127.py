"""随机相位起点验证第二轮变体计划与**串行**执行器（2026-11-27，默认 dry-run）。

要回答什么
----------
上一轮（2026-11-27）已完成 8 个变体，随机相位起点（``--random-seed-rms``）配上
不同的学习率与相位 RMS 帽位，快慢差异明显。本脚本把「下一轮」收敛成两个待验证
变体，只跑 ``--mode model --shapes square``，其余实参与上一轮保持同源：

* ``r1_hist``：``--random-seed-rms 1.5 --lr 0.05 --phase-rms-cap 0.5``
  —— 大幅帽位 + 大学习率，检验「放开相位幅度上限」的历史最快路径是否可复现；
* ``r2_report``：``--random-seed-rms 1.5 --lr 0.01 --phase-rms-cap 0.06``
  —— 生产帽位 + 默认学习率，作为对照方与报告口径。

统一实参（不可比的两个坑，已在本脚本里钉死）
--------------------------------------------
* **目标尺寸**：``--side 61.032``（CCD 原生像元）；子脚本默认 400 px 与目标/历史
  ABBA 不可比；
* **曝光**：``--exposure-ms 0.08``（round1 实测非饱和区间 0.062-0.125 ms）；
  子脚本默认 0.5 ms 曾在已完成变体上造成约 1800 个 4095 饱和像元；
* **采集与预算**：``--frames 5 --settle-s 0.4 --check-every 10
  --updates-per-block 10 --max-blocks 30 --cv-threshold 0.10``；
* **不传 ``--window-half-span-px``**：保留子脚本默认 260，与已完成的 8 个变体同口径；
* **不传 ``--checkpoint``**：沿用子脚本默认（``model640`` 标定光路检查点），
  同样是为了与上一轮可比。

与既有脚本的关系
----------------
**闭环算法一律复用** ``scripts/slm/shape_transition_timing_20261106.py``：本脚本
不 import 它的内部函数、不重写任何优化器，只负责生成每条完整命令行，并在
``--execute`` 时**逐条串行**调用它。因此判据、热启动、同帧定心、相位→面板转换
口径完全一致，无需再做 parity 对比。

设备纪律（AGENTS.md）
---------------------
* **默认 dry-run**：不 import 任何 ``ao_shaping.drivers.*``、不 import torch 硬件
  分支、不 spawn 任何子进程，只打印每条完整命令、各自输出目录、设备占用与冷却
  提醒；``--write-plan`` 也只写一个 JSON 清单；
* 只有显式 ``--execute`` 才可能开设备，且**一次只跑一个变体**（单 ``Popen``，
  无并发、无线程池）；
* 两个变体之间打印 SLM 200 s 冷却提示（``--cooldown-s``，默认 200）并做设备释放
  检查（扫描残留的同类 python 进程）；任一变体非 0 退出默认立即停止
  （``--keep-going`` 才继续）；
* 本执行器不控制激光，只使用既有 SLM #1 + 大恒 CCD 通道。

退出码：0 = 正常；2 = 参数/变体选择不合法；3 = dry-run 违约（导入了驱动模块）；
4 = 至少一个变体失败；130 = 用户中断。

用法::

    python scripts/slm/random_seed_best_arm_20261127.py                  # 只打印计划
    python scripts/slm/random_seed_best_arm_20261127.py --write-plan \
        --out-root data/debug/time_to_target_20261127_originfix            # 另落清单 JSON
    python scripts/slm/random_seed_best_arm_20261127.py --arms r2        # 只看/只跑一个
    python scripts/slm/random_seed_best_arm_20261127.py --execute ...    # 串行实验（需授权）
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TARGET_SCRIPT = ROOT / "scripts" / "slm" / "shape_transition_timing_20261106.py"

#: 本轮只测单一形状、单一方向，保证两个变体只差随机起点/学习率/帽位。
SHAPES = "square"
MODE = "model"
#: 目标边长（CCD 原生像元）。子脚本默认 400 px 与目标/历史 ABBA 的 61.032 px 不可比。
DEFAULT_SIDE_PX = 61.032
#: 曝光默认：2026-11-27 round1 实测 0.062-0.125 ms 非饱和，取带宽内偏保守的 0.08 ms。
DEFAULT_EXPOSURE_MS = 0.08
#: 生产判据：实测 CCD 核心 CV。
DEFAULT_CV_THRESHOLD = 0.10
#: 采集与预算：与已完成的 8 个变体同口径。
DEFAULT_FRAMES = 5
DEFAULT_SETTLE_S = 0.4
DEFAULT_CHECK_EVERY = 10
DEFAULT_UPDATES_PER_BLOCK = 10
DEFAULT_MAX_BLOCKS = 30
#: 默认输出根；每个变体落在 <out-root>/<arm_id>/。
#: 2026-11-27 的旧数据目录已因 origin_xy 失配归档到 dump，重采必须落新目录，
#: 否则会与归档数据混淆（即使原路径已被清空）。
DEFAULT_OUT_ROOT = ROOT / "data/debug/time_to_target_20261127_originfix"
#: 每两个变体之间的 SLM 冷却秒数（液晶热稳定）。
DEFAULT_COOLDOWN_S = 200.0
#: 转发给子脚本的开设备前等待秒数（其它 python 进程退出）。
DEFAULT_WAIT_UNTIL_IDLE_S = 120.0
#: 墙钟粗估常数，只用于打印，可由 CLI 覆盖。
GRAB_OVERHEAD_S = 0.06
COMPUTE_PER_BLOCK_S = 0.35
STARTUP_OVERHEAD_S = 12.0
#: 驱动模块前缀：dry-run 收尾据此判定是否违约。
FORBIDDEN_MODULE_PREFIXES = ("ao_shaping.drivers",)


@dataclass(frozen=True)
class SeedVariant:
    """一个待验证变体：只描述「随机起点 / 学习率 / 相位帽位」这三项差异。"""

    key: str
    label: str
    random_seed_rms: float
    lr: float
    phase_rms_cap: float
    rationale: str


VARIANTS: tuple[SeedVariant, ...] = (
    SeedVariant(
        key="r1_hist",
        label="r1_hist: seed 1.5 / lr 0.05 / cap 0.5",
        random_seed_rms=1.5,
        lr=0.05,
        phase_rms_cap=0.5,
        rationale="大幅相位帽位 + 大学习率：复核历史最快路径是否可复现。",
    ),
    SeedVariant(
        key="r2_report",
        label="r2_report: seed 1.5 / lr 0.01 / cap 0.06",
        random_seed_rms=1.5,
        lr=0.01,
        phase_rms_cap=0.06,
        rationale="生产帽位 + 默认学习率：报告口径的对照变体。",
    ),
)


@dataclass(frozen=True)
class Arm:
    """本脚本中的一个变体：一条完整子脚本命令 + 独立输出目录。"""

    arm_id: str
    label: str
    random_seed_rms: float
    lr: float
    phase_rms_cap: float
    rationale: str
    out_dir: Path
    estimate_s: float

    def describe(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "label": self.label,
            "random_seed_rms": self.random_seed_rms,
            "lr": self.lr,
            "phase_rms_cap": self.phase_rms_cap,
            "rationale": self.rationale,
            "out_dir": rel_to_root(self.out_dir),
            "estimate_s": round(self.estimate_s, 1),
        }


def rel_to_root(path: Path) -> str:
    """仓库内路径给相对形式（命令可复现），仓库外退回绝对路径。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def default_python() -> str:
    """优先仓库 venv（环境里 numpy/torch 齐备）；没有则用当前解释器。

    实测：本机 PATH 上的 ``python``（scoop）numpy 安装不全，直接跑子脚本会在
    ``import numpy`` 处炸 ``No module named 'numpy._core._multiarray_umath'``，
    所以默认取 ``.venv``，并把实际解释器打印出来。
    """
    for candidate in (ROOT / ".venv/Scripts/python.exe", ROOT / ".venv/bin/python"):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="变体根目录；每个变体落在 <out-root>/<arm_id>/（默认 data/debug/time_to_target_20261127_originfix）",
    )
    parser.add_argument(
        "--execute", action="store_true",
        help="真正开设备串行执行；缺省只打印计划（本脚本作者不代传此参数）",
    )
    parser.add_argument(
        "--write-plan", action="store_true",
        help="把 <out-root>/seed_best_arm_plan.json 清单落盘（默认不写任何文件）",
    )
    parser.add_argument(
        "--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S,
        help="每两个变体之间的 SLM 冷却秒数（0 = 只打印提示不等待）",
    )
    parser.add_argument(
        "--wait-until-idle", type=float, default=DEFAULT_WAIT_UNTIL_IDLE_S,
        help="转发给子脚本：开设备前轮询等待其它 python 进程退出的秒数",
    )
    parser.add_argument(
        "--arms", default=None,
        help="只跑/只打印匹配的变体（逗号分隔，按 arm_id 子串匹配，如 r1,r2）",
    )
    parser.add_argument(
        "--keep-going", action="store_true",
        help="某变体失败后仍继续后续变体（默认立即停止，避免带病占设备）",
    )
    parser.add_argument("--python", default=default_python(),
                        help="跑子脚本的解释器（默认仓库 .venv，其次当前解释器）")
    # 以下为诊断用覆盖项：改动它们会破坏与上一轮 8 个变体的可比性，默认即钉死值。
    parser.add_argument("--side", type=float, default=DEFAULT_SIDE_PX,
                        help="目标边长（CCD 原生像元）；默认 61.032（子脚本默认 400 不可比）")
    parser.add_argument("--exposure-ms", type=float, default=DEFAULT_EXPOSURE_MS,
                        help="曝光；默认 0.08 ms（round1 非饱和区间 0.062-0.125 ms）")
    parser.add_argument("--cv-threshold", type=float, default=DEFAULT_CV_THRESHOLD,
                        help="实测核心 CV 接收判据（本统一 0.10）")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
    parser.add_argument("--check-every", type=int, default=DEFAULT_CHECK_EVERY,
                        help="每几次 optimizer.update 检查一次 CCD（须等于 --updates-per-block）")
    parser.add_argument("--updates-per-block", type=int, default=DEFAULT_UPDATES_PER_BLOCK)
    parser.add_argument("--max-blocks", type=int, default=DEFAULT_MAX_BLOCKS)
    parser.add_argument("--grab-overhead-s", type=float, default=GRAB_OVERHEAD_S)
    parser.add_argument("--compute-per-block-s", type=float, default=COMPUTE_PER_BLOCK_S)
    parser.add_argument("--startup-overhead-s", type=float, default=STARTUP_OVERHEAD_S)
    return parser.parse_args(argv)


def estimate_seconds(args: argparse.Namespace) -> float:
    """单个变体墙钟粗估（±40%）：启动 + 块数 x（沉降 + 抓帧 + 每块计算）。"""
    per_frame = args.exposure_ms / 1000.0 + args.grab_overhead_s
    per_block = args.settle_s + args.frames * per_frame + args.compute_per_block_s
    return args.startup_overhead_s + args.max_blocks * per_block


def build_arms(args: argparse.Namespace) -> list[Arm]:
    """按固定顺序（r1_hist → r2_report）生成两个变体，输出目录各自独立。"""
    estimate = estimate_seconds(args)
    return [
        Arm(
            arm_id=variant.key,
            label=variant.label,
            random_seed_rms=variant.random_seed_rms,
            lr=variant.lr,
            phase_rms_cap=variant.phase_rms_cap,
            rationale=variant.rationale,
            out_dir=Path(args.out_root) / variant.key,
            estimate_s=estimate,
        )
        for variant in VARIANTS
    ]


def select_arms(arms: list[Arm], selector: str | None) -> list[Arm]:
    """按 arm_id 子串过滤；不匹配任何变体则抛 ValueError（CLI 层报错）。"""
    if not selector:
        return arms
    tokens = [token.strip().lower() for token in selector.split(",") if token.strip()]
    if not tokens:
        return arms
    chosen: list[Arm] = []
    for token in tokens:
        matched = [arm for arm in arms if token in arm.arm_id.lower()]
        if not matched:
            raise ValueError(f"--arms 片段 '{token}' 未匹配任何变体")
        chosen.extend(arm for arm in matched if arm not in chosen)
    return chosen


def arm_command(arm: Arm, args: argparse.Namespace, *, execute: bool) -> list[str]:
    """生成一条完整子脚本命令行（唯一入口，dry-run 与真跑同源）。

    ``--window-half-span-px`` 与 ``--checkpoint`` 一律不传：前者保留子脚本默认
    260，后者用默认 ``model640`` 检查点，二者都与已完成的 8 个变体同口径。
    """
    command = [
        str(args.python),
        rel_to_root(TARGET_SCRIPT),
        "--out", rel_to_root(arm.out_dir),
        "--shapes", SHAPES,
        "--mode", MODE,
        "--side", f"{args.side:g}",
        "--exposure-ms", f"{args.exposure_ms:g}",
        "--cv-threshold", f"{args.cv_threshold:g}",
        "--frames", str(args.frames),
        "--settle-s", f"{args.settle_s:g}",
        "--check-every", str(args.check_every),
        "--updates-per-block", str(args.updates_per_block),
        "--max-blocks", str(args.max_blocks),
        "--max-iterations", str(args.max_blocks * args.check_every),
        "--random-seed-rms", f"{arm.random_seed_rms:g}",
        "--lr", f"{arm.lr:g}",
        "--phase-rms-cap", f"{arm.phase_rms_cap:g}",
    ]
    if execute:
        command.extend(["--wait-until-idle", f"{args.wait_until_idle:g}", "--execute"])
    return command


def plan_payload(arms: list[Arm], args: argparse.Namespace) -> dict[str, Any]:
    """清单内容：变体定义 + 两种命令行 + 统一实参与可比性说明。"""
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": rel_to_root(Path(__file__)),
        "target_script": rel_to_root(TARGET_SCRIPT),
        "out_root": rel_to_root(Path(args.out_root)),
        "variant_count": len(arms),
        "cooldown_s": args.cooldown_s,
        "common_args": {
            "shapes": SHAPES,
            "mode": MODE,
            "side": args.side,
            "exposure_ms": args.exposure_ms,
            "frames": args.frames,
            "settle_s": args.settle_s,
            "check_every": args.check_every,
            "updates_per_block": args.updates_per_block,
            "max_blocks": args.max_blocks,
            "max_iterations": args.max_blocks * args.check_every,
            "cv_threshold": args.cv_threshold,
        },
        "comparability_notes": {
            "window_half_span_px": "未传入，沿用子脚本默认 260（与 2026-11-27 的 8 个变体同口径）",
            "checkpoint": "未传入，沿用子脚本默认 model640（与上一轮同口径）",
            "exposure_ms": "0.08 = round1 实测非饱和区间 0.062-0.125 ms；0.5 ms 曾造成 ~1800 饱和像元",
        },
        "device": {
            "slm": "Santec SLM #1（USB 独占句柄）",
            "ccd": "大恒 MER2-507（cam-id=0，grab 独占）",
            "laser": "本执行器不控制激光",
            "concurrency": "严格串行：单 Popen，无并行、无线程池",
        },
        "arms": [
            {
                **arm.describe(),
                "command_offline": subprocess.list2cmdline(
                    arm_command(arm, args, execute=False)
                ),
                "command_execute": subprocess.list2cmdline(
                    arm_command(arm, args, execute=True)
                ),
            }
            for arm in arms
        ],
    }


def print_plan(arms: list[Arm], args: argparse.Namespace) -> None:
    estimate_total = sum(arm.estimate_s for arm in arms)
    cooldown_total = max(0, len(arms) - 1) * float(args.cooldown_s)
    print("=" * 78)
    print("随机相位起点验证第二轮（2026-11-27）—— 默认 dry-run，不开设备")
    print("=" * 78)
    print(f"变体数: {len(arms)}    out-root: {rel_to_root(Path(args.out_root))}")
    print(f"子进程解释器: {args.python}")
    print(f"子脚本: {rel_to_root(TARGET_SCRIPT)}")
    print(
        f"统一参数: shapes={SHAPES} mode={MODE} side={args.side:g} px  "
        f"exposure-ms={args.exposure_ms:g}  cv-threshold={args.cv_threshold:g}"
    )
    print(
        f"采集/预算: frames={args.frames} settle-s={args.settle_s:g} "
        f"check-every={args.check_every} updates-per-block={args.updates_per_block} "
        f"max-blocks={args.max_blocks}（max-iterations={args.max_blocks * args.check_every}）"
    )
    print("可比性: 不传 --window-half-span-px（默认 260）、不传 --checkpoint（默认 model640），"
          "与上一轮 8 个已完成变体同口径")
    print("      实验前建议跑 scripts/slm/probe_optical_path_validity.py 复核窗口与饱和")
    print(
        f"预计墙钟: 采集 ~{estimate_total / 60.0:.1f} min + 冷却 "
        f"{cooldown_total / 60.0:.1f} min ≈ {(estimate_total + cooldown_total) / 60.0:.1f} min"
        "（粗估 ±40%）"
    )
    print("-" * 78)
    print(
        f"{'arm':<10}{'seed rms':>9}{'lr':>7}{'cap':>7}{'块':>4}{'粗估s':>7}  out"
    )
    for arm in arms:
        print(
            f"{arm.arm_id:<10}{arm.random_seed_rms:>9.2f}{arm.lr:>7.3f}"
            f"{arm.phase_rms_cap:>7.3f}{args.max_blocks:>4}{arm.estimate_s:>7.0f}  "
            f"{rel_to_root(arm.out_dir)}"
        )
    print("-" * 78)
    print("变体意图:")
    for arm in arms:
        print(f"  {arm.arm_id}: {arm.rationale}")
    print("-" * 78)
    print("逐变体完整命令（cwd = 仓库根；末尾 --execute 只在真跑时出现）:")
    for index, arm in enumerate(arms, start=1):
        print(f"\n[{index}/{len(arms)}] {arm.arm_id}")
        print("  out: " + rel_to_root(arm.out_dir))
        print("  cmd: " + subprocess.list2cmdline(arm_command(arm, args, execute=True)))
        print("  离线自检: 同上，去掉末尾 --execute（只写 plan.json 并 skip）")
    print("\n" + "-" * 78)
    print("设备占用与纪律")
    print("-" * 78)
    print("  每个变体占用: Santec SLM #1（USB 独占句柄，display_data 全程持有）")
    print("           + 大恒 MER2-507 CCD（cam-id=0，grab 独占）；不控制激光。")
    print("  串行: 本执行器一次只 spawn 一个子进程（无并行、无线程池）；SLM 句柄独占，禁止并行。")
    print(f"  冷却: 每两个变体之间 {args.cooldown_s:g} s（SLM 液晶热稳定），冷却期间只提示、不动设备。")
    print("  释放检查: 冷却后扫描残留的同类 python 进程（shape_transition_timing / 本脚本），")
    print("           有任何残留先等它退出（或由子脚本的 --wait-until-idle 再等一次）。")
    print("  失败策略: 任一变体非 0 退出默认立即停止（--keep-going 才继续）。")
    print(f"  清单: {'--write-plan 已给出，落 <out-root>/seed_best_arm_plan.json' if args.write_plan else '未请求（--write-plan 可落盘）'}")
    print("=" * 78)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单已写入: {rel_to_root(path)}")


def verify_no_driver_imports() -> int:
    """dry-run 收尾断言：任何驱动模块被 import 都算违约。"""
    leaked = sorted(m for m in sys.modules if m.startswith(FORBIDDEN_MODULE_PREFIXES))
    if leaked:
        print("✗ dry-run 违约：导入了驱动模块 -> " + ", ".join(leaked), file=sys.stderr)
        return 3
    print("dry-run 违约检查: 未导入 ao_shaping.drivers.* -> ok")
    return 0


def other_running_python() -> list[str]:
    """列出仍在跑的同类 python 进程（只看命令行，不碰设备）。仅 execute 时调用。"""
    query = (
        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
        "Where-Object { $_.CommandLine -match 'shape_transition_timing|"
        "random_seed_best_arm' -and $_.ProcessId -ne $PID } | "
        "ForEach-Object { $_.ProcessId.ToString() + ' ' + $_.CommandLine }"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", query],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def cooldown_banner(index: int, total: int, seconds: float) -> None:
    print("-" * 78)
    print(f"SLM 冷却 {seconds:g} s（第 {index - 1}/{total} 变体已结束，下一个变体 {index}/{total}）")
    print("  冷却期间禁止打开设备；检查项：上一个变体进程已退出 / SLM USB 句柄已释放 /")
    print("  CCD 流已关闭 / 无残留 python 进程。")
    print("-" * 78)
    if seconds <= 0:
        return
    remaining = float(seconds)
    tick = 20.0
    while remaining > 0:
        step = min(tick, remaining)
        time.sleep(step)
        remaining -= step
        if remaining > 0:
            print(f"  冷却剩余 {remaining:.0f} s ...", flush=True)


def release_check() -> None:
    """设备释放检查：打印提醒 + 列出残留进程（只读，不打开设备）。"""
    leftovers = other_running_python()
    if not leftovers:
        print("设备释放检查: 未发现残留的同类 python 进程 -> 可进入下一个变体")
        return
    print("⚠ 设备释放检查: 检测到同类 python 进程仍在运行，SLM/CCD 句柄可能未释放：")
    for line in leftovers:
        print("  - " + line)
    print("  子脚本的 --wait-until-idle 会再等一次；若持续存在请人工确认后重跑。")


def run_arm(arm: Arm, command: list[str], console_log: Path) -> dict[str, Any]:
    """串行跑一个变体：子进程输出同时落 console.log 与终端。返回该变体记录。"""
    console_log.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    began = time.monotonic()
    print(f"\n[run] {arm.arm_id}  {subprocess.list2cmdline(command)}", flush=True)
    exit_code = -1
    try:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        with console_log.open("w", encoding="utf-8") as handle:
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
        exit_code = process.wait()
    except OSError as exc:
        print(f"✗ {arm.arm_id} 启动失败: {exc}", file=sys.stderr)
    duration_s = time.monotonic() - began
    print(f"[done] {arm.arm_id}  exit={exit_code}  {duration_s:.1f} s", flush=True)
    return {
        "arm_id": arm.arm_id,
        "command": subprocess.list2cmdline(command),
        "started_utc": started,
        "duration_s": round(duration_s, 1),
        "exit_code": exit_code,
        "console_log": rel_to_root(console_log),
    }


def validate_args(args: argparse.Namespace) -> str | None:
    """参数自检：返回错误文案（None = 通过）。"""
    if not TARGET_SCRIPT.is_file():
        return f"子脚本不存在: {rel_to_root(TARGET_SCRIPT)}"
    if args.check_every != args.updates_per_block:
        return (f"--check-every({args.check_every}) 须等于 "
                f"--updates-per-block({args.updates_per_block})")
    for name in ("frames", "check_every", "updates_per_block", "max_blocks"):
        if getattr(args, name) <= 0:
            return f"--{name} 须为正整数（当前 {getattr(args, name)}）"
    for name in ("side", "exposure_ms", "cv_threshold", "settle_s"):
        if getattr(args, name) <= 0:
            return f"--{name} 须为正数（当前 {getattr(args, name)}）"
    if args.cooldown_s < 0:
        return f"--cooldown-s 不能为负（当前 {args.cooldown_s:g}）"
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    problem = validate_args(args)
    if problem:
        print(f"✗ 参数不合法: {problem}", file=sys.stderr)
        return 2
    try:
        arms = select_arms(build_arms(args), args.arms)
    except ValueError as exc:
        print(f"✗ 参数不合法: {exc}", file=sys.stderr)
        return 2

    print_plan(arms, args)
    plan_path = Path(args.out_root) / "seed_best_arm_plan.json"
    if args.write_plan:
        write_json(plan_payload(arms, args), plan_path)

    if not args.execute:
        return verify_no_driver_imports()

    failures: list[str] = []
    records: list[dict[str, Any]] = []
    try:
        for index, arm in enumerate(arms):
            if index > 0:
                cooldown_banner(index + 1, len(arms), args.cooldown_s)
                release_check()
            record = run_arm(
                arm,
                arm_command(arm, args, execute=True),
                arm.out_dir / "console.log",
            )
            records.append(record)
            if record["exit_code"] != 0:
                failures.append(arm.arm_id)
                if not args.keep_going:
                    print(f"✗ {arm.arm_id} 失败，停止（--keep-going 才继续）", file=sys.stderr)
                    break
    except KeyboardInterrupt:
        print("\n✗ 用户中断（Ctrl-C）；已跑完的变体记录保留在各自 --out 目录", file=sys.stderr)
        return 130

    if args.write_plan:
        write_json(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "out_root": rel_to_root(Path(args.out_root)),
                "failures": failures,
                "runs": records,
            },
            Path(args.out_root) / "seed_best_arm_run.json",
        )

    if failures:
        print(f"✗ {len(failures)} 个变体失败: " + ", ".join(failures), file=sys.stderr)
        return 4
    print(f"✓ 全部 {len(arms)} 个变体完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
