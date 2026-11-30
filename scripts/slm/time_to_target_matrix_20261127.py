"""下一轮「到目标时间」实验矩阵与**串行**执行器（2026-11-27，默认 dry-run）。

要回答什么
----------
单形状 ``square``（``--shapes square``）、同尺寸、同 CV 判据下，**从零相位到实测核心
CV ≤ 0.10 需要多久**，以及这个时间对三件事的敏感度：

1. **方向**：``model``（纯模型损失的正向优化）vs ``anchored``（每块用实测 CCD 强度
   锚定、再回到模型里算一步的逆向锚定闭环）；
2. **采集方式**：``--frames`` / ``--settle-s`` / ``--check-every``（= ``--updates-per-block``）
   三档；档位越低越快，但单帧噪声与相位滞后风险越高；
3. **冻结策略**：checkpoint 与其配套的 ``--phase-rms-cap`` 两档（生产 ``model640`` +
   0.06 rad；宽标定 ``model_wide640`` + 0.03 rad 的收紧步长帽）。

全因子 2 x 3 x 2 = 12 个变体，每个变体一个独立 ``--out`` 目录。

统一实参（不可比的两个坑，已在本脚本里钉死）
--------------------------------------------
* **目标尺寸**：子脚本 ``--side`` 默认 400 px，与目标/历史 ABBA 的 61.032 px 不可比，
  所以本脚本显式传 ``--side``（默认 61.032，``--side`` 可覆盖）；
* **曝光**：子脚本默认 0.5 ms 在已完成的 2026-11-27 基准变体上产生约 1800 个 4095 饱和
  像元，因此默认改为 **0.08 ms**（round1 实测 0.062-0.125 ms 为非饱和区间），
  ``--exposure-ms`` 仍可显式覆盖；实验前建议再用光路探针复核窗口。

与既有脚本的关系
----------------
**闭环算法一律复用** ``scripts/slm/shape_transition_timing_20261106.py``：本脚本不 import
它的内部函数、不重写优化器，只负责生成每条完整命令行，并在 ``--execute`` 时**逐条串行**
调用它。因此两边的判据、热启动、同帧定心、相位→面板转换口径完全一致，无需再做 parity。

设备纪律（AGENTS.md）
----------------------
* **默认 dry-run**：不 import 任何 ``ao_shaping.drivers.*``、不 import torch 硬件分支、
  不 spawn 任何子进程，只打印 12 条完整命令、各自输出目录、设备占用与冷却提醒；
* 只有显式 ``--execute`` 才可能开设备，且**一次只跑一个变体**（单 ``Popen``，无并发、无线程池）；
* 每两个变体之间打印 SLM 200 s 冷却提示（``--cooldown-s``，默认 200）并做设备释放检查
  （扫描残留的同类 python 进程）；任一个变体非 0 退出默认立即停止（``--keep-going`` 才继续）；
* 本执行器不控制激光，只使用既有 SLM #1 + 大恒 CCD 通道。

退出码：0 = 正常；2 = 参数/矩阵不合法；3 = dry-run 违约（导入了驱动模块）；
4 = 至少一个变体失败；130 = 用户中断。

用法::

    python scripts/slm/time_to_target_matrix_20261127.py                  # 只打印计划
    python scripts/slm/time_to_target_matrix_20261127.py --write-plan \
        --out-root data/debug/slm_transfer/time_to_target_matrix_20261127  # 另落 matrix_plan.json
    python scripts/slm/time_to_target_matrix_20261127.py --execute ...     # 串行实验（需授权）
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

#: 矩阵统一的单形状（本执行的「到目标时间」只测 square）。
SHAPES = "square"
#: 目标边长（CCD 原生像元）。子脚本默认 400 px 与目标/历史 ABBA 的 61.032 px 不可比，
#: 所以矩阵显式传这个值（``--side`` 可覆盖）。
DEFAULT_SIDE_PX = 61.032
#: 曝光默认：2026-11-27 round1 实测 0.062-0.125 ms 非饱和，取带宽内偏保守的 0.08 ms。
#: 子脚本默认 0.5 ms 在已完成的基准变体上造成约 1800 个 4095 饱和像元。
DEFAULT_EXPOSURE_MS = 0.08
#: 生产判据：实测 CCD 核心 CV。
DEFAULT_CV_THRESHOLD = 0.10
#: 每个变体每块开销的粗估常数，仅用于打印预计墙钟（可由 CLI 覆盖）。
GRAB_OVERHEAD_S = 0.06
COMPUTE_PER_BLOCK_S = 0.35
STARTUP_OVERHEAD_S = 12.0
#: 驱动模块前缀：dry-run 收尾据此判定是否违约。
FORBIDDEN_MODULE_PREFIXES = ("ao_shaping.drivers",)

_MODEL640 = (
    ROOT
    / "data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model640"
    / "frozen_parameters.json"
)
_WIDE640 = (
    ROOT
    / "data/debug/slm_transfer/multishape_nogs_20261104/p20261104/model_wide640"
    / "frozen_parameters.json"
)


@dataclass(frozen=True)
class Acquisition:
    """一档采集方式；“check_every” 恒与 “updates_per_block” 同步。"""

    key: str
    label: str
    frames: int
    settle_s: float
    check_every: int


@dataclass(frozen=True)
class Freeze:
    """一档冻结策略：checkpoint + 与之配套的每步相位 RMS 帽。"""

    key: str
    label: str
    checkpoint: Path
    phase_rms_cap: float


@dataclass(frozen=True)
class Direction:
    """优化方向：正向纯模型 / 逆向实测锚定。"""

    key: str
    label: str
    mode: str


ACQUISITIONS: tuple[Acquisition, ...] = (
    Acquisition("A1", "快: 3 帧 / 0.20 s / 每 5 更新", 3, 0.20, 5),
    Acquisition("A2", "中: 5 帧 / 0.40 s / 每 10 更新", 5, 0.40, 10),
    Acquisition("A3", "密: 9 帧 / 0.60 s / 每 20 更新", 9, 0.60, 20),
)
FREEZES: tuple[Freeze, ...] = (
    Freeze("Z1", "model640 + cap 0.06", _MODEL640, 0.06),
    Freeze("Z2", "model_wide640 + cap 0.03", _WIDE640, 0.03),
)
DIRECTIONS: tuple[Direction, ...] = (
    Direction("fwd", "正向 model 损失", "model"),
    Direction("inv", "逆向 anchored 实测锚定", "anchored"),
)


@dataclass(frozen=True)
class Arm:
    """矩阵中的一个变体：一条完整子脚本命令 + 独立输出目录。"""

    arm_id: str
    direction_key: str
    mode: str
    acquisition_key: str
    frames: int
    settle_s: float
    check_every: int
    freeze_key: str
    checkpoint: Path
    phase_rms_cap: float
    out_dir: Path
    estimate_s: float

    def describe(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "direction": self.direction_key,
            "mode": self.mode,
            "acquisition": self.acquisition_key,
            "frames": self.frames,
            "settle_s": self.settle_s,
            "check_every": self.check_every,
            "updates_per_block": self.check_every,
            "freeze": self.freeze_key,
            "checkpoint": rel_to_root(self.checkpoint),
            "checkpoint_exists": self.checkpoint.is_file(),
            "phase_rms_cap": self.phase_rms_cap,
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
        default=ROOT / "data/debug/slm_transfer/time_to_target_matrix_20261127",
        help="矩阵根目录；每个变体落在 <out-root>/<arm_id>/",
    )
    parser.add_argument(
        "--execute", action="store_true",
        help="真正开设备串行执行；缺省只打印计划（本脚本作者不代传此参数）",
    )
    parser.add_argument(
        "--write-plan", action="store_true",
        help="dry-run 时把 <out-root>/matrix_plan.json 落盘（默认不写任何文件）",
    )
    parser.add_argument(
        "--cooldown-s", type=float, default=200.0,
        help="每两个变体之间的 SLM 冷却秒数（0 = 只打印提示不等待）",
    )
    parser.add_argument(
        "--wait-until-idle", type=float, default=120.0,
        help="转发给子脚本：开设备前轮询等待其它 python 进程退出的秒数",
    )
    parser.add_argument("--frames", type=int, help="覆盖所有变体的 frames（诊断用，破坏矩阵设计）")
    parser.add_argument(
        "--max-blocks", type=int, default=10,
        help="每个变体块数上限，须在 8-12（“到目标时间”实验约定的短预算）",
    )
    parser.add_argument(
        "--side", type=float, default=DEFAULT_SIDE_PX,
        help="目标边长（CCD 原生像元）；默认 61.032，与目标/历史 ABBA 对齐"
             "（子脚本默认 400 不可比）",
    )
    parser.add_argument(
        "--cv-threshold", type=float, default=DEFAULT_CV_THRESHOLD,
        help="实测核心 CV 接收判据（矩阵统一 0.10）",
    )
    parser.add_argument(
        "--exposure-ms", type=float, default=DEFAULT_EXPOSURE_MS,
        help="曝光；默认 0.08 ms（round1 非饱和区间 0.062-0.125 ms）。0.5 ms 曾造成"
             "约 1800 个 4095 饱和像元，不要再用",
    )
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--python", default=default_python(),
                        help="跑子脚本的解释器（默认仓库 .venv，其次当前解释器）")
    parser.add_argument(
        "--arms", default=None,
        help="只跑/只打印匹配的变体（逗号分隔，按 arm_id 子串匹配，如 fwd-A2）",
    )
    parser.add_argument(
        "--keep-going", action="store_true",
        help="某变体失败后仍继续后续变体（默认立即停止，避免带病占设备）",
    )
    parser.add_argument("--grab-overhead-s", type=float, default=GRAB_OVERHEAD_S)
    parser.add_argument("--compute-per-block-s", type=float, default=COMPUTE_PER_BLOCK_S)
    parser.add_argument("--startup-overhead-s", type=float, default=STARTUP_OVERHEAD_S)
    return parser.parse_args(argv)


def estimate_seconds(
    acquisition: Acquisition,
    frames: int,
    max_blocks: int,
    exposure_ms: float,
    grab_overhead_s: float,
    compute_per_block_s: float,
    startup_overhead_s: float,
) -> float:
    """单个变体墙钟粗估（±40%）：启动 + 块数 x（沉降 + 抓帧 + 每块计算）。"""
    per_frame = exposure_ms / 1000.0 + grab_overhead_s
    per_block = acquisition.settle_s + frames * per_frame + compute_per_block_s
    return startup_overhead_s + max_blocks * per_block


def build_arms(args: argparse.Namespace) -> list[Arm]:
    """全因子 2 x 3 x 2；变体顺序固定（方向 → 采集 → 冻结）以便复现。"""
    frames_override = args.frames
    arms: list[Arm] = []
    for direction in DIRECTIONS:
        for acquisition in ACQUISITIONS:
            for freeze in FREEZES:
                frames = int(frames_override) if frames_override else acquisition.frames
                estimate = estimate_seconds(
                    acquisition=acquisition,
                    frames=frames,
                    max_blocks=args.max_blocks,
                    exposure_ms=args.exposure_ms,
                    grab_overhead_s=args.grab_overhead_s,
                    compute_per_block_s=args.compute_per_block_s,
                    startup_overhead_s=args.startup_overhead_s,
                )
                arms.append(
                    Arm(
                        arm_id=f"{direction.key}-{acquisition.key}-{freeze.key}",
                        direction_key=direction.key,
                        mode=direction.mode,
                        acquisition_key=acquisition.key,
                        frames=frames,
                        settle_s=acquisition.settle_s,
                        check_every=acquisition.check_every,
                        freeze_key=freeze.key,
                        checkpoint=freeze.checkpoint,
                        phase_rms_cap=freeze.phase_rms_cap,
                        out_dir=Path(args.out_root) / f"{direction.key}-{acquisition.key}-{freeze.key}",
                        estimate_s=estimate,
                    )
                )
    return arms


def select_arms(arms: list[Arm], selector: str | None) -> list[Arm]:
    """按 arm_id 子串过滤；不匹配任何变体则抛 ValueError（CLI 层报错）。"""
    if not selector:
        return arms
    tokens = [t.strip().lower() for t in selector.split(",") if t.strip()]
    if not tokens:
        return arms
    chosen: list[Arm] = []
    for token in tokens:
        matched = [a for a in arms if token in a.arm_id.lower()]
        if not matched:
            raise ValueError(f"--arms 片段 '{token}' 未匹配任何变体")
        chosen.extend(a for a in matched if a not in chosen)
    return chosen


def arm_command(arm: Arm, args: argparse.Namespace, *, execute: bool) -> list[str]:
    """生成一条完整子脚本命令行（唯一入口，dry-run 与真跑同源）。"""
    command = [
        str(args.python),
        rel_to_root(TARGET_SCRIPT),
        "--out", rel_to_root(arm.out_dir),
        "--shapes", SHAPES,
        "--side", f"{args.side:g}",
        "--cv-threshold", f"{args.cv_threshold:g}",
        "--max-blocks", str(args.max_blocks),
        "--max-iterations", str(args.max_blocks * arm.check_every),
        "--check-every", str(arm.check_every),
        "--updates-per-block", str(arm.check_every),
        "--frames", str(arm.frames),
        "--exposure-ms", f"{args.exposure_ms:g}",
        "--settle-s", f"{arm.settle_s:g}",
        "--mode", arm.mode,
        "--checkpoint", rel_to_root(arm.checkpoint),
        "--phase-rms-cap", f"{arm.phase_rms_cap:g}",
        "--lr", f"{args.lr:g}",
        "--slm-number", str(args.slm_number),
        "--cam-id", str(args.cam_id),
        "--log-every-blocks", "1",
    ]
    if arm.mode == "anchored":
        command.extend(["--anchor-semantics", "preanchored"])
    if args.wait_until_idle and args.wait_until_idle > 0:
        command.extend(["--wait-until-idle", f"{args.wait_until_idle:g}"])
    if execute:
        command.append("--execute")
    return command


def matrix_plan_payload(arms: list[Arm], args: argparse.Namespace) -> dict[str, Any]:
    """机器可读的整份计划（含每个变体 offline 与 execute 两种命令形式）。"""
    return {
        "script": rel_to_root(Path(__file__)),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "out_root": rel_to_root(Path(args.out_root)),
        "serial_only": True,
        "target_script": rel_to_root(TARGET_SCRIPT),
        "common": {
            "shapes": SHAPES,
            "side_px": args.side,
            "cv_threshold": args.cv_threshold,
            "max_blocks": args.max_blocks,
            "exposure_ms": args.exposure_ms,
            "lr": args.lr,
            "slm_number": args.slm_number,
            "cam_id": args.cam_id,
            "cooldown_s": args.cooldown_s,
            "wait_until_idle_s": args.wait_until_idle,
        },
        "cooling_reminder_s": 200.0,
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
    total_estimate = sum(a.estimate_s for a in arms)
    cooldown_total = max(0, len(arms) - 1) * float(args.cooldown_s)
    print("=" * 78)
    print("time-to-target 矩阵（2026-11-27）—— 默认 dry-run，不开设备")
    print("=" * 78)
    print(f"变体数: {len(arms)}    out-root: {rel_to_root(Path(args.out_root))}")
    print(f"子进程解释器: {args.python}")
    print(
        f"统一参数: shapes={SHAPES} side={args.side:g} px  cv-threshold={args.cv_threshold:g}  "
        f"max-blocks={args.max_blocks}  max-iterations=max-blocks*check-every  lr={args.lr:g}"
    )
    print(
        f"目标尺寸: --side {args.side:g}（显式传入；子脚本默认 400 px 与目标/历史 ABBA "
        "61.032 px 不可比）"
    )
    print(
        f"曝光: {args.exposure_ms:g} ms（默认 0.08 = round1 实测非饱和区间 0.062-0.125 ms；"
        "0.5 ms 曾造成 ~1800 个 4095 饱和像元）"
    )
    print("      实验前仍建议跑 scripts/slm/probe_optical_path_validity.py 复核窗口与饱和")
    print(
        f"预计墙钟: 采集 ~{total_estimate / 60.0:.1f} min + 冷却 "
        f"{cooldown_total / 60.0:.1f} min ≈ {(total_estimate + cooldown_total) / 60.0:.1f} min（粗估 ±40%）"
    )
    print("-" * 78)
    print(
        f"{'arm':<12}{'mode':<9}{'帧':>4}{'沉降s':>8}{'每N更新':>9}"
        f"{'cap':>7}{'块':>4}{'粗估s':>7}  out"
    )
    for arm in arms:
        print(
            f"{arm.arm_id:<12}{arm.mode:<9}{arm.frames:>4}{arm.settle_s:>8.2f}"
            f"{arm.check_every:>9}{arm.phase_rms_cap:>7.3f}{args.max_blocks:>4}"
            f"{arm.estimate_s:>7.0f}  {rel_to_root(arm.out_dir)}"
        )
    print("-" * 78)
    print("逐变体完整命令（cwd = 仓库根；末尾 --execute 只在真跑时出现）:")
    for index, arm in enumerate(arms, start=1):
        print(f"\n[{index}/{len(arms)}] {arm.arm_id}  ({arm.direction_key}/{arm.acquisition_key}/"
              f"{arm.freeze_key})")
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
    print("           有任何残留先等它退出（或 --wait-until-idle 转发给子脚本再等）。")
    print("  失败策略: 任一个变体非 0 退出默认立即停止（--keep-going 才继续）。")
    if any(a.mode == "anchored" for a in arms):
        print("  anchored 变体: 只有 --execute 才有实测锚定；offline 形式只写 plan.json 并 skip。")
    missing = sorted({rel_to_root(a.checkpoint) for a in arms if not a.checkpoint.is_file()})
    if missing:
        print("  ⚠ 缺失 checkpoint: " + ", ".join(missing))
    else:
        print("  冻结源: 两档 checkpoint 均存在（见 matrix 表 / matrix_plan.json）。")
    print("=" * 78)


def _json_ready(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
        "time_to_target_matrix' -and $_.ProcessId -ne $PID } | "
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
        exit_code = 127
    elapsed = time.monotonic() - began
    record = {
        "arm_id": arm.arm_id,
        "started_utc": started,
        "seconds": round(elapsed, 2),
        "exit_code": int(exit_code),
        "command": subprocess.list2cmdline(command),
        "out_dir": rel_to_root(arm.out_dir),
        "console_log": rel_to_root(console_log),
    }
    state = "ok" if exit_code == 0 else "FAILED"
    print(f"[{state}] {arm.arm_id}  退出码 {exit_code}  用时 {elapsed:.1f} s", flush=True)
    return record


def execute_matrix(arms: list[Arm], args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "matrix_manifest.json"
    _json_ready(matrix_plan_payload(arms, args), out_root / "matrix_plan.json")

    missing = [rel_to_root(a.checkpoint) for a in arms if not a.checkpoint.is_file()]
    if missing:
        print("✗ 缺失 checkpoint，拒绝实验: " + ", ".join(sorted(set(missing))), file=sys.stderr)
        return 2

    manifest: dict[str, Any] = {
        "script": rel_to_root(Path(__file__)),
        "out_root": rel_to_root(out_root),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "serial_only": True,
        "cooldown_s": args.cooldown_s,
        "arms": [],
        "status": "running",
    }
    _json_ready(manifest, manifest_path)

    failures = 0
    try:
        for index, arm in enumerate(arms, start=1):
            if index > 1:
                cooldown_banner(index, len(arms), float(args.cooldown_s))
            release_check()
            command = arm_command(arm, args, execute=True)
            record = run_arm(arm, command, arm.out_dir / "console.log")
            manifest["arms"].append(record)
            if record["exit_code"] != 0:
                failures += 1
                _json_ready(manifest, manifest_path)
                if not args.keep_going:
                    manifest["status"] = "stopped_on_failure"
                    _json_ready(manifest, manifest_path)
                    print(f"✗ {arm.arm_id} 失败，按默认策略停止（--keep-going 可继续）",
                          file=sys.stderr)
                    return 4
            _json_ready(manifest, manifest_path)
    except KeyboardInterrupt:
        manifest["status"] = "aborted"
        _json_ready(manifest, manifest_path)
        print("用户中断：已记录到 matrix_manifest.json", file=sys.stderr)
        return 130

    manifest["status"] = "done" if failures == 0 else "done_with_failures"
    manifest["failures"] = failures
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _json_ready(manifest, manifest_path)
    print(f"\n矩阵结束: {len(arms)} 变体，失败 {failures}；manifest = {rel_to_root(manifest_path)}")
    return 0 if failures == 0 else 4


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 8 <= int(args.max_blocks) <= 12:
        print(f"✗ --max-blocks {args.max_blocks} 超出本轮约定 8-12", file=sys.stderr)
        return 2
    if args.frames is not None and int(args.frames) <= 0:
        print("✗ --frames 必须为正", file=sys.stderr)
        return 2
    if not float(args.side) > 0:
        print("✗ --side 必须为正（CCD 原生像元）", file=sys.stderr)
        return 2
    if not float(args.exposure_ms) > 0:
        print("✗ --exposure-ms 必须为正", file=sys.stderr)
        return 2
    if float(args.cooldown_s) < 0 or float(args.wait_until_idle) < 0:
        print("✗ --cooldown-s / --wait-until-idle 不能为负", file=sys.stderr)
        return 2

    arms = build_arms(args)
    try:
        selected = select_arms(arms, args.arms)
    except ValueError as exc:
        print(f"✗ {exc}；可用变体: " + ", ".join(a.arm_id for a in arms), file=sys.stderr)
        return 2

    print_plan(selected, args)

    if args.write_plan:
        plan_path = Path(args.out_root) / "matrix_plan.json"
        _json_ready(matrix_plan_payload(selected, args), plan_path)
        print(f"plan written: {rel_to_root(plan_path)}")

    if args.execute:
        return execute_matrix(selected, args)

    print("skip: requires --execute（dry-run 不 import 驱动、不 spawn 子进程、不写数据）")
    return verify_no_driver_imports()


if __name__ == "__main__":
    raise SystemExit(main())
