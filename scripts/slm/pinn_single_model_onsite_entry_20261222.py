"""PINN 单模型下一轮上机入口与无设备自检（2026-12-22）。

用途
----
本脚本是下一轮 PINN 单模型上机采集的**统一入口**，把「上机前置门 → 采集状态
→ 命令构造 → 模拟设备自检」串成一条可审计链路。三种模式：

* ``dry-run``：只读校验相位盘哈希/格式、探针盘、上机前置门与设备锁，构造命令，
  不打开任何 SDK、不获取锁、不写设备寄存器。用于离线确认入口配置自洽。
* ``simulate``：用 ``machine_capture_v4`` 的合成设备跑通完整门禁与逐帧停止链路，
  输出合成帧与 ``capture_manifest.json``。结果仅证明流程可执行，不构成实测证据。
* ``capture``：上机入口。仅当上机前置门 PASS、设备锁空闲、探针盘通过、且显式
  ``--execute --device-release --confirm RUN`` 四重条件齐备时才放行；否则输出
  BLOCKED 与阻断原因，不执行任何设备命令。本轮设备停机，不运行该模式。

上机前置门禁
------------
读取 ``PREFLIGHT_PATH`` 指向的机读结果，要求 ``verdict == PASS`` 且无硬失败、
无可评估缺口。任一条件不满足即 BLOCKED，绝不放宽门限或把离线推断当作实测。

逐帧自动停止条件
----------------
复用 ``machine_capture_v4`` 的 ``CaptureHardStop``：平场三帧门禁失败、平场峰值
漂移超过 10%、平场线性残差超限、曝光阶梯饱和或峰值越界、正式成形帧门禁失败。
任一触发立即停止后续帧采集并写 ``capture_manifest.json``，不继续上机。

边界
----
* 本轮设备停机：不导入设备 SDK、不枚举设备、不获取采集锁、不写网卡。
* ``simulate`` 的合成帧不得当作实测证据；正式判定仍以冻结三指标与真实 transfer
  相位盘为唯一口径。

用法（仓库根，项目虚拟环境）::

    .\\.venv\\Scripts\\python.exe scripts/slm/pinn_single_model_onsite_entry_20261222.py \\
        dry-run --plan data/debug/pinn_onsite_adapter_20261220/comparison_plan.json \\
        --out data/debug/pinn_single_model_onsite_entry_20261222/dry_run

    .\\.venv\\Scripts\\python.exe scripts/slm/pinn_single_model_onsite_entry_20261222.py \\
        simulate --plan data/debug/pinn_onsite_adapter_20261220/comparison_plan.json \\
        --out data/debug/pinn_single_model_onsite_entry_20261222/simulate
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_SLM = ROOT / "scripts" / "slm"
for _p in (ROOT, ROOT / "src", SCRIPTS_SLM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.slm import pinn_onsite_adapter_20261220 as adapter  # noqa: E402

DEFAULT_PLAN = adapter.OUT_DIR / "comparison_plan.json"
DEFAULT_OUT = ROOT / "data" / "debug" / "pinn_single_model_onsite_entry_20261222"
MACHINE_CAPTURE_V4 = (
    SCRIPTS_SLM / "target_phase_net_20261214" / "machine_capture_v4.py"
)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def build_commands(plan_path: Path, out_dir: Path) -> list[str]:
    """构造下一轮上机采集命令序列（字符串，不执行）。"""
    py = sys.executable
    probe_dir = out_dir / "probe_observe"
    formal_dir = out_dir / "formal_capture"
    probe = adapter.probe_plate_record()
    gray_arg = probe["files"].get("gray993.npy", {}).get("path", "<FROZEN_PROBE_GRAY>")
    grid_arg = probe["files"].get("model_phase.npy", {}).get("path", "<FROZEN_PROBE_GRID>")
    return [
        f'{py} scripts/slm/target_phase_net_20261214/machine_capture.py observe '
        f'--out {probe_dir} --probe-gray "{gray_arg}" --probe-grid "{grid_arg}"',
        f"{py} scripts/slm/target_phase_net_20261214/machine_capture_v4.py compare "
        f"--out {formal_dir} --plan {plan_path} --flat-exposure-ms 0.022 --repeats 5",
    ]


def dry_run(plan_path: Path, out_dir: Path) -> dict[str, Any]:
    """无设备预检：plan + 探针盘 + 上机前置门 + 设备锁，构造命令，不触碰设备。"""
    status = adapter.capture_status(plan_path, execute=False, device_release=False, confirm="")
    status["commands"] = build_commands(plan_path, out_dir)
    status["mode"] = "dry-run"
    status["hard_fail"] = list(status["preflight"].get("hard_fail") or [])
    status["hard_fail"].extend(
        b for b in status["blockers"] if "上机前置门" in b
    )
    # dry-run 本身不构成设备放行；只记录门禁状态与阻断原因。
    status["verdict"] = "NO_GO" if status["hard_fail"] else "GATE_REVIEW"
    _atomic_json(out_dir / "dry_run_manifest.json", status)
    return status


def simulate(plan_path: Path, out_dir: Path) -> dict[str, Any]:
    """用合成设备跑通完整门禁与逐帧停止链路；不打开任何真实设备。"""
    commands = build_commands(plan_path, out_dir)
    py = sys.executable
    compare_cmd = [
        py, str(MACHINE_CAPTURE_V4), "compare",
        "--out", str(out_dir / "formal_capture"),
        "--plan", str(plan_path),
        "--flat-exposure-ms", "0.022",
        "--repeats", "5",
        "--simulate",
    ]
    result: dict[str, Any] = {
        "mode": "simulate",
        "plan": str(plan_path),
        "plan_sha256": adapter.sha256(plan_path),
        "commands": commands,
        "simulate_command": " ".join(compare_cmd),
        "note": "合成帧流程自测，不是设备采集；结果不得作为实测证据",
    }
    preflight = adapter._preflight_status()
    result["preflight"] = preflight
    # simulate 是无设备流程自测，真实设备物理前置门不阻塞合成链路；
    # 仅记录状态，上机 capture 模式才以该门为硬阻断。
    proc_env = dict(os.environ)
    proc_env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "src")] + (
            [proc_env["PYTHONPATH"]] if proc_env.get("PYTHONPATH") else []
        )
    )
    proc = subprocess.run(
        compare_cmd, capture_output=True, text=True, encoding="utf-8",
        errors="replace", cwd=str(ROOT), env=proc_env,
    )
    result["returncode"] = proc.returncode
    result["stdout_tail"] = proc.stdout[-4000:]
    result["stderr_tail"] = proc.stderr[-4000:]
    manifest_path = out_dir / "formal_capture" / "capture_manifest.json"
    if manifest_path.exists():
        result["capture_manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
        result["status"] = (
            "simulation-ok" if proc.returncode == 0 else "simulation-stopped"
        )
    else:
        result["status"] = "simulation-failed"
        result["error"] = "合成采集未写出 capture_manifest.json"
    _atomic_json(out_dir / "simulate_manifest.json", result)
    return result


def capture(
    plan_path: Path,
    out_dir: Path,
    *,
    execute: bool,
    device_release: bool,
    confirm: str,
) -> dict[str, Any]:
    """上机入口：四重条件齐备才放行；否则 BLOCKED，不执行设备命令。"""
    status = adapter.capture_status(
        plan_path, execute=execute, device_release=device_release, confirm=confirm
    )
    status["commands"] = build_commands(plan_path, out_dir)
    status["mode"] = "capture"
    if status["status"] == "READY" and execute:
        # 本轮设备停机，不执行；命令已落盘供下一轮设备在线时人工核对后运行。
        status["executed"] = False
        status["execute_note"] = (
            "本轮设备停机未执行；下一轮设备在线且四重条件仍齐备时，按 commands 运行"
        )
    _atomic_json(out_dir / "capture_status.json", status)
    return status


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    common.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("dry-run", parents=[common], help="无设备预检，构造命令，不触碰设备")
    sub.add_parser("simulate", parents=[common], help="合成设备跑通门禁与逐帧停止链路")
    p_cap = sub.add_parser("capture", parents=[common], help="上机入口；四重条件齐备才放行")
    p_cap.add_argument("--execute", action="store_true")
    p_cap.add_argument("--device-release", action="store_true")
    p_cap.add_argument("--confirm", default="")
    args = parser.parse_args(argv)

    plan = args.plan if args.plan.is_absolute() else ROOT / args.plan
    out = args.out if args.out.is_absolute() else ROOT / args.out
    if args.mode == "dry-run":
        status = dry_run(plan, out)
    elif args.mode == "simulate":
        status = simulate(plan, out)
    else:
        status = capture(
            plan, out, execute=args.execute,
            device_release=args.device_release, confirm=args.confirm,
        )
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if args.mode == "dry-run":
        return 0 if status["verdict"] != "NO_GO" else 2
    if args.mode == "simulate":
        return 0 if status["status"] == "simulation-ok" else 3
    return 0 if status["status"] != "BLOCKED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
