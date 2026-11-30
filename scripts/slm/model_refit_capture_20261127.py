"""B 线第 3 步：冻结物理预测模型重拟合的短链路采集执行器（2026-11-27）。

用途：按 ``report/shape_trials/time_to_target_20261127/b_model_refit_plan_20261127.md``
第 3 步，采一批「零相位 + 已知相位」短链路数据（含 signed probe），供
``ao_shaping.tools.slm.transfer.fit --dataset`` 重拟合冻结的物理预测模型。

本脚本不重写硬件流程：探针序列直接复用 ``transfer/capture.probes``（
``reference_start`` / 带符号 ``ramp_x|y_{64,128}_{±1}`` / ``probe_XXX_{family}`` /
``reference_end``），采集与曝光阶梯、位深回读校验、清单与落盘全部交给生产
``transfer/capture.capture``。因此输出目录布局与 ``transfer/fit.load_dataset``
完全一致。

关键约束：

- ``capture.capture`` 内部用 ``getattr(args, "bit_depth", None)`` 读位深，但它的
  CLI 没有 ``--bit-depth``；所以本脚本自己用 ``SimpleNamespace`` 组装带
  ``bit_depth=12`` 的 args 再调用。
- ``capture`` 自己 ``mkdir(parents=True, exist_ok=False)``，所以 ``--out`` 必须
  **不存在**，本脚本不得预先建目录。
- 只占 SLM #1 + Daheng cam 0；不开激光。默认 plan-only，``--execute`` 才开设备。
- 设备锁：``--execute`` 时先 ``wait_until_idle``，再在**整个采集期间**持有
  ``DeviceLock``；``finally`` 一定释放并把释放时刻写回记录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from ao_shaping.tools.slm.transfer import capture

RECORD_NAME = "model_refit_capture_record.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
_HEX40_RE = re.compile(r"[0-9a-fA-F]{40}")


def utc_now() -> str:
    """返回微秒精度的 UTC 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def git_head() -> str:
    """读取仓库 HEAD；仓库不可用或输出不可解析时返回 ``unknown``。"""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    # 本机 git 可能被包装器在前面追加提示行，只取形如 40 位哈希的那一行。
    for line in reversed(done.stdout.splitlines()):
        match = _HEX40_RE.search(line.strip())
        if match:
            return match.group(0).lower()
    return "unknown"


def tool_freeze() -> dict[str, object]:
    """记录工具版本冻结信息：HEAD 与 ``capture.py`` 的 sha256。"""
    capture_path = Path(capture.__file__).resolve()
    return {
        "git_head": git_head(),
        "capture_py_path": str(capture_path),
        "capture_py_sha256": hashlib.sha256(capture_path.read_bytes()).hexdigest(),
        "repo_root": str(REPO_ROOT),
        "recorded_utc": utc_now(),
    }


def build_plan(args: argparse.Namespace) -> list[tuple[str, str, tuple[int, ...]]]:
    """按 ``capture.probes`` 展开本次采集计划，返回 (label, split, shape) 列表。"""
    rows: list[tuple[str, str, tuple[int, ...]]] = []
    for label, split, grid in capture.probes(
        args.grid, args.count, args.seed, tuple(args.ramp_periods)
    ):
        rows.append(
            (
                label,
                split,
                tuple(int(v) for v in getattr(grid, "shape", ())),
            )
        )
    return rows


def build_namespace(args: argparse.Namespace) -> SimpleNamespace:
    """组装 ``capture()`` 需要的 args（含它 CLI 不暴露的 ``bit_depth``）。"""
    return SimpleNamespace(
        out=args.out,
        execute=True,
        camera=args.camera,
        cam_id=args.cam_id,
        bit_depth=args.bit_depth,
        slm_number=args.slm_number,
        grid=args.grid,
        ramp_periods=tuple(args.ramp_periods),
        count=args.count,
        frames=args.frames,
        seed=args.seed,
        exposure_max_steps=args.exposure_max_steps,
        exposure_ms=args.exposure_ms,
        save_dataset=True,
        device=None,
        checkpoint=None,
    )


def build_record(
    args: argparse.Namespace,
    plan: list[tuple[str, str, tuple[int, ...]]],
) -> dict[str, object]:
    """组装最终写入 ``model_refit_capture_record.json`` 的文档（结果字段后填）。"""
    return {
        "schema": "model_refit_capture_20261127/1",
        "out": str(args.out),
        "execute": True,
        "params": {
            "grid": args.grid,
            "ramp_periods": [int(p) for p in args.ramp_periods],
            "count": args.count,
            "frames": args.frames,
            "seed": args.seed,
            "bit_depth": args.bit_depth,
            "exposure_ms": args.exposure_ms,
            "exposure_max_steps": args.exposure_max_steps,
            "camera": args.camera,
            "cam_id": args.cam_id,
            "slm_number": args.slm_number,
            "wait_until_idle_s": args.wait_until_idle,
        },
        "tool_freeze": tool_freeze(),
        "plan": [
            {"label": label, "split": split, "shape": list(shape)}
            for label, split, shape in plan
        ],
        "manifest": [],
        "result": "running",
        "error": None,
        "device_wait": None,
        "lock": None,
        "written_utc": None,
    }


def write_record(out: Path, doc: dict[str, object]) -> Path | None:
    """把采集记录写到 ``args.out`` 下；尽力而为，写不了只告警不抛出。"""
    path = out / RECORD_NAME
    if not out.is_dir():
        # 失败在 capture 建目录之前（如设备等待未通过）：此时不能建目录，否则
        # 会让重跑违反 capture 的 exist_ok=False 契约。
        print(
            f"NOTE: {out} was never created; capture record not written.",
            file=sys.stderr,
        )
        return None
    try:
        doc["written_utc"] = utc_now()
        path.write_text(
            json.dumps(doc, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    except OSError as exc:
        print(
            f"WARNING: could not write capture record {path}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None
    return path


def read_manifest_files(out: Path) -> list[str]:
    """采集返回前尽力读取 ``manifest.json`` 的文件名列表（只用于记录）。"""
    path = out / "manifest.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    return [str(row.get("file", "")) for row in rows if isinstance(row, dict)]


def print_plan(
    args: argparse.Namespace,
    plan: list[tuple[str, str, tuple[int, ...]]],
) -> None:
    """打印 plan-only 计划：每行 label/split/控制网格形状。"""
    n_ramps = 2 * len(args.ramp_periods) * 2
    for index, (label, split, shape) in enumerate(plan, start=1):
        print(f"{index:3d} {split:12s} {label:32s} grid={shape}")
    print(
        f"\nPLAN ONLY: {len(plan)} 个探针行 = reference_start(1) + "
        f"ramp({n_ramps}) + probe_grid({args.count}) + reference_end(1)。"
    )
    print(f"Resolved --out: {args.out}（必须不存在；capture 用 exist_ok=False）")
    print(
        f"Resolved --bit-depth: {args.bit_depth}（采集前由 capture 回读校验）"
    )
    print(
        f"Resolved --exposure-ms: {args.exposure_ms} ms"
        f"（起始种子，曝光阶梯 max_steps={args.exposure_max_steps}）"
    )
    print(f"Grid: {args.grid} x {args.grid}（控制网格）")
    print(
        f"Device lock: --wait-until-idle {args.wait_until_idle:g}s；"
        "0 同时关闭等待与加锁；执行期间独占 SLM #"
        f"{args.slm_number} + {args.camera} cam {args.cam_id}（不开激光）。"
    )
    print("Re-run with --execute to open hardware and acquire.")


def run_capture(args: argparse.Namespace, plan: list[tuple[str, str, tuple[int, ...]]]) -> None:
    """``--execute`` 路径：等设备、持锁、采集、写记录。"""
    namespace = build_namespace(args)
    doc = build_record(args, plan)

    # --- 延迟导入设备驱动（本脚本唯一导入驱动的处）----------------------- #
    from ao_shaping.tools.kernels import device_mutex
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    lock: DeviceLock | None = None
    device_wait: dict[str, object] = {
        "budget_s": 0.0,
        "status": "skipped",
        "waited_s": 0.0,
        "own_process_tree": False,
        "holder_pid": None,
        "holder_cmdline": None,
        "detail": "waiting disabled (--wait-until-idle 0)",
        "remedy": "",
    }
    lock_record: dict[str, object] = {
        "path": None,
        "held": False,
        "acquired_utc": None,
        "held_s": None,
        "released": None,
        "released_utc": None,
        "release_error": None,
    }

    def release_lock() -> None:
        """释放设备锁并把持有/释放时刻写回记录（异常路径同样调用）。"""
        if lock_record["acquired_utc"] is not None:
            lock_record["held_s"] = round(
                (
                    datetime.now(timezone.utc)
                    - datetime.fromisoformat(str(lock_record["acquired_utc"]))
                ).total_seconds(),
                3,
            )
        if lock is None:
            lock_record["released_utc"] = utc_now()
            return
        try:
            lock.release()
            lock_record["released"] = True
        except Exception as exc:  # pragma: no cover - 面向操作者的保护
            lock_record["release_error"] = f"{type(exc).__name__}: {exc}"
            print(
                f"WARNING: device lock release failed: {lock_record['release_error']}",
                file=sys.stderr,
            )
        finally:
            lock_record["released_utc"] = utc_now()

    try:
        # --- 设备等待与持锁（整个采集期间持有）-------------------------- #
        if args.wait_until_idle > 0:
            verdict = device_mutex.wait_until_idle(
                args.wait_until_idle,
                slm_number=args.slm_number,
                cam_id=args.cam_id,
                cam_type=args.camera,
                own_paths=[Path(__file__).resolve()],
                exposure_ms=float(args.exposure_ms),
            )
            device_wait = {
                "budget_s": args.wait_until_idle,
                "status": verdict.status,
                "waited_s": round(verdict.waited_s, 3),
                "own_process_tree": verdict.holder_is_me,
                "holder_pid": (
                    verdict.holder.pid if verdict.holder is not None else None
                ),
                "holder_cmdline": (
                    verdict.holder.cmdline if verdict.holder is not None else None
                ),
                "detail": verdict.detail,
                "remedy": verdict.remedy,
            }
            if not verdict.ok:
                headline = verdict.reason or verdict.detail or verdict.status
                raise SystemExit(
                    f"device unavailable ({verdict.kind or verdict.status}): "
                    f"{headline} -- {verdict.remedy}"
                )
            # wait_until_idle 清场成功时把锁交回来；否则自己取共享锁。
            if verdict.lock is not None:
                lock = verdict.lock
            else:
                lock = DeviceLock.default()
                if not lock.acquire(timeout=0.0):
                    raise SystemExit(
                        "device lock could not be acquired right after the idle wait; "
                        "another session took it — rerun (or wait for it to finish)"
                    )

        lock_record["path"] = str(lock.path) if lock is not None else None
        lock_record["held"] = lock.is_locked() if lock is not None else False
        lock_record["acquired_utc"] = utc_now() if lock is not None else None

        # capture() 自己创建 args.out（exist_ok=False），此处不得预先建目录。
        samples = capture.capture(namespace)
        manifest = list(samples) if hasattr(samples, "__iter__") else []
        doc["manifest"] = manifest
        doc["manifest_source"] = "capture() return mapping (fit payload keys)"
        if not manifest:
            doc["manifest"] = read_manifest_files(args.out)
            doc["manifest_source"] = "manifest.json (fallback)"
        doc["result"] = "completed"
        print(f"Acquisition complete -> {args.out}")
        print(f"Manifest entries: {len(doc['manifest'])}")
    except BaseException as exc:
        # 不吞异常：记进 record 后原样抛回；finally 仍会释放锁。
        doc["result"] = "failed"
        doc["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        release_lock()
        doc["device_wait"] = device_wait
        doc["lock"] = lock_record
        record_path = write_record(args.out, doc)
        if record_path is not None:
            print(f"Capture record -> {record_path}")


def main() -> None:
    """CLI 入口：默认 plan-only，``--execute`` 才打开硬件。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="采集输出目录（必须不存在）")
    parser.add_argument("--grid", type=int, default=128, help="控制网格边长")
    parser.add_argument(
        "--ramp-periods",
        type=int,
        nargs="+",
        default=[64, 128],
        help="ramp 探针周期（SLM 像素，必须为正）",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=12,
        help="probe_grid 相位数（必须 >= 6，保证 train / validation 两个划分都非空）",
    )
    parser.add_argument("--frames", type=int, default=3, help="每个相位的帧数（必须 >= 2）")
    parser.add_argument("--seed", type=int, default=102319, help="probe_grid 随机种子")
    parser.add_argument(
        "--bit-depth",
        type=int,
        default=12,
        choices=(8, 12, 16),
        metavar="BITS",
        help=(
            "下发给相机的位深（经 capture._resolve_capture_exposure 与 "
            "_verify_capture_bit_depth 回读校验）。默认 12；8 仅用于复跑历史 Mono8 数据。"
        ),
    )
    parser.add_argument(
        "--exposure-ms",
        type=float,
        default=0.08,
        metavar="MS",
        help="交给 capture 的起始曝光（ms）；曝光阶梯从这里开始自适应。",
    )
    parser.add_argument(
        "--exposure-max-steps",
        type=int,
        default=2,
        help="曝光阶梯的最大步数（传给 capture，必须 >= 2）。",
    )
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument(
        "--wait-until-idle",
        type=float,
        default=120.0,
        metavar="SECONDS",
        help=(
            "打开硬件前（仅 --execute）最多等待 SECONDS 秒让设备锁/其它硬件进程释放，"
            "随后在整个采集期间持有 device_mutex 锁（默认 120）。"
            "传 0 同时关闭等待与加锁（仓库约定：0 = 关）。"
        ),
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not math.isfinite(args.wait_until_idle) or args.wait_until_idle < 0:
        parser.error("--wait-until-idle 必须是非负有限数")
    if args.grid <= 0:
        parser.error("--grid 必须为正整数")
    if args.count < 6:
        parser.error("--count 必须 >= 6（train / validation 两个划分都要非空）")
    if args.frames < 2:
        parser.error("--frames 必须 >= 2")
    if args.exposure_max_steps < 2:
        parser.error("--exposure-max-steps 必须 >= 2")
    if not math.isfinite(args.exposure_ms) or args.exposure_ms <= 0:
        parser.error("--exposure-ms 必须是正有限数")
    if any(p <= 0 for p in args.ramp_periods):
        parser.error("--ramp-periods 必须全部为正整数")

    plan = build_plan(args)

    if not args.execute:
        print_plan(args, plan)
        return

    if args.out.exists():
        parser.error(
            f"--out 已存在：{args.out}（capture 用 exist_ok=False；短链路采集"
            "中断后必须删目录重跑，不要复用旧目录）"
        )
    run_capture(args, plan)


if __name__ == "__main__":
    main()
