# -*- coding: utf-8 -*-
"""同曝光 reference+ramp 重采（2026-12-01）：为艾里尺度标定消除逐探针曝光差异。

为什么这样采
------------
``airy_scale_20261201`` 的 6 条 warnings 里，``Ky`` 偏 0.708% 与 ``FWHM`` 偏 7.21%
（对照 ``data/slm_geometry_calib_20261111.npz``）都落在同一个嫌疑上：**参考探针与
斜坡探针用了不同曝光**。r2 采集里每条探针各自跑 ``adapt_exposure`` 阶梯，零相位参考
落在 0.066/0.068 ms，斜坡落在 0.124 ms —— 形状与尺度是在两套曝光下量的。

掩膜系数 1.5/2.0/2.5 的离线重判证伪了「圆孔掩膜切掉光斑尾部」这条：``FWHM``、
``r0``、``EE90`` 三个量一个字都不随掩膜变，``K`` 只在 x 轴上变 1%–2%。所以差异不是
分析口径造成的，只能来自采集条件。

本脚本只采 10 条探针（reference_start、±x/±y 各 @64、@128、reference_end），
全部锁在同一个曝光下：

* ``--exposure-lock-ms auto``（默认）：首个探针 ``reference_start`` 仍走正常曝光阶梯，
  落定后**其后全部探针**沿用该曝光，不再跑阶梯；
* ``--exposure-lock-ms <ms>``：连参考探针也锁死在该值上，完全不跑阶梯（斜坡太暗时
  的兜底，可试 0.09–0.10 ms）。

判读入口不变::

    python scripts/slm/airy_scale_probe_20261201.py --run <out>

硬件纪律
--------
一次会话只 open/close 设备一次（在 ``capture.capture`` 内），全程持设备锁。开设备前
默认**持锁空等** ``--post-acquire-delay-s 210`` 秒：SLM #1 背对背 open/close 间隔
<200 s 会把驱动板打到假死，只能手动重启。

用法::

    python scripts/slm/airy_sameexposure_capture_20261201.py --out <dir>            # plan-only
    python scripts/slm/airy_sameexposure_capture_20261201.py --out <dir> --execute  # 实验
    python scripts/slm/airy_sameexposure_capture_20261201.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ao_shaping.tools.slm.transfer import capture
from ao_shaping.tools.slm.transfer.capture import parse_exposure_lock

PLAN_NAME = "probe_plan.json"
LOCK_EVIDENCE_NAME = "device_lock.json"
SCHEMA = "airy_sameexposure_capture/1"

#: 斜坡周期取 (64, 128)：与 r2 采集的探针族**逐条可比**，且每条轴有 4 个采样点
#: （±1 × 两周期）—— 两点拟合（只有 ±64）没有残差可看，斜率对不对、轴是否线性
#: 都判不出来；多采 4 条探针只多几十帧，占机时间相对 210 s 持锁空等可忽略。
RAMP_PERIODS = (64, 128)


def _utc_now() -> str:
    """返回微秒精度的 UTC 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def expected_labels(grid: int, seed: int) -> list[str]:
    """本脚本要采的探针清单 —— 直接问 ``capture.probes``，不另抄一份标签表。"""
    return [
        str(label)
        for label, _split, _grid in capture.probes(grid, 0, seed, RAMP_PERIODS)
    ]


def build_plan_doc(args: argparse.Namespace, labels: list[str]) -> dict[str, Any]:
    """落盘计划文档：探针清单、曝光锁、帧数与占机预算。"""
    per_probe_frames = int(args.frames)
    return {
        "schema": SCHEMA,
        "grid": int(args.grid),
        "frames": per_probe_frames,
        "ramp_periods": list(RAMP_PERIODS),
        "seed": int(args.seed),
        "probes": labels,
        "probe_count": len(labels),
        "planned_frames": len(labels) * per_probe_frames,
        "exposure_lock": args.exposure_lock_ms,
        "seed_exposure_ms": args.exposure_ms,
        "post_acquire_delay_s": float(args.post_acquire_delay_s),
        "rule": "同一次会话内所有探针同一曝光；饱和或低于该帧噪声底即报错停采",
        "written_utc": _utc_now(),
    }


def write_lock_evidence(
    out: Path,
    wait_until_idle_s: float,
    device_wait: dict[str, object],
    lock_record: dict[str, object],
    post_acquire_delay_s: float,
) -> Path | None:
    """把设备锁的等待/获取/释放证据写到 ``device_lock.json``（尽力而为）。"""
    doc = {
        "schema": f"{SCHEMA}/device_lock",
        "wait_until_idle_s": wait_until_idle_s,
        "post_acquire_delay_s": post_acquire_delay_s,
        "device_wait": device_wait,
        "lock": lock_record,
        "written_utc": _utc_now(),
    }
    path = out / LOCK_EVIDENCE_NAME
    try:
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:  # pragma: no cover - 面向操作者的保护
        print(f"WARNING: 无法写设备锁证据 {path}: {exc}", file=sys.stderr)
        return None
    return path


def self_test() -> int:
    """离线自检：探针清单、± 相位互为负、曝光锁 CLI 类型、计划文档可序列化。"""
    grid, seed = 128, 20261201
    labels = expected_labels(grid, seed)
    if labels != [
        "reference_start",
        "ramp_x_64_-1",
        "ramp_x_64_1",
        "ramp_x_128_-1",
        "ramp_x_128_1",
        "ramp_y_64_-1",
        "ramp_y_64_1",
        "ramp_y_128_-1",
        "ramp_y_128_1",
        "reference_end",
    ]:
        raise SystemExit(f"self-test FAIL: 探针清单不符: {labels}")
    if len(labels) != len(set(labels)):
        raise SystemExit("self-test FAIL: 探针标签重复")
    phases = {
        str(label): np.asarray(phase, dtype=np.float64)
        for label, _split, phase in capture.probes(grid, 0, seed, RAMP_PERIODS)
    }
    for axis in ("x", "y"):
        for period in RAMP_PERIODS:
            positive = phases[f"ramp_{axis}_{period}_1"]
            negative = phases[f"ramp_{axis}_{period}_-1"]
            if not np.isfinite(positive).all() or not np.isfinite(negative).all():
                raise SystemExit(f"self-test FAIL: {axis}@{period} 斜坡相位含 NaN/Inf")
            if float(np.abs(positive + negative).max()) != 0.0:
                raise SystemExit(f"self-test FAIL: {axis}@{period} ± 斜坡相位不互为负")
            if float(np.abs(positive).max()) <= 0.0:
                raise SystemExit(f"self-test FAIL: {axis}@{period} 斜坡相位恒零")
    if parse_exposure_lock("auto") != "auto":
        raise SystemExit("self-test FAIL: 'auto' 未被识别")
    if float(parse_exposure_lock("0.066")) != 0.066:
        raise SystemExit("self-test FAIL: 数字锁值解析错误")
    args = build_parser().parse_args(["--out", ".self_test_airy_sameexposure"])
    doc = build_plan_doc(args, labels)
    json.dumps(doc, ensure_ascii=False)
    if doc["exposure_lock"] != "auto" or doc["planned_frames"] != len(labels) * args.frames:
        raise SystemExit(f"self-test FAIL: 计划文档字段不符: {doc}")
    print(
        f"self-test OK: probes={len(labels)} frames={doc['planned_frames']} "
        f"lock={doc['exposure_lock']!r} ramp_periods={list(RAMP_PERIODS)}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI 定义；默认 plan-only，``--execute`` 才打开硬件。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="采集输出目录（--execute 时须不存在）")
    parser.add_argument("--frames", type=int, default=5, help="每条探针的帧数")
    parser.add_argument("--grid", type=int, default=128, help="SLM 相位网格（边长像素）")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--bit-depth", type=int, default=12, choices=(8, 12, 16), metavar="BITS"
    )
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument(
        "--exposure-ms",
        type=float,
        default=0.066,
        help="相机初始曝光 / 自动锁阶梯的种子（ms）。auto 锁最终取首个探针的落定值。",
    )
    parser.add_argument("--exposure-max-steps", type=int, default=6)
    parser.add_argument(
        "--exposure-lock-ms",
        type=parse_exposure_lock,
        default="auto",
        help="所有探针的固定曝光：'auto' = 首个探针（reference_start）阶梯落定后锁定；"
        "正数 = 连参考探针也锁死在该毫秒值（完全不跑阶梯）。",
    )
    parser.add_argument("--wait-until-idle", type=float, default=120.0, metavar="S")
    parser.add_argument(
        "--post-acquire-delay-s",
        type=float,
        default=210.0,
        help="持锁后、开设备前的空等秒数（背对背 open/close 间隔纪律；上一会话刚关设备时别调小）",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    """CLI 入口：plan-only 打印探针与曝光锁，``--execute`` 才打开 SLM/CCD。"""
    args = build_parser().parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    if args.frames < 2:
        raise SystemExit("--frames 至少为 2（噪声需帧间散布）")
    if args.execute and args.out is None:
        raise SystemExit("--execute 需要 --out")
    labels = expected_labels(int(args.grid), int(args.seed))
    plan_doc = build_plan_doc(args, labels)
    print(f"probes={labels}")
    print(
        f"frames/probe={args.frames} planned_frames={plan_doc['planned_frames']} "
        f"grid={args.grid} ramp_periods={list(RAMP_PERIODS)}"
    )
    print(
        f"exposure_lock={args.exposure_lock_ms!r} seed_exposure_ms={args.exposure_ms} "
        f"post_acquire_delay_s={args.post_acquire_delay_s:g}"
    )
    print("rule: 所有探针同一曝光；饱和或低于该帧噪声底 -> 立即报错停采（数据保留）")
    if not args.execute:
        print(f"Resolved --out: {args.out}")
        print(
            "NOTE: --execute requires a fresh --out directory (capture uses exist_ok=False)."
        )
        return

    namespace = SimpleNamespace(
        out=args.out,
        execute=True,
        camera=args.camera,
        cam_id=args.cam_id,
        bit_depth=args.bit_depth,
        slm_number=args.slm_number,
        grid=args.grid,
        ramp_periods=RAMP_PERIODS,
        # count=0：只采标定段（reference_start + ±斜坡 + reference_end），没有逐模式
        # 验证探针 —— 本脚本只为艾里尺度复核取证。
        count=0,
        frames=args.frames,
        seed=args.seed,
        exposure_max_steps=args.exposure_max_steps,
        exposure_ms=args.exposure_ms,
        exposure_lock_ms=args.exposure_lock_ms,
        save_dataset=True,
        device=None,
        checkpoint=None,
    )

    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.kernels.device_mutex import wait_until_idle as wait_devices

    lock = None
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
    if args.wait_until_idle > 0:
        wait_kwargs: dict[str, object] = {
            "slm_number": args.slm_number,
            "cam_id": args.cam_id,
            "cam_type": args.camera,
            "own_paths": [Path(__file__).resolve()],
        }
        if args.exposure_ms is not None:
            wait_kwargs["exposure_ms"] = float(args.exposure_ms)
        verdict = wait_devices(args.wait_until_idle, **wait_kwargs)
        device_wait = {
            "budget_s": args.wait_until_idle,
            "status": verdict.status,
            "waited_s": round(verdict.waited_s, 3),
            "own_process_tree": verdict.holder_is_me,
            "holder_pid": verdict.holder.pid if verdict.holder is not None else None,
            "holder_cmdline": verdict.holder.cmdline
            if verdict.holder is not None
            else None,
            "detail": verdict.detail,
            "remedy": verdict.remedy,
        }
        if not verdict.ok:
            headline = verdict.reason or verdict.detail or verdict.status
            raise SystemExit(
                f"device unavailable ({verdict.kind or verdict.status}): "
                f"{headline} -- {verdict.remedy}"
            )
        if verdict.lock is not None:
            lock = verdict.lock
        else:
            lock = DeviceLock.default()
            if not lock.acquire(timeout=0.0):
                raise SystemExit(
                    "device lock could not be acquired right after the idle wait"
                )

    lock_record: dict[str, object] = {
        "path": str(lock.path) if lock is not None else None,
        "held": lock.is_locked() if lock is not None else False,
        "acquired_utc": _utc_now() if lock is not None else None,
        "held_s": None,
        "released": None,
        "release_error": None,
    }

    def release_lock() -> None:
        """释放设备锁，并把持有/释放结果写进证据记录。"""
        if lock_record["acquired_utc"] is not None:
            lock_record["held_s"] = round(
                (
                    datetime.now(timezone.utc)
                    - datetime.fromisoformat(str(lock_record["acquired_utc"]))
                ).total_seconds(),
                3,
            )
        if lock is None:
            lock_record["released_utc"] = _utc_now()
            return
        try:
            lock.release()
            lock_record["released"] = True
        except Exception as exc:  # pragma: no cover - 面向操作者的保护
            lock_record["release_error"] = repr(exc)
            print(
                f"WARNING: device lock release failed: {lock_record['release_error']}",
                file=sys.stderr,
            )
        finally:
            lock_record["released_utc"] = _utc_now()

    try:
        if args.post_acquire_delay_s > 0:
            print(
                f"持锁空等 {args.post_acquire_delay_s:.1f}s 再开设备"
                "（背对背 open/close 间隔纪律，SLM #1 假死保护）",
                flush=True,
            )
            time.sleep(float(args.post_acquire_delay_s))
        capture.capture(namespace)
    finally:
        release_lock()
        args.out.mkdir(parents=True, exist_ok=True)
        write_lock_evidence(
            args.out,
            args.wait_until_idle,
            device_wait,
            lock_record,
            float(args.post_acquire_delay_s),
        )
        (args.out / PLAN_NAME).write_text(
            json.dumps(plan_doc, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"Acquisition complete -> {args.out}")


if __name__ == "__main__":
    main()
