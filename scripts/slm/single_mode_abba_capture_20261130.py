# -*- coding: utf-8 -*-
"""B-1 单模响应标定采集：±Z5..Z11 @ amp，ABBA 紧邻交替 × 重复 × 多帧。

用途（2026-11-30）：`response_ratio`（A7）的判据要求「± 两相位紧邻交替、每相位多帧、
ABBA 重复 6 次」；归档 ladder（`issue234_*_screen_20261107`）是「3 帧 × 2 pass、非 ABBA」，
实测差分被幅度无关项主导，无法标定响应比。本脚本按
`docs/dev/closed_loop_offline_analysis_20261128.md` §7 B-1 规格采集一份新数据。

实现沿用 `scripts/slm/direction_holdout_capture_20261119.py` 的做法：不重写硬件流程，
只 patch `capture.probes` 交出 ABBA 探针序列，其余（曝光阶梯、manifest、落盘、
安全关断）全部交给生产 `ao_shaping.tools.slm.transfer.capture`。

探针序列
--------
1. 标定段：``reference_start`` + 带符号 ``ramp_*``（来自 ``capture.probes``）+
   ``reference_end``，与既有数据集布局一致。
2. 标定行之后，按 ``repeat → mode → block(+,-,-,+)`` 展开：
   ``p{repeat:02d}_Z{mode}_{sign}{amp:.2f}``，``split=--split``（默认 ``test``），
   每探针 ``--frames`` 帧。同一次采集里 sign 重复出现（ABBA），因此设备会话内漂移
   可以在离线配对时按 ``(+ - - +)`` 回文抵消，不需要重复 open/close SLM。

``--split train`` 用于产出带 train 划分的 7 模单模采集，供
``refit_transfer_forward.py`` 在 ``split == "train"`` 掩码上重估经验响应矩阵 `R`
（2026-12-03：B-1 原采集全部为 ``test``，无 train 行，重拟合因此阻塞）。

默认只打印计划（plan-only），不接触任何硬件；``--execute`` 才打开 SLM/CCD，
并在整个采集期间持有 `device_mutex` 锁（``--wait-until-idle`` 默认 120 s）。

用法::

    python scripts/slm/single_mode_abba_capture_20261130.py --out data/debug/slm_transfer/b1_single_mode_20261130
    python scripts/slm/single_mode_abba_capture_20261130.py --out <dir> --execute
    python scripts/slm/single_mode_abba_capture_20261130.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ao_shaping.tools.slm.transfer import capture
from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

LOCK_EVIDENCE_NAME = "device_lock.json"
PLAN_NAME = "probe_plan.json"

DEFAULT_MODES: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11)
DEFAULT_AMP_RAD = 0.10
DEFAULT_REPEATS = 6
DEFAULT_FRAMES = 5
# ABBA：同一次采集内 + - - + 紧邻交替，配对时按回文抵消线性漂移。
SIGN_PATTERN: tuple[int, ...] = (1, -1, -1, 1)


def _utc_now() -> str:
    """返回微秒精度的 UTC 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def build_plan(
    modes: tuple[int, ...],
    amp: float,
    repeats: int,
    split: str = "test",
) -> list[tuple[str, str, int, float]]:
    """展开 ABBA 探针计划：``(label, split, mode, signed_amp)``。

    ``split`` 默认 ``"test"`` 以保持既有数据集布局；``"train"`` 供重拟合采集。
    """
    plan: list[tuple[str, str, int, float]] = []
    for repeat in range(1, repeats + 1):
        for mode in modes:
            for sign in SIGN_PATTERN:
                label = f"p{repeat:02d}_Z{mode}_{'+' if sign > 0 else '-'}{amp:.2f}"
                plan.append((label, split, int(mode), sign * float(amp)))
    return plan


def make_probes(plan: list[tuple[str, str, int, float]], seed: int):
    """返回替换 ``capture.probes`` 的探针生成器工厂。

    标定段与 ``direction_holdout_capture_20261119.make_probes`` 逐字一致：取
    ``capture.probes(size, 0, seed, periods)[:-1]``（即 ``reference_start`` 加
    带符号 ramp），末尾再补一条零相位 ``reference_end``。
    """
    original = capture.probes

    def probes(size: int, count: int, seed_arg: int, periods=(64, 128)):
        del count  # 计划由 plan 决定，count 只影响默认生成器
        yield from list(original(size, 0, seed_arg, periods))[:-1]
        for label, split, mode, amp in plan:
            phase = generate_zernike_phase({int(mode): float(amp)}, (size, size))
            phase = np.nan_to_num(np.asarray(phase, dtype=np.float32), nan=0.0)
            yield label, split, phase
        yield "reference_end", "calibration", np.zeros((size, size), np.float32)

    return probes


def build_plan_doc(
    args: argparse.Namespace,
    plan: list[tuple[str, str, int, float]],
) -> dict:
    """组装写入 ``probe_plan.json`` 的计划文档。"""
    per_block = len(SIGN_PATTERN) if plan else 0
    return {
        "schema": "single_mode_abba_capture_20261130/1",
        "split": str(args.split),
        "grid": args.grid,
        "modes": [int(m) for m in args.modes],
        "amp_rad": float(args.amp),
        "frames": args.frames,
        "repeats": int(args.repeats),
        "sign_pattern": list(SIGN_PATTERN),
        "blocks_per_mode_per_repeat": per_block,
        "n_probes": len(plan),
        "n_frames": len(plan) * int(args.frames),
        "seed": args.seed,
        "plan": [
            {"label": label, "split": split, "mode": int(mode), "amp_rad": float(amp)}
            for label, split, mode, amp in plan
        ],
    }


def write_lock_evidence(
    out: Path,
    wait_until_idle_s: float,
    device_wait: dict[str, object],
    lock_record: dict[str, object],
) -> Path | None:
    """把设备锁的等待/获取/释放证据写到 ``config.json`` 旁边。

    ``capture.capture`` 独占 ``config.json``（``exist_ok=False``），所以证据单独
    成文件，绝不改动 capture 的配置。尽力而为：目录不可写只告警，不抛出。
    """
    doc = {
        "schema": "single_mode_abba_capture_20261130/device_lock/1",
        "wait_until_idle_s": wait_until_idle_s,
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
    """合成自检：计划顺序/数量、label 可被离线分析解析。"""
    import re

    label_re = re.compile(r"^p(\d+)_Z(\d+)_([+-])(\d+(?:\.\d+)?)$")
    plan = build_plan((5, 6), 0.10, 2)
    assert len(plan) == 2 * 2 * len(SIGN_PATTERN), len(plan)
    # 每个 (repeat, mode) 内必须是 + - - + 紧邻
    signs = [amp for label, _split, mode, amp in plan if mode == 5]
    assert signs[:4] == [0.1, -0.1, -0.1, 0.1], signs[:4]
    for label, split, mode, amp in plan:
        match = label_re.match(label)
        assert match is not None, label
        assert int(match.group(1)) >= 1
        assert int(match.group(2)) == int(mode)
        assert abs(float(match.group(4)) - 0.10) < 1e-12
        assert (match.group(3) == "+") == (amp > 0)
        assert split == "test"  # 默认仍为 test，保持历史布局

    # train 划分：7 模全覆盖，split 全为 train，标签与数量不变。
    train_plan = build_plan((5, 6, 7, 8, 9, 10, 11), 0.10, 2, split="train")
    assert len(train_plan) == 7 * 2 * len(SIGN_PATTERN), len(train_plan)
    assert all(s == "train" for _l, s, _m, _a in train_plan)
    assert {m for _l, _s, m, _a in train_plan} == set(range(5, 12))
    train_doc = build_plan_doc(
        SimpleNamespace(
            grid=128, modes=(5, 6, 7, 8, 9, 10, 11), amp=0.1, frames=5,
            repeats=2, seed=0, split="train",
        ),
        train_plan,
    )
    assert train_doc["split"] == "train" and train_doc["n_probes"] == 56

    # 探针生成器在无硬件时也可展开：用假 capture.probes 只查数量与顺序。
    doc = build_plan_doc(
        SimpleNamespace(
            grid=128, modes=(5, 6), amp=0.1, frames=5, repeats=2, seed=0, split="test"
        ),
        plan,
    )
    assert doc["n_probes"] == 16 and doc["n_frames"] == 80
    assert doc["blocks_per_mode_per_repeat"] == 4

    # plan-only 渲染不触设备（make_probes 只 import 生产 capture 的默认序列）
    calls: list[tuple[str, str, int, float]] = []

    def fake_probes(plan_arg: list[tuple[str, str, int, float]]):
        gen = make_probes(plan_arg, 0)
        out = []
        for index, (label, split, grid) in enumerate(gen(8, 0, 0, (64, 128))):
            out.append((label, split, grid.shape))
            if index > 40:
                break
        return out

    rows = fake_probes(plan)
    assert rows[0][0] == "reference_start"
    assert rows[-1][0] == "reference_end"
    assert [label for label, _split, _shape in rows if label.startswith("p")] == [
        label for label, _split, _mode, _amp in plan
    ]
    assert all(shape == (8, 8) for _label, _split, shape in rows)
    calls.clear()
    print("self-test: all checks passed")
    return 0


def main() -> None:
    """CLI 入口：默认 plan-only，``--execute`` 才打开硬件。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="采集输出目录（--execute 时须不存在）")
    parser.add_argument(
        "--modes", type=int, nargs="+", default=list(DEFAULT_MODES), metavar="N"
    )
    parser.add_argument("--amp", type=float, default=DEFAULT_AMP_RAD, metavar="RAD")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument(
        "--split",
        choices=("test", "train", "validation"),
        default="test",
        help="ABBA 探针写入 manifest 的 split；默认 test 保持原布局，train 供重拟合采集。",
    )
    parser.add_argument("--seed", type=int, default=102319)
    parser.add_argument(
        "--bit-depth",
        type=int,
        default=12,
        choices=(8, 12, 16),
        metavar="BITS",
        help="下发给相机的位深（经 capture 回读校验）。默认 12（Mono12 纪律）。",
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
            "随后在整个采集期间持有 device_mutex 锁（默认 120）。0 = 关闭等待与加锁。"
        ),
    )
    parser.add_argument(
        "--exposure-ms",
        type=float,
        default=None,
        metavar="MS",
        help="交给 capture 的起始曝光（ms）；省略则用相机记住的有效曝光。",
    )
    parser.add_argument("--exposure-max-steps", type=int, default=2)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(self_test())

    if not math.isfinite(args.wait_until_idle) or args.wait_until_idle < 0:
        parser.error("--wait-until-idle 必须是非负有限数")
    if args.amp <= 0:
        parser.error("--amp 必须为正数（符号由计划自动展开为 ±）")
    if args.frames < 1 or args.repeats < 1:
        parser.error("--frames / --repeats 必须 >= 1")
    if args.out is None:
        parser.error("--out 必填")

    modes = tuple(int(m) for m in args.modes)
    plan = build_plan(modes, args.amp, args.repeats, split=args.split)
    plan_doc = build_plan_doc(args, plan)

    if not args.execute:
        by_mode: dict[int, list[float]] = {}
        for _label, _split, mode, amp in plan:
            by_mode.setdefault(mode, []).append(amp)
        print(f"modes={modes} amp=±{args.amp:g} rad repeats={args.repeats} frames={args.frames}")
        print(f"probes={len(plan)} frames={len(plan) * args.frames} (+ 标定段 5 探针)")
        for mode, amps in sorted(by_mode.items()):
            signs = "".join("+" if a > 0 else "-" for a in amps)
            print(f"  Z{mode:<3d} {len(amps):3d} blocks  {signs}")
        print(f"Resolved --out: {args.out}")
        print(
            f"Device lock: --wait-until-idle {args.wait_until_idle:g}s "
            "(0 disables the wait and the lock)."
        )
        print("NOTE: --execute requires a fresh --out directory (capture uses exist_ok=False).")
        return

    # capture() 自己创建 args.out（exist_ok=False），此处不得预先建目录。
    namespace = SimpleNamespace(
        out=args.out,
        execute=True,
        camera=args.camera,
        cam_id=args.cam_id,
        bit_depth=args.bit_depth,
        slm_number=args.slm_number,
        grid=args.grid,
        ramp_periods=(64, 128),
        count=0,
        frames=args.frames,
        seed=args.seed,
        exposure_max_steps=args.exposure_max_steps,
        exposure_ms=args.exposure_ms,
        save_dataset=True,
        device=None,
        checkpoint=None,
    )

    # ---- 延迟导入设备驱动（这是唯一导入驱动的处） --------------------------- #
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
        # wait_until_idle 在把我们清场后会把已拿到的锁交回来；否则自己取共享锁。
        if verdict.lock is not None:
            lock = verdict.lock
        else:
            lock = DeviceLock.default()
            if not lock.acquire(timeout=0.0):
                raise SystemExit(
                    "device lock could not be acquired right after the idle wait; "
                    "another session took it — rerun (or wait for it to finish)"
                )

    lock_record: dict[str, object] = {
        "path": str(lock.path) if lock is not None else None,
        "held": lock.is_locked() if lock is not None else False,
        "acquired_utc": _utc_now() if lock is not None else None,
        "held_s": None,
        "released": None,
        "released_utc": None,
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
        with patch.object(capture, "probes", make_probes(plan, args.seed)):
            capture.capture(namespace)
    finally:
        release_lock()
        args.out.mkdir(parents=True, exist_ok=True)
        write_lock_evidence(args.out, args.wait_until_idle, device_wait, lock_record)
    (args.out / PLAN_NAME).write_text(
        json.dumps(plan_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Acquisition complete -> {args.out}")


if __name__ == "__main__":
    main()
