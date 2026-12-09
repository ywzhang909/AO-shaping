"""run8 E1/E2/E3 加帧重采编排（20261208）。

run7 判负后的重采。采集与判读本身全部委托给**冻结**的两份脚本，本编排脚本只做三件
它们做不到的事：

1. **SN 唯一枚举预校验** —— 大恒 SDK 枚举必须**恰好一台**相机，且其序列号与
   历史 SN 逐字一致，再经 ``open_device_by_sn`` 打开→关闭验证身份锚在 SN 上。
   ``cam_id`` 只是大恒驱动 ``initialize()`` 里取 ``dev_info_list[cam_id]["sn"]``
   的下标，身份依据是 SN 不是下标；枚举到多于一台或缺台时**拒绝继续**。
   禁连 169.254.32.101（worktree 侧 libs/gxipy 缺失留下的陈旧地址），枚举出该
   地址即停手。
2. **加帧 + 延长 settle 等待** —— 每探针帧数按 run7 ``blocks.csv`` 的最大
   ``frames_per_probe_required_snr6``（=37）统一取上限，于是每个参考也有 37 帧
   （≥20）；settle 等待上限由冻结的 6.0 s 延长到 15.0 s（run7 里 84/86 探针
   ``settle=timeout``，面板松弛可能真的超过 6 s），**n_stable / tol / discard
   与判据一个字不动**，绝不缩短或跳过稳定门。
3. **采集后统计** —— 每个参考的原始单帧峰值 DN 与背景分位、settle 实际值分布，
   写 ``run8_capture_stats.json``，供判读报告如实引用。

设备物理 2π 灰度不在这里读：``capture.capture`` 在 SLM 打开时调
``Santec.get_wavelength_info()[1]`` 并写进 ``config.json`` 与每条 manifest 行
（2026-12-08 加进 ``src/ao_shaping/tools/slm/transfer/capture.py`` 的向后兼容
改动，不传新参数时行为与历史逐字节一致）。

用法::

    # plan-only 预演（不碰设备）
    python scripts/slm/run8_e1e2e3_capture_20261208.py \
        --design report/shape_trials/direction_abba_20261201/direction_design.json
    # 设备预验（只枚举 + 按 SN 开关一次，不采）
    python scripts/slm/run8_e1e2e3_capture_20261208.py --preverify-only
    # 正式采集（须给全新 --out）
    python scripts/slm/run8_e1e2e3_capture_20261208.py --design <json> --out <dir> --execute
    # 采集后统计
    python scripts/slm/run8_e1e2e3_capture_20261208.py --summarise <run8 目录>
"""

from __future__ import annotations

import argparse
import csv as csv_mod
import importlib.util
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent

#: 历史台面 SN（大恒 MER-131-210U3M NIR）；不一致即停手。
EXPECTED_CAMERA_SERIAL = "FJB24112232"
#: worktree 侧 libs/gxipy 缺失留下的陈旧地址；枚举到即停手。
FORBIDDEN_CAMERA_IP = "169.254.32.101"

#: 逐探针帧数预算的来源：run7 归因的逐块 SNR 需求（方向 × 幅值 × 块 → 4 个探针）。
BLOCKS_CSV_DEFAULT = (
    "data/analysis/run7_e1_failure_attribution_20261207/blocks.csv"
)
BLOCKS_CSV_COLUMN = "frames_per_probe_required_snr6"
#: 参考探针（start / mid×N / end）帧数：最小复采规格「每个参考 ≥20 帧」。
REFERENCE_FRAMES = 20
#: ramp 探针帧数：最小复采规格未指定，取与参考同级；ramp 是校准探针，
#: 不进入任何冻结判据，这个取值**没有判据依据**，由本次编排选择。
RAMP_FRAMES = 20
#: ``--frames`` 只剩「统一基线/回落值」的含义：预算 CSV 不可用时的兜底，
#: 以及 plan 里 ``frames`` 字段的统一基线。不再用来给每个探针统一加帧。
RUN8_FRAMES = 20
#: run7 的 84/86 探针在 6.0 s 上限内 settle=timeout：延长到 15.0 s 再判。
RUN8_SETTLE_MAX_WAIT_S = 15.0

STATS_NAME = "run8_capture_stats.json"
SN_CHECK_NAME = "camera_serial_preverify.json"
FRAMES_BUDGET_NAME = "frames_budget.json"


def _load_frozen_module() -> Any:
    """按文件路径载入冻结采集脚本（与它自己加载 panel gate 的做法一致）。"""
    path = _HERE / "direction_amplitude_abba_capture_20261201.py"
    spec = importlib.util.spec_from_file_location(
        "run8_frozen_abba_capture", path
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载冻结采集脚本: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _patch_frozen_probes_compat(module)
    return module


def _patch_frozen_probes_compat(module: Any) -> None:
    """进程内兼容垫片：吸收 ``capture.probes`` 新增的第 5 个位置参数。

    背景（2026-12-08）：transfer 车道给 ``capture.capture()`` 的探针循环加了
    第 5 个位置参数 ``best_phase_grid``（仅其 workflow 注入，run8/ABBA 恒为
    None），而冻结脚本 ``make_probes`` 返回的替换工厂（``patch.object(capture,
    "probes", ...)``）只收 4 个位置参数 → ``TypeError``。这里把冻结工厂包一层
    并丢弃第 5 参：run8 的探针序列、帧数与 settle 语义不变。capture.py 调用点
    改为条件传参后本垫片整体删除。
    """
    original_make_probes = module.make_probes

    def compat_make_probes(plan: dict[str, Any]) -> Any:
        factory = original_make_probes(plan)

        def compat_probes(
            size: int,
            count: int,
            seed: int,
            periods: tuple[int, ...] = (64, 128),
            *_best_phase_grid_ignored: Any,
        ) -> Any:
            return factory(size, count, seed, periods)

        return compat_probes

    module.make_probes = compat_make_probes


FROZEN = _load_frozen_module()


# --------------------------------------------------------------------------- #
# 1) 相机 SN 唯一枚举预校验
# --------------------------------------------------------------------------- #
def enumerate_camera() -> dict[str, Any]:
    """SDK 枚举一次，返回设备清单与 SDK 就绪状态（不打开任何设备）。"""
    from ao_shaping.drivers.ccd.daheng import discovery

    found = discovery.enumerate_devices()
    devices = [dict(device) for device in (getattr(found, "devices", []) or [])]
    return {
        "sdk_ready": bool(getattr(found, "sdk_ready", False)),
        "online": bool(getattr(found, "online", False)),
        "error": getattr(found, "error", None),
        "device_count": len(devices),
        "devices": devices,
        "requested_sn": EXPECTED_CAMERA_SERIAL,
        "forbidden_ip": FORBIDDEN_CAMERA_IP,
    }


def verify_camera_serial(expected_sn: str, expected_bit_depth: int | None) -> dict[str, Any]:
    """唯一枚举 + 按 SN 打开→关 + 位深回读，确认操作的正是历史那台相机。

    枚举不唯一（0 台或多台）**拒绝继续**，绝不静默取第一个；下标 0 对应的设备
    SN 也一并核对，因为大恒 ``initialize()`` 用 ``dev_info_list[cam_id]["sn"]``
    取身份 —— 下标 0 必须是这台相机。
    """
    report = enumerate_camera()
    devices = report["devices"]
    if not report["sdk_ready"] or not report["online"]:
        report.update(unique=False, indexed_sn_match=False, sn_match=False,
                      bit_depth=None, expected_bit_depth=expected_bit_depth,
                      ok=False)
        return report

    hit = [device for device in devices if str(device.get("sn")) == expected_sn]
    forbidden = [device for device in devices if str(device.get("ip")) == FORBIDDEN_CAMERA_IP]
    unique = len(devices) == 1
    indexed_sn_match = bool(devices) and str(devices[0].get("sn")) == expected_sn
    bit_depth: int | None = None
    sn_match = False
    device = None
    try:
        if unique and indexed_sn_match:
            from ao_shaping.drivers.ccd.daheng import discovery

            manager = discovery.device_manager()
            device = manager.open_device_by_sn(expected_sn)
            sn_match = device is not None
            if sn_match:
                try:
                    bit_depth = int(device.get_bit_depth())
                except Exception as exc:  # 位深读不到不是致命问题，如实记 None
                    print(f"WARNING: 位深回读失败（如实记 None）: {exc!r}", file=sys.stderr)
    finally:
        if device is not None:
            try:
                device.close_device()
            except Exception as exc:  # 预校验句柄关闭失败只记录，不掩盖结果
                print(f"WARNING: 预校验相机关闭失败: {exc!r}", file=sys.stderr)

    report.update(
        unique=unique,
        indexed_sn_match=indexed_sn_match,
        sn_match=sn_match,
        sn_hits=len(hit),
        forbidden_ip_present=bool(forbidden),
        bit_depth=bit_depth,
        expected_bit_depth=expected_bit_depth,
        ok=bool(unique and indexed_sn_match and sn_match and not forbidden),
    )
    return report


def preverify_camera(
    out_dir: Path | None,
    expected_bit_depth: int | None,
    serial: str = EXPECTED_CAMERA_SERIAL,
) -> dict[str, Any]:
    """跑一次 SN 预校验；``out_dir`` 非空时落 ``camera_serial_preverify.json``。"""
    report = verify_camera_serial(serial, expected_bit_depth)
    document = {
        "schema": "run8/camera-serial-preverify/1",
        "generated_at_utc": _utc_now(),
        "checked_at_utc": _utc_now(),
        "check": report,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / SN_CHECK_NAME).write_text(
            json.dumps(document, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    return report


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


# --------------------------------------------------------------------------- #
# 2) 计划与执行
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """先借冻结脚本的 parser（所有采集参数与它同源），再叠 run8 的编排开关。

    两边都用 ``parse_known_args``：run8 的 ``--sn/--frames/--preverify-only/
    --summarise`` 冻结 parser 不认识，反过来也一样。
    """
    base, _unknown = FROZEN.build_parser().parse_known_args(argv)
    extra = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra.add_argument("--sn", default=EXPECTED_CAMERA_SERIAL, help="期望的相机序列号")
    extra.add_argument("--settle-max-wait-s", type=float,
                       default=RUN8_SETTLE_MAX_WAIT_S)
    extra.add_argument("--frames", type=int, default=RUN8_FRAMES,
                       help="统一基线帧数：逐探针预算 CSV 不可用时的兜底值")
    extra.add_argument("--blocks-budget-csv", type=Path,
                       default=Path(BLOCKS_CSV_DEFAULT),
                       help="逐块帧数预算来源（run7 blocks.csv）")
    extra.add_argument("--preverify-only", action="store_true",
                       help="只做 SN 唯一枚举预校验，不采")
    extra.add_argument("--summarise", type=Path, default=None, metavar="RUN_DIR",
                       help="对已完成的采集目录出统计，不碰设备")
    extra_args, _extra_unknown = extra.parse_known_args(argv)
    merged = argparse.Namespace(**vars(base))
    merged.camera_sn = extra_args.sn
    merged.settle_max_wait_s = float(extra_args.settle_max_wait_s)
    merged.frames = int(extra_args.frames)
    merged.blocks_budget_csv = Path(extra_args.blocks_budget_csv)
    merged.preverify_only = bool(extra_args.preverify_only)
    merged.summarise = extra_args.summarise
    return merged


def _exposure_lock_value(raw: object) -> float | str:
    """run8 的曝光锁定写进计划：缺省按规格锁 0.08 ms；``auto`` 原样透传。"""
    if raw is None:
        return 0.08
    if isinstance(raw, str):
        return raw
    return float(raw)


def read_cell_budget(csv_path: Path) -> dict[tuple[str, float, int], int]:
    """读 run7 ``blocks.csv``，返回 ``(方向, 幅值, 块) → 每探针帧数``。

    幅值按 CSV 的 ``amp_rad`` 列（0.03/0.06/0.09，与计划的 ``amp`` 同一口径）；
    匹配用容差比较，避免浮点写法差异把块错配到别的探针。
    """
    if not csv_path.is_file():
        raise SystemExit(f"帧数预算来源不存在: {csv_path}")
    budget: dict[tuple[str, float, int], int] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv_mod.DictReader(handle):
            key = (
                str(row["direction"]).strip(),
                float(row["amp_rad"]),
                int(row["block"]),
            )
            budget[key] = int(float(row[BLOCKS_CSV_COLUMN]))
    if not budget:
        raise SystemExit(f"帧数预算 CSV 为空或没有数据行: {csv_path}")
    return budget


def cell_matches(name: str, amp: float, block: int, budget) -> int:
    """按计划单元找预算值；找不到就**停手**，不回落成统一帧数。"""
    for (cell_name, cell_amp, cell_block), value in budget.items():
        if (
            cell_name == name
            and int(cell_block) == int(block)
            and abs(float(cell_amp) - float(amp)) <= 1e-9
        ):
            return int(value)
    raise SystemExit(
        f"帧数预算缺少 (方向, 幅值, 块) = ({name}, {amp}, {block})；"
        f"{BLOCKS_CSV_COLUMN} 里查不到这一格，拒绝用统一帧数兜底"
    )


def resolve_frame_budget(
    base_plan: dict[str, Any], csv_path: Path, baseline_frames: int
) -> tuple[dict[str, int], dict[str, Any]]:
    """把逐块需求换算成冻结计划认得的 ``label → 帧数``。

    参考探针一律 :data:`REFERENCE_FRAMES`；ramp 探针一律 :data:`RAMP_FRAMES`；
    主体探针按 (方向, 幅值, 块) 取该块的 ``frames_per_probe_required_snr6``，
    同一块的 4 个 ABBA 探针（+ - - +）共用同一个数。
    """
    budget = read_cell_budget(csv_path)
    by_label: dict[str, int] = {}
    for item in base_plan["items"]:
        kind = str(item["kind"])
        if kind == "direction":
            frames = cell_matches(
                str(item["name"]), float(item["amp"]), int(item["block"]), budget
            )
        elif kind == "reference":
            frames = REFERENCE_FRAMES
        else:  # ramp（校准探针，无判据依据，见 RAMP_FRAMES 的注释）
            frames = RAMP_FRAMES
        by_label[str(item["label"])] = frames

    source = {
        "schema": "run8/frame-budget/1",
        "csv": str(csv_path),
        "csv_column": BLOCKS_CSV_COLUMN,
        "key": "direction × amp_rad × block → 该块 ABBA 的 4 个探针共用",
        "cell_frames": {
            f"{name}::amp{amp:.3f}::block{block}": value
            for (name, amp, block), value in sorted(
                budget.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])
            )
        },
        "reference_frames": REFERENCE_FRAMES,
        "reference_frames_rationale": "最小复采规格：每个参考（start/mid×N/end）≥20 帧",
        "ramp_frames": RAMP_FRAMES,
        "ramp_frames_rationale": (
            "最小规格未指定 ramp 帧数；ramp 是校准探针，不进入任何冻结判据；"
            "取与参考同级的 20 帧，由本次编排选择，无判据依据"
        ),
        "uniform_baseline_frames": baseline_frames,
        "note": (
            "按预算下限采，采完仍 fail 的块如实报 fail，不自行上调帧数；"
            "块内共模噪声使 SNR 有 3.32× 下限，不得宣称必然过 diff_snr≥6"
        ),
    }
    return by_label, source


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """用冻结脚本的计划函数生成 run8 计划（回文、块间交错参考、块内 4 位顺序全沿用）。"""
    doc = FROZEN.load_design(args.design)
    directions = FROZEN.choose_directions(doc, [str(name) for name in args.names])
    amps = [float(amp) for amp in args.amps]

    def _plan(**extra: Any) -> dict[str, Any]:
        return FROZEN.build_probe_plan(
            doc,
            directions,
            amps,
            blocks=int(args.blocks),
            references=int(args.references),
            frames=int(args.frames),
            seed=int(args.seed),
            **extra,
        )

    # 先无预算建一次，只为枚举探针标签（同 seed 同参数 → 标签序列完全一致）；
    # 再把逐块预算灌回去，并核对两次计划的标签序列确实一致。
    base = _plan()
    baseline_labels = [str(item["label"]) for item in base["items"]]
    budget_path = Path(str(getattr(args, "blocks_budget_csv", BLOCKS_CSV_DEFAULT)))
    frame_budget: dict[str, int] | None = None
    budget_source: dict[str, Any] | None = None
    if budget_path.is_file():
        frame_budget, budget_source = resolve_frame_budget(
            base, budget_path, int(args.frames)
        )
        plan = _plan(
            frames_by_label=frame_budget,
            frames_budget_source=budget_source,
        )
        got_labels = [str(item["label"]) for item in plan["items"]]
        if got_labels != baseline_labels:
            raise SystemExit(
                "帧数预算只应改帧数、不改探针顺序；标签序列发生了变化，停手"
            )
    else:
        plan = base
        print(f"WARNING: 帧数预算 CSV 不存在（{budget_path}），回落统一 {args.frames} 帧",
              file=sys.stderr)
    plan["design_path"] = str(args.design)
    plan["generated_at_utc"] = _utc_now()
    plan["panel_gate"] = {
        "enabled": True,
        "script": FROZEN.PANEL_GATE_SCRIPT,
        "baseline_addressing_fingerprint": FROZEN.PANEL_GATE_BASELINE,
        "readouts": 2,
        "abort_on_failure": True,
    }
    plan["run8"] = {
        "schema": "run8_e1e2e3/1",
        "supersedes": "data/capture/run7_e1_20261207T015906Z",
        "blocks_csv": "data/analysis/run7_e1_failure_attribution_20261207/blocks.csv",
        "frames_per_probe": int(args.frames),
        "frames_uniform_baseline": int(args.frames),
        "frames_rationale": (
            f"逐探针帧数取自 {BLOCKS_CSV_DEFAULT}::{BLOCKS_CSV_COLUMN}（按 方向×幅值×块 "
            f"映射到 ABBA 的 4 个探针，同块共用）；参考探针一律 {REFERENCE_FRAMES} 帧；"
            f"ramp 探针取 {RAMP_FRAMES} 帧（最小规格未指定、由本次编排选择，无判据依据）"
        ),
        "frames_budget_source": (
            plan.get("frames_budget_source")
            if isinstance(plan.get("frames_budget_source"), dict)
            else {
                "csv": BLOCKS_CSV_DEFAULT,
                "csv_column": BLOCKS_CSV_COLUMN,
            }
        ),
        "frames_budget_file": FRAMES_BUDGET_NAME,
        "snr_note": (
            "帧数按 run7 实测噪声外推的 snr6 需求取上限；报告须如实标注块内共模噪声"
            " 使 SNR 有 3.32× 下限，不得宣称必然过 diff_snr≥6"
        ),
        "exposure_lock_ms": _exposure_lock_value(
            getattr(args, "exposure_lock_ms", None)
        ),
        "settle_gate": {
            "n_stable": int(getattr(args, "settle_n_stable", FROZEN.capture.SETTLE_N_STABLE)),
            "tol": float(getattr(args, "settle_tol", FROZEN.capture.SETTLE_TOL)),
            "discard": int(getattr(args, "settle_discard", FROZEN.capture.SETTLE_DISCARD)),
            "max_wait_s": float(args.settle_max_wait_s),
            "min_wait_s": 0.3,
            "extended_from_s": FROZEN.capture.SETTLE_MAX_WAIT_S,
            "reason": "run7 84/86 探针 settle=timeout@6.0s；只延长等待上限，判据不变",
        },
        "camera": {
            "expected_sn": EXPECTED_CAMERA_SERIAL,
            "forbidden_ip": FORBIDDEN_CAMERA_IP,
            "identity_basis": "SN（cam_id 只是大恒枚举下标，不作身份依据）",
        },
    }
    return plan


def print_budget(plan: dict[str, Any], args: argparse.Namespace) -> None:
    """打印 run8 预算摘要（plan-only 与 execute 共用）。"""
    counts = plan["counts"]
    states = int(counts["states"])
    total_frames = int(counts["frames"])
    references = [item for item in plan["items"] if item["kind"] == "reference"]
    per_state = [int(item["frames"]) for item in plan["items"] if "frames" in item]
    if per_state:
        distinct = sorted(set(per_state))
        print(
            f"states={states} frames_per_state min={min(per_state)} "
            f"max={max(per_state)} distinct={distinct} total_frames={total_frames} "
            f"(统一基线 {int(args.frames)} 帧/探针)"
        )
    else:
        print(
            f"states={states} frames_per_state={int(args.frames)} "
            f"total_frames={total_frames}"
        )
    print(
        f"directions={[str(item['name']) for item in plan['directions']]} "
        f"amps={list(plan['amps'])} blocks={plan['blocks']} "
        f"references={len(references)} frames_per_reference="
        f"{[int(item['frames']) for item in references if 'frames' in item] or int(args.frames)}"
    )
    print(f"cell_order={plan['cell_order']}")
    settle = plan["run8"]["settle_gate"]
    print(
        "settle_gate=n_stable={n_stable} tol={tol} discard={discard} "
        "min_wait_s={min_wait_s} max_wait_s={max_wait_s} (冻结上限 {extended_from_s} s)"
        .format(**settle)
    )
    print(f"exposure_lock_ms={plan['run8']['exposure_lock_ms']} 暗场: 本脚本不采，见报告")
    source = plan.get("frames_budget_source")
    if isinstance(source, dict):
        cells = source.get("cell_frames") or {}
        print(
            f"frames_budget source={source.get('csv')}::{source.get('csv_column')} "
            f"cells={len(cells)} reference_frames={source.get('reference_frames')} "
            f"ramp_frames={source.get('ramp_frames')}"
        )
        print(f"frames_budget cell_frames={dict(sorted(cells.items()))}")


# --------------------------------------------------------------------------- #
# 3) 采集后统计：每参考原始单帧峰值 DN 与背景分位 + settle 实际值
# --------------------------------------------------------------------------- #
def _reference_frame_stats(run_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    """读一个参考探针的 ``raw_frames``，给每帧峰值 DN 与背景分位。"""
    path = run_dir / str(row["file"])
    if not path.is_file():
        return {"file": str(row["file"]), "error": "npz 缺失"}
    with np.load(path) as state:
        raw = np.asarray(state["raw_frames"])
    if raw.ndim != 3:
        return {"file": str(row["file"]), "error": f"raw_frames 维数 {raw.ndim}"}
    peaks = [float(frame.max()) for frame in raw]
    backgrounds = [float(np.percentile(frame, 10)) for frame in raw]
    return {
        "file": str(row["file"]),
        "n_frames": int(raw.shape[0]),
        "per_frame_peak_dn": peaks,
        "per_frame_background_p10_dn": backgrounds,
        "peak_dn_first": peaks[0],
        "peak_dn_last": peaks[-1],
        "peak_dn_median": float(statistics.median(peaks)),
        "peak_dn_min": min(peaks),
        "peak_dn_max": max(peaks),
        "peak_dn_span": max(peaks) - min(peaks),
        "background_p10_median_dn": float(statistics.median(backgrounds)),
        "bit_depth": row.get("bit_depth"),
        "manifest_peak": row.get("peak"),
        "manifest_exposure_ms": row.get("exposure_ms"),
    }


def capture_stats(run_dir: Path) -> dict[str, Any]:
    """读 manifest 与参考 npz，出 run8 的采集统计（设备无关，纯离线）。"""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"找不到 manifest: {manifest_path}")
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = {}
    config_path = run_dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))

    two_pi = config.get("slm_physical_two_pi_gray")
    if two_pi is None:
        for row in rows:
            if row.get("slm_physical_two_pi_gray") is not None:
                two_pi = row["slm_physical_two_pi_gray"]
                break

    settled = [
        float(row["settle"]["waited_s"])
        for row in rows
        if isinstance(row.get("settle"), dict) and row["settle"].get("settled")
    ]
    timed_out = [
        float(row["settle"]["waited_s"])
        for row in rows
        if isinstance(row.get("settle"), dict) and not row["settle"].get("settled")
    ]
    settle_summary = {
        "n_rows": len(rows),
        "n_settled": len(settled),
        "n_timeout": len(timed_out),
        "waited_s_settled_max": max(settled) if settled else None,
        "waited_s_settled_median": (
            float(statistics.median(settled)) if settled else None
        ),
        "timeout_waited_s_max": max(timed_out) if timed_out else None,
        "timeout_reasons": sorted(
            {
                str(row["settle"].get("reason"))
                for row in rows
                if isinstance(row.get("settle"), dict)
                and not row["settle"].get("settled")
            }
        ),
    }

    references = [
        row for row in rows if str(row.get("label", "")).startswith("reference")
    ]
    reference_stats = [
        {"label": str(row["label"]), **_reference_frame_stats(run_dir, row)}
        for row in references
    ]

    # 逐探针帧数是 run8 的关键证据：manifest 行里的 ``frames`` 是本探针实际采集数，
    # config 的 ``frames`` 只是统一基线。分布与总额一起落进统计，供审计比对预算。
    def _row_frames_n(row: dict[str, Any]) -> int | None:
        """一行 manifest 的实际帧数：``frames_n`` 字段，老数据回落到时钟列表长度。"""
        value = row.get("frames_n")
        if value is None:
            clocks = row.get("frames")
            value = len(clocks) if isinstance(clocks, list) else None
        return int(value) if value is not None else None

    actual_frames = [
        value
        for value in (_row_frames_n(row) for row in rows)
        if value is not None
    ]
    distribution: dict[str, int] = {}
    for value in actual_frames:
        key = str(value)
        distribution[key] = distribution.get(key, 0) + 1
    reference_actual = [
        value
        for value in (_row_frames_n(row) for row in references)
        if value is not None
    ]

    return {
        "schema": "run8_e1e2e3/capture-stats/1",
        "generated_at_utc": _utc_now(),
        "run_dir": str(run_dir),
        "n_probes": len(rows),
        "n_references": len(references),
        "frames_per_probe": config.get("frames"),
        "frames_uniform_baseline": config.get("frames"),
        "frames_by_label_config": config.get("frames_by_label"),
        "frames_actual": {
            "total": sum(actual_frames),
            "min": min(actual_frames) if actual_frames else None,
            "max": max(actual_frames) if actual_frames else None,
            "distribution_frames_to_probes": dict(sorted(distribution.items())),
            "references_min": min(reference_actual) if reference_actual else None,
            "references_max": max(reference_actual) if reference_actual else None,
        },
        "exposure_lock_ms": config.get("exposure_lock_ms"),
        "exposure_ms_config": config.get("exposure_ms"),
        "bit_depth_config": config.get("bit_depth"),
        "slm_physical_two_pi_gray": two_pi,
        "slm_wavelength_nm": config.get("slm_wavelength_nm"),
        "settle_gate_config": config.get("settle_gate"),
        "settle_summary": settle_summary,
        "references": reference_stats,
    }


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.summarise is not None:
        run_dir = args.summarise.resolve()
        if not run_dir.is_dir():
            print(f"REFUSE: --summarise 目录不存在: {run_dir}", file=sys.stderr)
            return 2
        document = capture_stats(run_dir)
        (run_dir / STATS_NAME).write_text(
            json.dumps(document, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(
            f"n_probes={document['n_probes']} n_references={document['n_references']} "
            f"frames_per_probe={document['frames_per_probe']} "
            f"exposure_lock_ms={document['exposure_lock_ms']} "
            f"two_pi_gray={document['slm_physical_two_pi_gray']} "
            f"settled={document['settle_summary']['n_settled']}/"
            f"{document['settle_summary']['n_rows']} "
            f"-> {run_dir / STATS_NAME}"
        )
        return 0

    if args.design is None:
        print("REFUSE: 需要 --design（或 --preverify-only / --summarise）", file=sys.stderr)
        return 2

    plan = build_plan(args)
    FROZEN.validate_counts(plan, int(args.frames))
    print_budget(plan, args)

    serial = str(getattr(args, "camera_sn", EXPECTED_CAMERA_SERIAL) or EXPECTED_CAMERA_SERIAL)
    plan_json = json.dumps(plan, indent=2, ensure_ascii=False, default=str)

    # ---- plan-only（既不 execute 也不 preverify-only）: 写计划后返回 ----
    if not args.execute and not args.preverify_only:
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / FROZEN.PLAN_NAME).write_text(plan_json, encoding="utf-8")
        print(f"Resolved --out: {args.out}（plan-only；--execute 需要全新目录）")
        return 0

    # ---- preverify-only: 只枚举 + 按 SN 开关一次，不采 ----
    if args.preverify_only:
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / FROZEN.PLAN_NAME).write_text(plan_json, encoding="utf-8")
        check = preverify_camera(
            args.out, expected_bit_depth=int(args.bit_depth), serial=serial
        )
        print(
            "camera_sn_preverify: ok={ok} device_count={device_count} "
            "unique={unique} indexed_sn_match={indexed_sn_match} sn_match={sn_match} "
            "bit_depth={bit_depth} requested={requested_sn} forbidden_ip_present="
            "{forbidden_ip_present}".format(**check)
        )
        if not check["ok"]:
            print(
                "停手：相机身份未确认（枚举不唯一 / SN 与历史不一致 / 撞到禁用地址）。"
                "请先人工确认台面相机，再重跑。",
                file=sys.stderr,
            )
            return 3
        return 0

    # ---- execute: out 必须不存在（capture.capture 以 exist_ok=False 自建）----
    if args.out is None:
        print("REFUSE: --execute 需要 --out", file=sys.stderr)
        return 2
    if args.out.exists():
        print(
            f"REFUSE: --out 已存在（须全新目录，capture 以 exist_ok=False 自建）: {args.out}",
            file=sys.stderr,
        )
        return 2

    # 采集前 SN 唯一枚举预校验：**不**写 args.out（否则 capture 的 exist_ok=False 会失败），
    # 先在内存持有，待采集/门禁建好目录后再落盘。
    check = verify_camera_serial(serial, int(args.bit_depth))
    preverify_document = {
        "schema": "run8/camera-serial-preverify/1",
        "generated_at_utc": _utc_now(),
        "checked_at_utc": _utc_now(),
        "check": check,
    }
    if not check["ok"]:
        fail_dir = args.out.parent / f"{args.out.name}_preverify"
        fail_dir.mkdir(parents=True, exist_ok=True)
        (fail_dir / SN_CHECK_NAME).write_text(
            json.dumps(preverify_document, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(
            f"REFUSE: SN 预校验未通过，不打开任何设备: "
            f"device_count={check['device_count']} unique={check['unique']} "
            f"indexed_sn_match={check['indexed_sn_match']} sn_match={check['sn_match']} "
            f"forbidden_ip_present={check['forbidden_ip_present']} -> 证据 {fail_dir}",
            file=sys.stderr,
        )
        return 3

    outside = plan["outside_range_amps"]
    if outside and not args.allow_out_of_range:
        print(
            f"REFUSE: 幅值 {outside} 超出设计 amp_bounds_rad={plan['amp_bounds_rad']}；"
            "--allow-out-of-range 才放行",
            file=sys.stderr,
        )
        return 2

    print(
        "dark field: 本脚本不采暗场；能量段若无同曝光暗场则 available=false，"
        "不套历史值"
    )
    status = FROZEN.iterate_plan(plan, args)

    # 采集（或门禁失败）后目录可能已由 iterate_plan/capture 建立：此时把 SN
    # 预校验证据写进运行目录，并在采集完整时出采集统计。
    if args.out.is_dir():
        (args.out / SN_CHECK_NAME).write_text(
            json.dumps(preverify_document, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        if (args.out / ".capture_done").is_file():
            document = capture_stats(args.out)
            (args.out / STATS_NAME).write_text(
                json.dumps(document, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            print(f"采集统计 -> {args.out / STATS_NAME}")
        budget_document = plan.get("frames_budget_source")
        if isinstance(budget_document, dict):
            # 逐探针帧数与它的出处单独落一份，审计不必回查 config.json 的
            # frames_by_label（那里键是探针标签，这里是 (方向, 幅值, 块) 原始格）。
            (args.out / FRAMES_BUDGET_NAME).write_text(
                json.dumps(
                    {
                        **budget_document,
                        "frames_by_label": plan.get("frames_by_label"),
                        "counts": dict(plan["counts"]),
                    },
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
                encoding="utf-8",
            )
            print(f"帧数预算 -> {args.out / FRAMES_BUDGET_NAME}")
    return status


if __name__ == "__main__":
    sys.exit(main())