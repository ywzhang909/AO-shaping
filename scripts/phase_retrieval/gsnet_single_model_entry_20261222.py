# -*- coding: utf-8 -*-
"""FourierGSNet 下一轮单模型上机入口：离线准备、前置门禁与免设备自检。

本入口只把已落盘的冻结证据整理成可审计的下一轮上机输入，不替代任何采集程序，
也不在本轮执行采集。它不导入 SLM/相机驱动、不枚举设备、不申请采集锁。

子命令
------
``prepare``
    离线读取真实 transfer 整形终稿相位盘与 FourierGSNet 冻结代理相位盘，写出
    相位盘清单与配置到 ``data/debug/gsnet_single_model_entry_20261222/``。
    ``--probe-mode single|multi`` 与 ``--probe zern|rand_lp|rand_hp`` 只在此子命令
    生效并写入配置；两种模式都采用 A-B-B-A 对称顺序，帧名带块序号与重复序号。
``preflight``
    逐门复核冻结模型资格、真实基线角色、冻结三指标口径、采集命名、光瞳几何与
    相机尺度冲突、光路与曝光的现场前置项（离线不可判定），输出 GO/NO_GO；
    任一硬门失败即以退出码 1 结束。后续子命令以配置中的探针模式为准。
``self-test``
    用离轴冻结批次已落盘的实测帧作为模拟采集输出，走一遍冻结三指标复算链路；
    产物标注 ``simulated_device=true``，不是新的实测证据。
``dry-run``
    打印未来上机命令模板与自动停止条件，写出 dry-run 报告；不碰设备。
``device``
    必须同时给出 ``--device-released`` 与 ``--confirm RUN``，且前置门禁全通过，
    才会写出委托既有采集程序的命令计划；计划标注未执行，且本入口不导入设备驱动、
    不枚举设备、不申请采集锁。本轮不传这两个开关，因此绝不采集。

判定口径唯一：EE_ROI 增大、核心区 CV 减小、目标 Pearson 增大三者联合同向才算赢。
扣台基 / 扣零级后的指标只作诊断并列，不参与判定。相位恢复诊断 MAE/SSIM/FRCM
只用于冻结恢复门，不用于整形口径翻案。

用法（仓库根目录）::
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\gsnet_single_model_entry_20261222.py prepare --probe-mode single --probe zern
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\gsnet_single_model_entry_20261222.py preflight
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\gsnet_single_model_entry_20261222.py self-test
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\gsnet_single_model_entry_20261222.py dry-run

退出码：0 = 子命令完成（dry-run 即使 NO_GO 也返回 0，因为未碰设备）；
1 = 前置门禁硬失败或输入错误；2 = 显式放行缺失。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

OFFZERO = ROOT / "data" / "debug" / "target_phase_offzero_20261211"
OFFZERO_PHASES = OFFZERO / "phases"
OFFZERO_LIVE = OFFZERO / "live"
GSNET_MIGRATION = (
    ROOT
    / "data"
    / "debug"
    / "yan2026_phase_retrieval"
    / "repro"
    / "migration"
    / "fourier_gsnet"
)
TASK_DIR = ROOT / "data" / "debug" / "gsnet_single_model_entry_20261222"
CONFIG_PATH = TASK_DIR / "config.json"
PLATE_MANIFEST_PATH = TASK_DIR / "plate_manifest.json"

SHAPES = ("cross", "star")
PROBE_LABELS = ("zern", "rand_lp", "rand_hp")
DEFAULT_PROBE = "zern"
PROBE_MODES = ("single", "multi")
AUTHORITATIVE_METRIC_SOURCE = (
    "scripts/slm/target_phase_inversion_bench_capture_20261211.py::_group_metrics"
)
DELEGATED_CAPTURE_SCRIPT = "scripts/slm/target_phase_inversion_bench_capture_20261211.py"
METRIC_DIRECTIONS = {"ee_roi": "max", "cv": "min", "target_pearson": "max"}
DIAGNOSTIC_ONLY = (
    "ee_roi_dark_estimated",
    "zero_order_fraction",
    "target_pearson_after_pedestal_removal",
    "mae",
    "ssim",
    "frcm",
)

# 冻结但仍未裁决的几何事实：禁止在本入口里重新定阈值或当作已通过。
PUPIL_FROZEN_R_PX = 262.0
PUPIL_KNIFE_R_PX = 235.0
CCD_SCALE_CONFLICT = (0.923, 7.2531, 7.594)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _with_config_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """补齐旧配置缺失的字段，避免历史产物让离线门禁以键错误崩掉。"""
    defaults = default_config()
    for key, value in defaults.items():
        if key not in config:
            config[key] = value
        elif isinstance(value, dict) and isinstance(config[key], dict):
            for sub_key, sub_value in value.items():
                config[key].setdefault(sub_key, sub_value)
    return config


def _gate(
    name: str, ok: bool, evidence: str, *, blocking: bool = True
) -> dict[str, Any]:
    return {"name": name, "pass": bool(ok), "blocking": bool(blocking), "evidence": evidence}


def planned_frames(
    probe_mode: str = "multi",
    probe: str = DEFAULT_PROBE,
    frames_per_probe: int = 3,
) -> list[dict[str, Any]]:
    """按 A-B-B-A 顺序生成帧计划；文件名带块序号与重复序号，避免同名覆盖。

    ``multi`` 沿用冻结补充协议的多探针序列（两种随机探针 + 泽尼克探针重复）；
    ``single`` 只用一个探针，在两端参考之间采两次，仍保持 A-B-B-A 的对称结构。
    两种模式的帧序号各自独立，只在配置指定的一种模式下执行，不混用。
    """
    if probe_mode not in PROBE_MODES:
        raise ValueError(f"未知探针模式: {probe_mode}")
    if probe not in PROBE_LABELS:
        raise ValueError(f"未知探针: {probe}")
    if probe_mode == "multi":
        sequence = (
            ("black", "reference", 3),
            ("half", "reference", 1),
            ("zern", "probe", frames_per_probe),
            ("rand_lp", "probe", frames_per_probe),
            ("rand_hp", "probe", frames_per_probe),
            ("zern", "probe", frames_per_probe),
            ("half", "reference", 1),
            ("black", "reference", 3),
        )
    else:
        sequence = (
            ("black", "reference", 3),
            ("half", "reference", 1),
            (probe, "probe", frames_per_probe),
            (probe, "probe", frames_per_probe),
            ("half", "reference", 1),
            ("black", "reference", 3),
        )
    plan: list[dict[str, Any]] = []
    for block, (label, kind, repeats) in enumerate(sequence, start=1):
        count = int(frames_per_probe) if kind == "probe" else int(repeats)
        for repeat in range(count):
            plan.append(
                {
                    "block": block,
                    "label": label,
                    "kind": kind,
                    "repeat": repeat,
                    "filename": f"{block:02d}_{label}_{repeat:02d}.npy",
                }
            )
    return plan


def joint_win(candidate: dict[str, float], baseline: dict[str, float]) -> bool:
    """冻结三项联合胜：全部同向才算赢；缺项或非法数值一律不算赢。"""
    try:
        return all(
            (float(candidate[key]) > float(baseline[key]))
            if direction == "max"
            else (float(candidate[key]) < float(baseline[key]))
            for key, direction in METRIC_DIRECTIONS.items()
        )
    except (KeyError, TypeError, ValueError):
        return False


def default_config(
    probe_mode: str = "multi", probe: str = DEFAULT_PROBE
) -> dict[str, Any]:
    if probe_mode not in PROBE_MODES:
        raise ValueError(f"未知探针模式: {probe_mode}")
    if probe not in PROBE_LABELS:
        raise ValueError(f"未知探针: {probe}")
    return {
        "task": "fourier_gsnet_single_model_bench_20261222",
        "generated_at_utc": _utc(),
        "device": {
            "enabled": False,
            "authorization_required": True,
            "lock": "none",
            "sdk_imported": False,
        },
        "model": {
            "algorithm": "fourier_gsnet",
            "certified_capability": "recover_phase",
            "design_phase_verdict": "negative_on_bench_20261218_not_reopened",
            "weights_sha256_expected": (
                "e8d526b9b6c81a939e1166ffec30fb54c107936d15198a0b343522adb9494eeb"
            ),
        },
        "baseline": {
            "role": "real_transfer_shaping_final",
            "is_blaze_or_geometry_surrogate": False,
            "panels": {
                shape: str(
                    (OFFZERO_PHASES / f"{shape}_final_phase_rad.npy").relative_to(ROOT)
                )
                for shape in SHAPES
            },
            "target_masks": {
                shape: str((OFFZERO_PHASES / f"target_{shape}.npy").relative_to(ROOT))
                for shape in SHAPES
            },
            "camera_grid": str((OFFZERO_PHASES / "camera_xy.npy").relative_to(ROOT)),
            "frozen_denominators": str(
                (OFFZERO_LIVE / "capture_manifest.json").relative_to(ROOT)
            ),
            "archived_audit": str((OFFZERO_LIVE / "audit.json").relative_to(ROOT)),
        },
        "candidate": {
            "role": "model_surrogate_design_not_fitted_shaping_phase",
            "shaping_quality_claim": False,
            "panel": str(
                GSNET_MIGRATION.relative_to(ROOT) / "phase_design.npz"
            ),
            "panel_array": "slm_panel_rad",
            "target": "square_80_model_px_synthetic",
            "target_match_with_frozen_shapes": False,
        },
        "frozen_metrics": {
            "sole_judgment": list(METRIC_DIRECTIONS),
            "directions": dict(METRIC_DIRECTIONS),
            "authoritative_source": AUTHORITATIVE_METRIC_SOURCE,
            "diagnostic_only": list(DIAGNOSTIC_ONLY),
            "subtracted_pedestal_or_zero_order_cannot_overturn": True,
        },
        "frozen_geometry": {
            "status": "unresolved",
            "pupil_radius_panel_px": PUPIL_FROZEN_R_PX,
            "knife_edge_radius_panel_px": PUPIL_KNIFE_R_PX,
            "ccd_px_per_model_px_conflict": list(CCD_SCALE_CONFLICT),
            "coordinate_system": "CCD_xy_not_SLM_xy",
        },
        "capture": {
            "probe_mode": probe_mode,
            "probe": probe,
            "frame_count": len(planned_frames(probe_mode, probe)),
            "frame_name_template": "{block:02d}_{label}_{repeat:02d}.npy",
            "raw_dtype": "uint16",
            "exposure_ms": 0.025,
            "exposure_is_reference_only": True,
            "saturation_full_scale": 4095,
            "post_acquire_cooldown_s": 210,
        },
        "bench_preconditions": [
            "现场完成光路六项探测：设备在线、光路有效、曝光不超量程、SLM 确在调制、未静默回落选板，并写入 optical_path_record.json",
            "曝光窗口现场用峰值判据复验：峰值低于饱和且无夹带饱和；0.025ms 仅为历史先例，不直接沿用",
            "CCD 保持全幅采集，不做物理开窗，裁切只在后处理完成",
            "SLM 两次开关之间留 settle 间隔；禁止 DVI 模式打开，挂起只能断电重启",
            "未叠加倾斜或离焦相位时允许轻微过曝并在记录中注明，0 级过强属采集策略例外",
            "占用 SLM/CCD/激光前后在回复中报告占用内容、时间与释放状态",
        ],
        "auto_stop": [
            "任一帧峰值达到 4095 饱和即停并保留现场，不在原会话重试",
            "black 参考块峰位漂移超过冻结容差即停",
            "帧清单出现同名覆盖、缺帧或 SHA256 不一致即停，不把部分留存判为通过",
            "设备错误码 -10002 即停并写入 device_release.json，三项释放标志全真才算干净",
            "SLM 静默回落选板或不调制即停，保留驱动板序列号日志，不在原会话重试",
            "任一前置硬门未通过时拒绝 --device，不构造采集命令",
        ],
    }


def prepare(probe_mode: str = "multi", probe: str = DEFAULT_PROBE) -> int:
    config = default_config(probe_mode, probe)
    entries: dict[str, Any] = {}
    for shape in SHAPES:
        panel = ROOT / config["baseline"]["panels"][shape]
        mask = ROOT / config["baseline"]["target_masks"][shape]
        if not panel.is_file() or not mask.is_file():
            raise FileNotFoundError(f"冻结基线缺文件: {shape}")
        arr = np.load(panel)
        entries[panel.name] = {
            "role": "real_transfer_shaping_final",
            "sha256": _sha256_file(panel),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "is_blaze_or_geometry_surrogate": False,
        }
        entries[mask.name] = {
            "role": "frozen_target_mask_ccd_xy",
            "sha256": _sha256_file(mask),
            "shape": list(np.load(mask).shape),
            "dtype": str(np.load(mask).dtype),
        }
    candidate_path = ROOT / config["candidate"]["panel"]
    if not candidate_path.is_file():
        raise FileNotFoundError(f"候选代理相位盘缺文件: {candidate_path}")
    with np.load(candidate_path) as saved:
        panel_rad = saved[config["candidate"]["panel_array"]]
    entries[candidate_path.name] = {
        "role": config["candidate"]["role"],
        "sha256": _sha256_file(candidate_path),
        "shape": list(panel_rad.shape),
        "dtype": str(panel_rad.dtype),
        "shaping_quality_claim": False,
    }
    hashes = [entry["sha256"] for entry in entries.values()]
    if len(set(hashes)) != len(hashes):
        raise ValueError("相位盘或目标掩膜 SHA256 重复，无法做公平对照")
    config["plate_manifest_sha256"] = None  # 写完清单后再回填
    _write_json(PLATE_MANIFEST_PATH, {"generated_at_utc": _utc(), "files": entries})
    config["plate_manifest_sha256"] = _sha256_file(PLATE_MANIFEST_PATH)
    config["prepared_at_utc"] = _utc()
    _write_json(CONFIG_PATH, config)
    logger.info("已写出 {} 份相位盘记录: {}", len(entries), PLATE_MANIFEST_PATH)
    logger.info("配置: {}", CONFIG_PATH)
    return 0


def evaluate_gates(config: dict[str, Any]) -> dict[str, Any]:
    config = _with_config_defaults(config)
    gates: list[dict[str, Any]] = []
    manifest_path = PLATE_MANIFEST_PATH
    manifest_exists = manifest_path.is_file()
    gates.append(
        _gate(
            "plate_manifest_prepared",
            manifest_exists
            and _sha256_file(manifest_path) == config.get("plate_manifest_sha256"),
            "清单存在且 SHA256 与配置一致" if manifest_exists else "缺少 prepare 产物",
        )
    )
    if manifest_exists:
        files = _load_json(manifest_path)["files"]
        baseline_ok = all(
            files.get(f"{shape}_final_phase_rad.npy", {}).get("role")
            == "real_transfer_shaping_final"
            and not files[f"{shape}_final_phase_rad.npy"][
                "is_blaze_or_geometry_surrogate"
            ]
            for shape in SHAPES
        )
        gates.append(
            _gate(
                "real_transfer_final_baseline",
                baseline_ok,
                "两种形状均取自真实 transfer 整形终稿，非 blaze/几何对照",
            )
        )
        candidate_ok = (
            files.get("phase_design.npz", {}).get("role")
            == config["candidate"]["role"]
            and files["phase_design.npz"].get("shaping_quality_claim") is False
        )
        gates.append(
            _gate(
                "fourier_gsnet_surrogate_role",
                candidate_ok,
                "代理设计相位不声明整形质量",
            )
        )
    else:
        gates.append(_gate("real_transfer_final_baseline", False, "清单缺失"))
        gates.append(_gate("fourier_gsnet_surrogate_role", False, "清单缺失"))

    try:
        from ml.phase_retrieval import sim_verdict

        verdict = sim_verdict(config["model"]["algorithm"])
        gates.append(
            _gate(
                "frozen_simulation_gate",
                bool(verdict.passed),
                f"冻结恢复门 passed={verdict.passed}, MAE={verdict.mae}, "
                f"SSIM={verdict.ssim}, FRCM={verdict.frcm}",
            )
        )
    except Exception as exc:  # 证据缺失不得静默通过
        gates.append(
            _gate("frozen_simulation_gate", False, f"冻结门证据不可读: {exc}")
        )

    metrics_cfg = config["frozen_metrics"]
    metric_ok = (
        metrics_cfg["sole_judgment"] == ["ee_roi", "cv", "target_pearson"]
        and metrics_cfg["directions"] == METRIC_DIRECTIONS
        and metrics_cfg["authoritative_source"] == AUTHORITATIVE_METRIC_SOURCE
        and metrics_cfg["subtracted_pedestal_or_zero_order_cannot_overturn"]
    )
    gates.append(
        _gate(
            "frozen_three_metric_sole_judgment",
            metric_ok,
            "EE_ROI↑/核心 CV↓/目标 Pearson↑ 联合判定，扣减口径不翻案",
        )
    )
    mode_names: dict[str, list[str]] = {}
    for mode in PROBE_MODES:
        mode_names[mode] = [
            frame["filename"] for frame in planned_frames(mode, DEFAULT_PROBE)
        ]
    modes_unique = all(
        len(names) == len(set(names)) for names in mode_names.values()
    )
    active = planned_frames(
        config["capture"]["probe_mode"], config["capture"]["probe"]
    )
    active_names = [frame["filename"] for frame in active]
    gates.append(
        _gate(
            "capture_frame_names_unique",
            modes_unique
            and len(active_names)
            == config["capture"]["frame_count"]
            == len(set(active_names)),
            f"单探针 {len(mode_names['single'])} 帧、多探针 {len(mode_names['multi'])} 帧"
            f"各自文件名唯一；当前模式 {config['capture']['probe_mode']} "
            f"共 {len(active_names)} 帧，无同名覆盖",
        )
    )
    coords_ok = config["frozen_geometry"]["coordinate_system"] == "CCD_xy_not_SLM_xy"
    gates.append(
        _gate(
            "ccd_coordinate_semantics",
            coords_ok,
            "目标中心与尺寸按 CCD 坐标，不把 CCD +x 当 SLM +x",
        )
    )
    gates.append(
        _gate(
            "candidate_target_matches_frozen_shapes",
            bool(config["candidate"]["target_match_with_frozen_shapes"]),
            "现有代理盘目标是合成方形，与冻结十字/星形不一致",
        )
    )
    gates.append(
        _gate(
            "pupil_geometry_unresolved",
            False,
            f"冻结 R={PUPIL_FROZEN_R_PX:g} 与刀口 R≈{PUPIL_KNIFE_R_PX:g} 冲突，未裁决",
        )
    )
    gates.append(
        _gate(
            "ccd_scale_unresolved",
            False,
            f"相机尺度 {CCD_SCALE_CONFLICT} 口径冲突未裁决",
        )
    )
    gates.append(
        _gate(
            "bench_preconditions_verified",
            False,
            "光路六项与曝光窗口为现场项，离线不可判定；须现场复验并写入 "
            "optical_path_record.json 后才可放行",
        )
    )
    gates.append(
        _gate(
            "device_not_released",
            not config["device"]["enabled"],
            "本轮设备停机，未申请采集锁",
            blocking=False,
        )
    )
    passed = all(gate["pass"] for gate in gates if gate["blocking"])
    return {
        "generated_at_utc": _utc(),
        "algorithm": config["model"]["algorithm"],
        "verdict": "GO" if passed else "NO_GO",
        "gates": gates,
    }


def self_test() -> int:
    """用已落盘帧作模拟采集，复算冻结三指标；不打开任何设备。"""
    manifest = _load_json(OFFZERO_LIVE / "capture_manifest.json")
    archived = _load_json(OFFZERO_LIVE / "audit.json")
    frozen = manifest["frozen_denominators"]
    camera_xy = np.load(OFFZERO_PHASES / "camera_xy.npy")
    from scripts.slm.target_phase_inversion_bench_capture_20261211 import _group_metrics
    from ao_shaping.algorithm.signal_processing.multishape_objective import (
        ShapeObjective,
    )

    recomputed: dict[str, Any] = {}
    max_abs_diff = 0.0
    for shape in SHAPES:
        frame = np.load(OFFZERO_LIVE / "plan" / f"{shape}_transfer_frame.npy")
        objective = ShapeObjective(np.load(OFFZERO_PHASES / f"target_{shape}.npy"))
        metrics = _group_metrics(frame, camera_xy, objective, frozen, shape)
        expected = archived["recomputed"][shape]["transfer"]
        for key in METRIC_DIRECTIONS:
            max_abs_diff = max(
                max_abs_diff, abs(float(metrics[key]) - float(expected[key]))
            )
        recomputed[shape] = {
            key: float(metrics[key]) for key in METRIC_DIRECTIONS
        }
    ok = max_abs_diff <= 1e-6
    report = {
        "generated_at_utc": _utc(),
        "simulated_device": True,
        "dry_run": True,
        "evidence_kind": "simulated_replay_of_archived_frames_not_new_measurement",
        "metric_chain_reproduced": ok,
        "max_abs_diff_vs_archived": max_abs_diff,
        "recomputed": recomputed,
        "joint_win_vs_zero": {
            shape: joint_win(recomputed[shape], archived["recomputed"][shape]["zero"])
            for shape in SHAPES
        },
        "note": "冻结三指标复算验证；不构成上机结论，扣减口径未参与判定",
    }
    _write_json(TASK_DIR / "self_test_report.json", report)
    logger.info("冻结三指标复算最大绝对差 {:.3e}", max_abs_diff)
    return 0 if ok else 1


def dry_run(config: dict[str, Any], gates: dict[str, Any]) -> int:
    config = _with_config_defaults(config)
    probe_mode = config["capture"]["probe_mode"]
    probe = config["capture"]["probe"]
    plan = planned_frames(probe_mode, probe)
    report = {
        "generated_at_utc": _utc(),
        "dry_run": True,
        "device_access": "none",
        "verdict": gates["verdict"],
        "blocking_gate_failures": [
            gate["name"] for gate in gates["gates"] if gate["blocking"] and not gate["pass"]
        ],
        "probe_mode": probe_mode,
        "probe": probe,
        "frame_plan": plan,
        "bench_preconditions": config["bench_preconditions"],
        "auto_stop": config["auto_stop"],
        "future_command": (
            ".venv\\Scripts\\python.exe "
            "scripts\\phase_retrieval\\gsnet_single_model_entry_20261222.py device "
            f"--probe-mode {probe_mode} --probe {probe} "
            "--device-released --confirm RUN"
        ),
        "note": "命令模板仅供未来人工放行后使用；本轮不执行",
    }
    _write_json(TASK_DIR / "dry_run_report.json", report)
    logger.info("dry-run verdict={}；未碰设备", gates["verdict"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("prepare", "preflight", "self-test", "dry-run", "device"),
        nargs="?",
        default="preflight",
    )
    parser.add_argument("--probe-mode", choices=PROBE_MODES, default="multi")
    parser.add_argument("--probe", choices=PROBE_LABELS, default=DEFAULT_PROBE)
    parser.add_argument("--device-released", action="store_true")
    parser.add_argument("--confirm", default="")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return prepare(args.probe_mode, args.probe)
    if args.command == "self-test":
        return self_test()
    if not CONFIG_PATH.is_file():
        logger.error("缺少配置，请先运行 prepare: {}", CONFIG_PATH)
        return 1
    config = _load_json(CONFIG_PATH)
    gates = evaluate_gates(config)
    _write_json(TASK_DIR / "preflight_report.json", gates)
    if args.command == "dry-run":
        return dry_run(config, gates)
    if args.command == "device":
        if not (args.device_released and args.confirm == "RUN"):
            logger.error("device 子命令需要 --device-released 与 --confirm RUN")
            return 2
        if gates["verdict"] != "GO":
            logger.error("前置门禁未通过，拒绝上机: {}", gates["verdict"])
            return 1
        active_plan = planned_frames(
            config["capture"]["probe_mode"], config["capture"]["probe"]
        )
        plan = {
            "generated_at_utc": _utc(),
            "executed": False,
            "device_access": "none",
            "verdict": gates["verdict"],
            "delegated_program": DELEGATED_CAPTURE_SCRIPT,
            "probe_mode": config["capture"]["probe_mode"],
            "probe": config["capture"]["probe"],
            "frame_plan": active_plan,
            "bench_preconditions": config["bench_preconditions"],
            "auto_stop": config["auto_stop"],
            "command_template": (
                ".venv\\Scripts\\python.exe "
                + DELEGATED_CAPTURE_SCRIPT
                + " --task-dir "
                + str(TASK_DIR).replace("\\", "\\\\")
                + " --probe-mode "
                + config["capture"]["probe_mode"]
                + " --probe "
                + config["capture"]["probe"]
            ),
            "note": "仅构造委托命令计划，不导入设备驱动、不枚举设备、不申请采集锁、不执行采集",
        }
        _write_json(TASK_DIR / "device_command_plan.json", plan)
        logger.warning("已写出上机命令计划，未执行: %s", TASK_DIR / "device_command_plan.json")
        return 0
    logger.info("preflight verdict={}", gates["verdict"])
    return 0 if gates["verdict"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
