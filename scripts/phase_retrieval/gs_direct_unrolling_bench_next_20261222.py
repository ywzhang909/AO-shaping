# -*- coding: utf-8 -*-
"""GS direct unrolling 下一轮单模型上机入口（默认免设备）。

本入口只把冻结门禁、真实迁移相位盘溯源与未来一轮上机计划固化成可审计配置，
并在实机前设置硬门禁。它不替代公平对照采集程序：模拟设备自检与未来实机复用
``scripts/slm/target_phase_bench_verify_20261210.py`` 的冻结分母、三指标联合
裁定、探针/漂移/饱和自动停手与设备锁流程。

子命令
------
``prepare``（默认，离线）
    重算冻结仿真门与采集哈希门，封存真实 transfer 最终相位盘及灰度盘，写出
    manifest 与 config。不开 SLM/CCD/激光，不取设备锁，不枚举设备序列号。
    因为 GS direct unrolling 是相位恢复方法且冻结门未过，本入口不生成任何
    候选相位盘，也不把网络预测充作目标条件设计。

``self-test``（模拟设备，离线）
    用既有对照程序的 stub 设备跑一遍采集→分析链路，验证冻结分母、文件命名、
    相位盘互异与三指标联合裁定可运行。第二侧仅为常量零相位模拟空对照，
    不是模型输出、不是 blaze/几何对照；产物标注 ``dry_run=true``，不是实测证据。

``device``（实机，本轮永久拒绝）
    ``--dry-run`` 只打印冻结计划与门禁状态并自动停手；不带 ``--dry-run`` 时
    无论是否给出 ``--device`` / ``--device-released``，一律拒绝实机。

口径约束
--------
* 真实 transfer 基线只来自 ``phases/{shape}_final.npz::panel_phase``；
  既有 ``run_20261210T020143Z/plan_a/*_3_transfer.npy`` 是 32 级 blaze 几何
  对照，严禁作为 transfer 基线。
* 冻结判定只用 EE_ROI（全帧 E(0) 分母）/ 核心区 CV / 目标 Pearson 三指标
  联合裁定；扣台基与扣零级只作诊断，不翻案。
* 目标与光瞳坐标均按 CCD 语义；不为网络 256 输入把 CCD +x 当成 SLM +x。
* ``MAE`` / ``SSIM`` / ``FRCM`` 仅为重构诊断，且冻结协议已禁止本方法在
  闭环中作为候选或宣称有效。

用法::

    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\gs_direct_unrolling_bench_next_20261222.py prepare
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\gs_direct_unrolling_bench_next_20261222.py self-test
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\gs_direct_unrolling_bench_next_20261222.py device --dry-run

退出码：0 = 离线准备 / 模拟自检 / 免设备预演完成且未碰设备；
2 = 拒绝实机或配置错误。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from ml.phase_retrieval.registry import (  # noqa: E402
    EFFECTIVE_FRCM_MAX,
    EFFECTIVE_MAE_MAX,
    EFFECTIVE_SSIM_MIN,
)
from scripts.phase_retrieval import prebench_gate_gs_direct_unrolling_20261222 as gate_entry  # noqa: E402

ALGORITHM = "gs_direct_unrolling"
TASK_DIR = ROOT / "data/debug/gs_direct_unrolling_bench_next_20261222"
CONFIG_PATH = TASK_DIR / "config.json"
PLATES_DIR = TASK_DIR / "plates"
ADAPTED_ROOT = TASK_DIR / "plates_for_verify"
REPRO_ROOT = ROOT / "data/debug/yan2026_phase_retrieval/repro"
BENCH_ROOT = ROOT / "data/debug/target_phase_bench_capture_20261209"
TARGETS_DIR = BENCH_ROOT / "phases"
VERIFY_SCRIPT = ROOT / "scripts/slm/target_phase_bench_verify_20261210.py"

SHAPES = ("cross", "star")
SIDES = ("transfer", "sim_null")
GRID_FOR_PANEL = 384  # 1920/384=5、1200/5=240，可直接平铺到物理面板
PANEL_H, PANEL_W = 1200, 1920
TWO_PI_GRAY_1064 = 993
TRUE_TRANSFER_SOURCE = "phases/{shape}_final.npz::panel_phase"
DISALLOWED_TRANSFER_SOURCE = (
    "run_20261210T020143Z/plan_a/*_3_transfer.npy 是 32 级 blaze 几何对照"
)


class BenchPreflightError(RuntimeError):
    """门禁 / 输入校验失败；实机路径必须停手。"""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _gray993(panel_rad: np.ndarray) -> np.ndarray:
    return np.mod(
        np.rint(panel_rad / (2.0 * np.pi) * TWO_PI_GRAY_1064),
        TWO_PI_GRAY_1064 + 1,
    ).astype(np.uint16)


def gate_status() -> dict[str, Any]:
    """实时重读冻结摘要与采集哈希门，不信任 prepare 时的缓存。"""
    frozen = gate_entry.audit_frozen_gate(REPRO_ROOT)
    capture = gate_entry.audit_capture_hash_gate()
    upstream = gate_entry.audit_upstream_source()
    return {
        "algorithm": ALGORITHM,
        "sim_verdict": "valid" if frozen["passed"] else "invalid",
        "passed": bool(frozen["passed"]),
        "decision": frozen["decision"],
        "metrics": {key: float(frozen[key]) for key in ("mae", "ssim", "frcm")},
        "thresholds": {
            "mae_max": EFFECTIVE_MAE_MAX,
            "ssim_min": EFFECTIVE_SSIM_MIN,
            "frcm_max": EFFECTIVE_FRCM_MAX,
        },
        "reasons": list(frozen["reasons"]),
        "capture_hash_gate": capture["decision"],
        "upstream_source": upstream["decision"],
    }


def default_config() -> dict[str, Any]:
    return {
        "task": "gs_direct_unrolling_next_round_bench_20261222",
        "created_at_utc": _utc(),
        "scope": "single_model_gs_direct_unrolling_recover_phase",
        "algorithm": ALGORITHM,
        "offline_only_until_separately_frozen_protocol": True,
        "real_device_mode": "blocked_by_frozen_gate",
        "frozen_gate": gate_status(),
        "shapes": list(SHAPES),
        "sides": list(SIDES),
        "canonical_plate_names": [
            f"{shape}_{side}_gray993.npy" for shape in SHAPES for side in SIDES
        ],
        "verify_slot_alias": {
            "inverted": "simulated_null_control_not_a_candidate",
            "reason": (
                "既有公平对照采集程序固定使用 transfer/inverted 两个槽位；"
                "模拟设备自检的第二侧是常量零相位空对照，仅用于跑通链路，"
                "既不是模型输出，也不是 blaze/几何对照，不构成任何整形结论"
            ),
        },
        "candidate_plate": {
            "available": False,
            "blocked_by": "frozen_protocol_sim_verdict_invalid",
            "note": (
                "GS direct unrolling 是 recover_phase 方法，冻结门因 FRCM 超限"
                "判为 invalid，禁止在上机闭环中作为候选或宣称有效；本入口不生成"
                "目标条件候选相位盘，也不把保存的恢复预测充作相位盘"
            ),
        },
        "plate_encoding": {
            "canonical_grid": GRID_FOR_PANEL,
            "panel_shape": [PANEL_H, PANEL_W],
            "gray_formula": "mod(round(phase_rad/(2*pi)*993), 994)",
            "physical_two_pi_gray_1064nm": TWO_PI_GRAY_1064,
            "driver_gray_scale": 1023,
            "note": "gray993 是设备读数诊断口径，与驱动标度严格区分",
        },
        "true_transfer_source": TRUE_TRANSFER_SOURCE,
        "disallowed_transfer_source": DISALLOWED_TRANSFER_SOURCE,
        "no_blaze_or_geometry_control": True,
        "frozen_verdict": {
            "metrics": ["ee_roi", "core_area_cv", "target_pearson"],
            "ee_roi_denominator": "全帧 E(0)，采集开始时冻结，不回退",
            "core_cv_denominator": "各形状 objective.core 掩膜内平场均值",
            "joint_rule": "三指标同时达标方可判定；扣减口径不翻案",
            "diagnostic_only": ["mae", "ssim", "frcm", "台基/零级扣减"],
        },
        "device_preconditions": [
            "另行冻结新协议并明确重判口径，不放宽 issue-270 冻结门",
            "修复采集 A-B-B-A 文件名碰撞并重采完整 20 帧、哈希全通过",
            "冻结仿真门三项同时通过且 sim_verdict=valid",
            "--device 与 --device-released 同时给出",
            "输出目录为空，不覆盖既有证据",
            "权威台架锁获取成功且 bench.lock 哨兵未变",
            "相位盘 sha256 与 manifest 一致且四盘互异",
        ],
        "auto_stop_conditions": [
            "sim_verdict=invalid 或采集哈希门未过",
            "门禁未过 / 缺 --device-released",
            "锁失败或并发哨兵变化",
            "探针曝光超出 0.01–2.0 ms 或峰值越界",
            "回位平场漂移超过 15 px",
            "样本饱和或相位盘 sha256 漂移",
            "采集未标记 capture_complete=true 时拒绝分析",
        ],
        "planned_device_sequence": gate_entry.planned_device_sequence(),
        "outputs": {
            "config": str(CONFIG_PATH.relative_to(ROOT)),
            "plates": str(PLATES_DIR.relative_to(ROOT)),
            "adapted_plates": str(ADAPTED_ROOT.relative_to(ROOT)),
            "self_test": "data/debug/gs_direct_unrolling_bench_next_20261222/self_test_<UTC>/",
            "device_run": "data/debug/gs_direct_unrolling_bench_next_20261222/device_<UTC>/",
        },
    }


def prepare() -> int:
    gate = gate_status()
    PLATES_DIR.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    provenance: dict[str, Any] = {}

    for shape in SHAPES:
        npz_path = TARGETS_DIR / f"{shape}_final.npz"
        if not npz_path.is_file():
            raise BenchPreflightError(f"缺少真实 transfer 相位源：{npz_path}")
        with np.load(npz_path, allow_pickle=True) as z:
            panel_rad = np.asarray(z["panel_phase"], dtype=np.float64)
            target = np.asarray(z["target"], dtype=np.float32)
        if panel_rad.shape != (PANEL_H, PANEL_W):
            raise BenchPreflightError(f"相位盘尺寸异常：{npz_path}")

        transfer_gray = _gray993(panel_rad)
        transfer_path = PLATES_DIR / f"{shape}_transfer_gray993.npy"
        np.save(transfer_path, transfer_gray, allow_pickle=False)
        null_path = PLATES_DIR / f"{shape}_sim_null_gray993.npy"
        # 空对照两形状用 0/1 灰度区分哈希，仍为常量零相位量级（<=0.0063 rad）
        null_level = SHAPES.index(shape)
        np.save(
            null_path,
            np.full((PANEL_H, PANEL_W), null_level, dtype=np.uint16),
            allow_pickle=False,
        )

        for side, path, source in (
            ("transfer", transfer_path, "transfer_optimizer_final_panel_phase"),
            ("sim_null", null_path, "simulated_zero_phase_null_control_dry_run_only"),
        ):
            arr = np.load(path, allow_pickle=False)
            files[path.name] = {
                "sha256": _sha(path),
                "source": source,
                "target_shape": shape,
                "dtype": str(arr.dtype),
                "shape": [PANEL_H, PANEL_W],
                "gray_min": int(arr.min()),
                "gray_max": int(arr.max()),
                "shaping_quality_claim": False,
                "dry_run_only": side == "sim_null",
            }
        provenance[shape] = {
            "target_npz": str(npz_path.relative_to(ROOT)),
            "target_npz_sha256": _sha(npz_path),
            "source_field": "panel_phase",
            "target_shape": list(target.shape),
            "transfer_panel_min_max_rad": [float(panel_rad.min()), float(panel_rad.max())],
            "transfer_gray_min_max": [int(transfer_gray.min()), int(transfer_gray.max())],
        }

    if len({meta["sha256"] for meta in files.values()}) != len(files):
        raise BenchPreflightError("相位盘互异校验失败")

    manifest = {
        "task": "gs_direct_unrolling_next_round_bench_20261222",
        "generated_at_utc": _utc(),
        "offline_prepare": True,
        "device_access": "none",
        "algorithm": ALGORITHM,
        "true_transfer_source": TRUE_TRANSFER_SOURCE,
        "disallowed_transfer_source": DISALLOWED_TRANSFER_SOURCE,
        "no_blaze_or_geometry_control": True,
        "candidate_plate_available": False,
        "shaping_quality_claim": False,
        "files": files,
        "provenance": provenance,
        "frozen_gate": gate,
    }
    _write_json(PLATES_DIR / "manifest.json", manifest)
    config = default_config()
    config["prepared_at_utc"] = _utc()
    config["plate_manifest_sha256"] = _sha(PLATES_DIR / "manifest.json")
    _write_json(CONFIG_PATH, config)
    print(f"prepared {len(files)} plates at {PLATES_DIR.relative_to(ROOT)}")
    print(f"config: {CONFIG_PATH.relative_to(ROOT)}")
    print(
        f"gate decision={gate['decision']} sim_verdict={gate['sim_verdict']} "
        f"capture_hash_gate={gate['capture_hash_gate']}"
    )
    print("candidate_plate_available=False; real_device_mode=blocked_by_frozen_gate")
    return 0


def _load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise BenchPreflightError(f"缺少配置，请先运行 prepare：{CONFIG_PATH}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _load_verify_module() -> Any:
    if not VERIFY_SCRIPT.is_file():
        raise BenchPreflightError(f"缺少既有公平对照程序：{VERIFY_SCRIPT}")
    spec = importlib.util.spec_from_file_location(
        "gs_direct_unrolling_next_verify", VERIFY_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise BenchPreflightError("无法加载既有公平对照程序")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _adapted_plates(tag: str) -> Path:
    """把模拟空对照盘映射到既有程序的 inverted 槽位，保留来源标注。"""
    src_manifest = json.loads((PLATES_DIR / "manifest.json").read_text(encoding="utf-8"))
    out = ADAPTED_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    adapted: dict[str, Any] = {}
    for shape in SHAPES:
        for side in SIDES:
            src = PLATES_DIR / f"{shape}_{side}_gray993.npy"
            slot = "inverted" if side == "sim_null" else side
            dst = out / f"{shape}_{slot}_gray993.npy"
            shutil.copyfile(src, dst)
            expected = src_manifest["files"][src.name]
            if _sha(dst) != expected["sha256"]:
                raise BenchPreflightError(f"相位盘复制后 sha256 漂移：{dst}")
            adapted[dst.name] = dict(expected, verify_slot=slot, canonical_file=src.name)
    _write_json(out / "manifest.json", {
        "task": "gs_direct_unrolling_next_round_bench_20261222",
        "generated_at_utc": _utc(),
        "offline_prepare": True,
        "device_access": "none",
        "alias": {"inverted": "simulated_null_control_not_a_candidate"},
        "candidate_plate_available": False,
        "shaping_quality_claim": False,
        "files": adapted,
        "frozen_gate": gate_status(),
    })
    return out


def self_test() -> int:
    """用 stub 设备模拟整条采集→分析链路；产物一律标注 dry_run=true。"""
    config = _load_config()
    if not (PLATES_DIR / "manifest.json").is_file():
        raise BenchPreflightError("相位盘 manifest 缺失，请先运行 prepare")
    module = _load_verify_module()
    tag = f"selftest_{_utc().replace(':', '').replace('-', '')}"
    plates_dir = _adapted_plates(tag)
    out_dir = TASK_DIR / f"self_test_{_utc().replace(':', '').replace('-', '')}"
    out_dir.mkdir(parents=True, exist_ok=False)

    capture_args = module._parse_args([
        "capture",
        "--plates-dir", str(plates_dir),
        "--targets-dir", str(TARGETS_DIR),
        "--out-dir", str(out_dir),
        "--repeats", "1",
        "--dry-run",
    ])
    module._capture(capture_args)
    manifest = json.loads((out_dir / "capture_manifest.json").read_text(encoding="utf-8"))
    checks = {
        "dry_run": manifest.get("dry_run") is True,
        "capture_complete": manifest.get("capture_complete") is True,
        "stub_device": manifest.get("device", {}).get("sn", {}).get("status") == "stub",
        "four_plates": sum(
            len(meta.get("plates", {}))
            for meta in manifest["inputs"].get("radii", {}).values()
        ) == 4,
        "frozen_e0_positive": float(
            manifest["frozen_denominators"]["ee_roi_denominator"]
        ) > 0,
        "gate_not_overridden": config["frozen_gate"]["passed"] is False
        and manifest["dry_run"] is True,
    }
    analysis_summary: dict[str, Any] | None = None
    if all(checks.values()):
        analysis_args = module._parse_args([
            "analyse", "--run-dir", str(out_dir),
            "--targets-dir", str(TARGETS_DIR),
        ])
        module._analyse_multi(analysis_args, manifest)
        analysis_path = out_dir / "analysis.json"
        if analysis_path.is_file():
            analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
            analysis_summary = {
                "verdict_summary": analysis.get("verdict_summary"),
                "per_shape": analysis.get("cross_shape_generalization", {}).get("per_shape"),
            }
    else:
        checks["analysis_chain"] = False

    _write_json(out_dir / "self_test_record.json", {
        "task": "gs_direct_unrolling_next_round_bench_20261222",
        "generated_at_utc": _utc(),
        "dry_run": True,
        "simulated_device": True,
        "shaping_quality_claim": False,
        "candidate_plate_available": False,
        "no_blaze_or_geometry_control": True,
        "checks": checks,
        "analysis_summary": analysis_summary,
        "note": "模拟设备自检只验证链路，不是实测证据，不推翻冻结判定",
    })
    print(f"self-test checks={checks} dry_run=True out={out_dir.relative_to(ROOT)}")
    return 0 if all(checks.values()) else 3


def device(args: argparse.Namespace) -> int:
    """实机路径：本轮在冻结门下永久拒绝；--dry-run 仅打印冻结计划。"""
    gate = gate_status()
    if args.dry_run:
        config = _load_config() if CONFIG_PATH.is_file() else default_config()
        record = {
            "task": "gs_direct_unrolling_next_round_bench_20261222",
            "generated_at_utc": _utc(),
            "dry_run": True,
            "device_access": "none",
            "auto_stopped": True,
            "driver_imported": False,
            "device_lock_acquired": False,
            "frames_captured": 0,
            "gate": gate,
            "planned_device_sequence": config["planned_device_sequence"],
            "auto_stop_conditions": config["auto_stop_conditions"],
            "true_transfer_source": TRUE_TRANSFER_SOURCE,
            "disallowed_transfer_source": DISALLOWED_TRANSFER_SOURCE,
        }
        out_dir = Path(args.out_dir) if args.out_dir else (TASK_DIR / "dry_run")
        _write_json(out_dir / "device_dry_run.json", record)
        print(f"dry_run=True auto_stopped=True gate_passed={gate['passed']}")
        print(f"sim_verdict={gate['sim_verdict']} metrics={gate['metrics']}")
        print(f"capture_hash_gate={gate['capture_hash_gate']} upstream_source={gate['upstream_source']}")
        print("frozen plan:")
        for step in record["planned_device_sequence"]:
            print(f"  - {step['step']}: {step['note']}")
        print("auto-stop:", "；".join(record["auto_stop_conditions"]))
        print("未导入驱动、未取设备锁、未枚举设备、未采集任何帧")
        return 0

    print(
        "拒绝实机：GS direct unrolling 冻结仿真门未通过 "
        f"sim_verdict={gate['sim_verdict']} "
        f"MAE={gate['metrics']['mae']:.6f} "
        f"SSIM={gate['metrics']['ssim']:.6f} "
        f"FRCM={gate['metrics']['frcm']:.6f} > {EFFECTIVE_FRCM_MAX:.3f}"
    )
    print(
        "按冻结协议，本方法不得在上机闭环中作为候选或宣称有效；"
        "需另行冻结新协议并修复 20 帧采集哈希门后再议"
    )
    print("未导入驱动、未取设备锁、未枚举设备、未采集任何帧")
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("prepare", help="离线封存真实 transfer 相位盘与配置（默认）")
    sub.add_parser("self-test", help="离线 stub 设备模拟采集→分析链路")
    dev = sub.add_parser("device", help="受控实机入口（冻结门下永久拒绝）")
    dev.add_argument("--device", action="store_true", help="仅声明，不自动放行")
    dev.add_argument("--device-released", action="store_true", help="人工放行声明（本轮无效）")
    dev.add_argument("--dry-run", action="store_true", help="只打印冻结计划并自动停手")
    dev.add_argument("--out-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "prepare"
    if command == "prepare":
        return prepare()
    if command == "self-test":
        return self_test()
    if command == "device":
        return device(args)
    raise BenchPreflightError(f"未知子命令：{command}")


if __name__ == "__main__":
    raise SystemExit(main())
