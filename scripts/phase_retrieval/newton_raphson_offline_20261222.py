# -*- coding: utf-8 -*-
"""牛顿–拉夫逊相位拟合的离线复核、冻结整形指标对账与免设备入口（2026-12-22）。

范围
----
本脚本严格离线：只读项目内已落盘的证据、封存测试集和冻结批次的实测帧；
不导入 SLM/CCD/USB 驱动，不申请设备锁，不枚举设备，不做采集。派生产物只写
``data/debug/yan2026_newton_raphson_offline_20261222/``，不改动原始数据。

子命令
------
``calibrate``
    用离轴冻结批次的**真实迁移整形最终相位盘**与配对实测帧复算冻结三项
    （EE_ROI、核心区 CV、目标 Pearson），与冻结审计黄金值逐项对账；同时校验
    相位盘与最终盘逐字节同一、清单登记哈希一致，排除闪耀或几何对照冒充。
``audit``
    复算牛顿–拉夫逊的冻结仿真门，核对实现与上游差异，量化设计相位幅度，
    并检查牛顿侧是否存在可用的冻结几何相位盘与实测帧；证据不足只报缺口，
    不构造冻结三项。
``dry-run``
    下一轮单模型上机入口的只读门禁自检，打印计划命令与自动停止条件；默认
    不执行。即使显式给执行开关，冻结仿真门未通过也保持阻断。
``simulate``
    用已落盘冻结批次实测帧充当模拟采集输出，走完整冻结三项复算链路并自检
    停止条件；只读磁盘，不接触任何设备。

判定口径
--------
冻结三项为 EE_ROI↑、核心区 CV↓、目标 Pearson↑，三者联合同向才算赢；
扣台基与扣零级只作诊断，不参与判定。MAE/SSIM/FRCM 是相位重建诊断量，
未通过冻结仿真门时不得作为整形能力证据。

用法（仓库根，项目虚拟环境）::

    .\\.venv\\Scripts\\python.exe scripts\\phase_retrieval\\newton_raphson_offline_20261222.py calibrate
    .\\.venv\\Scripts\\python.exe scripts\\phase_retrieval\\newton_raphson_offline_20261222.py audit
    .\\.venv\\Scripts\\python.exe scripts\\phase_retrieval\\newton_raphson_offline_20261222.py dry-run
    .\\.venv\\Scripts\\python.exe scripts\\phase_retrieval\\newton_raphson_offline_20261222.py simulate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
from ml.phase_retrieval import (
    SLMPanelConfig,
    phase_to_slm_panel,
    sim_verdict,
    wrap_phase,
)
from ml.phase_retrieval.adapters import NewtonRaphsonAdapter
from ml.phase_retrieval.metrics import frcm_phase, mae_phase, ssim_phase
from scripts.phase_retrieval.phasegan_data import load_split
from scripts.slm.target_phase_inversion_bench_capture_20261211 import _group_metrics

# 证据源（只读）。
REPRO = ROOT / "data/debug/yan2026_phase_retrieval/repro/phasegan/newton_raphson"
MIGRATION = ROOT / "data/debug/yan2026_phase_retrieval/repro/migration/newton_raphson"
UPSTREAM = (
    ROOT
    / "data/debug/yan2026_phase_retrieval/upstream/FourierGSNet/"
    "Benchmarked_Phase_Retrieval_Methods/"
    "Complex_forward_path-PBF-LBM_Laser_BeamShaping-InShaPe/"
    "NewtonRaphson_InShaPe/Phase_Fresnel/Fresnel_NewtonRaphson.py"
)
ADAPTER_SOURCE = ROOT / "src/ml/phase_retrieval/adapters.py"
CAPTURE_ROOT = ROOT / "data/debug/yan2026_phase_retrieval"
DERIVED_CAPTURE = CAPTURE_ROOT / "bench_recover_20261220T130800Z_derived13"

# 离轴冻结批次：真实迁移整形最终相位盘 + 配对实测帧 + 冻结分母 + 黄金值。
OFFZERO = ROOT / "data/debug/target_phase_offzero_20261211"
OFFZERO_PHASES = OFFZERO / "phases"
OFFZERO_LIVE = OFFZERO / "live"

OUT_ROOT = ROOT / "data/debug/yan2026_newton_raphson_offline_20261222"
SHAPES = ("cross", "star")
METRIC_KEYS = ("mae", "ssim", "frcm")
VERDICT_KEYS = ("ee_roi", "cv", "target_pearson")
FROZEN_KEYS = (
    "total_energy",
    "flat_core_mean_by_shape",
    "flat_centroid_xy",
    "zero_order_radius_px",
    "dark_level_estimated",
)
FROZEN_GATE: dict[str, float] = {"mae_max": 0.050, "ssim_min": 0.900, "frcm_max": 0.200}
TOL = 1e-9
AUTHORITATIVE_METRIC_SOURCE = (
    "scripts/slm/target_phase_inversion_bench_capture_20261211.py::_group_metrics"
)
AUTHORITATIVE_PEARSON_SOURCE = (
    "src/ao_shaping/algorithm/signal_processing/multishape_objective.py::target_pearson"
)


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    payload["written"] = str(path)
    return payload


def _verdict_of(metrics: dict[str, Any]) -> dict[str, float | None]:
    """只抽取冻结三项，剔除所有诊断列。"""
    return {key: metrics.get(key) for key in VERDICT_KEYS}


def _load_frozen(manifest: dict[str, Any]) -> dict[str, Any]:
    """从采集清单提取冻结分母；缺键直接报错，绝不猜测或重算。"""
    src = manifest["frozen_denominators"]
    missing = [key for key in FROZEN_KEYS if key not in src]
    if missing:
        raise KeyError(f"冻结分母缺键：{missing}")
    return {key: src[key] for key in FROZEN_KEYS}


def _frozen_plates() -> dict[str, dict[str, Any]]:
    """登记真实迁移整形最终相位盘的角色、哈希与形态，供各子命令复用。"""
    plate_manifest = _read_json(OFFZERO_PHASES / "manifest.json").get("files", {})
    plates: dict[str, dict[str, Any]] = {}
    for shape in SHAPES:
        plate_name = f"{shape}_transfer_phase_rad.npy"
        final_name = f"{shape}_final_phase_rad.npy"
        plate_path = OFFZERO_PHASES / plate_name
        final_path = OFFZERO_PHASES / final_name
        plate_sha = _sha256(plate_path)
        final_sha = _sha256(final_path)
        registered = plate_manifest.get(plate_name, {})
        array = np.load(plate_path, mmap_mode="r")
        plates[shape] = {
            "plate": plate_name,
            "plate_sha256": plate_sha,
            "final": final_name,
            "final_sha256": final_sha,
            "transfer_equals_final": plate_sha == final_sha,
            "manifest_sha256_match": bool(registered.get("sha256") == plate_sha),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
    return plates


def calibrate(out: Path) -> dict[str, Any]:
    """真实迁移整形最终相位盘上的冻结三项复算与黄金值对账。"""
    manifest = _read_json(OFFZERO_LIVE / "capture_manifest.json")
    frozen = _load_frozen(manifest)
    audit = _read_json(OFFZERO_LIVE / "audit.json")
    camera_xy = np.load(OFFZERO_PHASES / "camera_xy.npy", allow_pickle=False)
    plates = _frozen_plates()

    result: dict[str, Any] = {
        "created_at_utc": _utc(),
        "authoritative_metric_source": AUTHORITATIVE_METRIC_SOURCE,
        "authoritative_pearson_source": AUTHORITATIVE_PEARSON_SOURCE,
        "frozen_criteria": "EE_ROI↑ 且核心区 CV↓ 且目标 Pearson↑",
        "tolerance": TOL,
        "phase_plates": plates,
        "shapes": {},
        "max_abs_error": 0.0,
        "pass": True,
    }
    for shape in SHAPES:
        objective = ShapeObjective(
            np.load(OFFZERO_PHASES / f"target_{shape}.npy", allow_pickle=False)
        )
        frame = np.load(
            OFFZERO_LIVE / "plan" / f"{shape}_transfer_frame.npy", allow_pickle=False
        )
        recomputed = _verdict_of(_group_metrics(frame, camera_xy, objective, frozen, shape))
        golden = _verdict_of(audit["recomputed"][shape]["transfer"])
        errors = {
            key: abs(float(recomputed[key]) - float(golden[key]))
            for key in VERDICT_KEYS
        }
        plate = plates[shape]
        shape_pass = (
            plate["transfer_equals_final"]
            and plate["manifest_sha256_match"]
            and list(plate["shape"]) == [1200, 1920]
            and max(errors.values()) <= TOL
        )
        result["max_abs_error"] = max(result["max_abs_error"], *errors.values())
        result["shapes"][shape] = {
            "recomputed": recomputed,
            "audit_golden": golden,
            "abs_error": errors,
            "pass": shape_pass,
        }
        result["pass"] = result["pass"] and shape_pass
    return _write_json(out / "calibration.json", result)


def _recompute_gate() -> dict[str, Any]:
    """从封存预测与封存真值独立复算冻结仿真门，不读取结论字段。"""
    summary = _read_json(REPRO / "metrics_summary.json")
    pred = np.load(REPRO / "phase_pred.npy")
    n_samples = int(summary["protocol"]["test_samples"])
    truth_source = load_split("test", limit=n_samples, device="cpu")
    truth = torch.atan2(truth_source.imag, truth_source.real).numpy().astype(np.float32)
    if pred.shape != truth.shape:
        raise ValueError(f"预测与真值形状不一致：{pred.shape} vs {truth.shape}")

    rows = [
        {
            "mae": mae_phase(wrap_phase(pred[i]), wrap_phase(truth[i])),
            "ssim": ssim_phase(wrap_phase(pred[i]), wrap_phase(truth[i])),
            "frcm": frcm_phase(wrap_phase(pred[i]), wrap_phase(truth[i])),
        }
        for i in range(n_samples)
    ]
    recomputed: dict[str, dict[str, float]] = {}
    drift: dict[str, float] = {}
    for key in METRIC_KEYS:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        mean, std = float(values.mean()), float(values.std(ddof=0))
        recomputed[key] = {"mean": mean, "std": std}
        drift[key] = float(
            max(
                abs(mean - float(summary["metrics"][key]["mean"])),
                abs(std - float(summary["metrics"][key]["std"])),
            )
        )

    gate = {
        "mae": recomputed["mae"]["mean"] <= FROZEN_GATE["mae_max"],
        "ssim": recomputed["ssim"]["mean"] >= FROZEN_GATE["ssim_min"],
        "frcm": recomputed["frcm"]["mean"] <= FROZEN_GATE["frcm_max"],
    }
    sample_fraction = {
        "mae": float(np.mean([row["mae"] <= FROZEN_GATE["mae_max"] for row in rows])),
        "ssim": float(np.mean([row["ssim"] >= FROZEN_GATE["ssim_min"] for row in rows])),
        "frcm": float(np.mean([row["frcm"] <= FROZEN_GATE["frcm_max"] for row in rows])),
    }
    verdict = sim_verdict("newton_raphson")
    passed = all(gate.values())
    return {
        "n_samples": n_samples,
        "thresholds": dict(FROZEN_GATE),
        "recomputed": recomputed,
        "stored_summary": {key: summary["metrics"][key] for key in METRIC_KEYS},
        "max_abs_drift": drift,
        "evidence_consistent": max(drift.values()) <= TOL,
        "per_metric_pass": gate,
        "per_sample_pass_fraction": sample_fraction,
        "registry_passed": bool(verdict.passed),
        "registry_reasons": list(verdict.reasons),
        "registry_agrees": bool(verdict.passed) == passed,
        "frozen_gate_pass": passed,
        "decision": "GO" if passed and max(drift.values()) <= TOL else "NO-GO",
    }


def _implementation_audit() -> dict[str, Any]:
    """核对上游实现差异、确定性、面板转换与设计相位幅度。"""
    upstream_src = UPSTREAM.read_text(encoding="utf-8")
    adapter_src = ADAPTER_SOURCE.read_text(encoding="utf-8")
    upstream_evidence = {
        "path": str(UPSTREAM.relative_to(ROOT)),
        "sha256": _sha256(UPSTREAM),
        "inshape_only": "InShaPe" in str(UPSTREAM),
        "poisson_loss": "def poisson_loss" in upstream_src,
        "full_hessian": "Hessian = torch.stack" in upstream_src
        and "torch.linalg.solve(Hessian, grad)" in upstream_src,
        "iterations_30": bool(re.search(r"iteration\s*=\s*30", upstream_src)),
    }
    adapter_evidence = {
        "path": str(ADAPTER_SOURCE.relative_to(ROOT)),
        "sha256": _sha256(ADAPTER_SOURCE),
        "class_present": "class NewtonRaphsonAdapter" in adapter_src,
        "mse_loss": "torch.mean((field.abs() ** 2 - target_t) ** 2)" in adapter_src,
        "directional_curvature": "curvature = ((g_plus - g_minus)" in adapter_src,
        "damping_and_step": "self.damping" in adapter_src and "self.step" in adapter_src,
        "extension_label": "offline extension" in adapter_src,
    }

    target = np.zeros((32, 32), dtype=np.float32)
    target[12:20, 12:20] = 1.0
    source = np.ones((32, 32), dtype=np.float32)
    adapter = NewtonRaphsonAdapter(seed=22, iterations=2, device="cpu")
    first = adapter.design_phase(target, source)
    second = adapter.design_phase(target, source)
    phase = np.asarray(first.phase)
    panel = phase_to_slm_panel(phase, SLMPanelConfig())
    deterministic = bool(np.array_equal(phase, np.asarray(second.phase)))

    migration = _read_json(MIGRATION / "migration_summary.json")
    design_panel = np.load(MIGRATION / "phase_design.npz")["slm_panel_rad"]
    transfer_panel = np.load(OFFZERO_PHASES / "star_final_phase_rad.npy")
    yy, xx = np.mgrid[0 : design_panel.shape[0], 0 : design_panel.shape[1]]
    cfg = SLMPanelConfig()
    pupil = (
        (yy - cfg.pupil_center_y) ** 2 + (xx - cfg.pupil_center_x) ** 2
        <= cfg.pupil_radius**2
    )
    design_std = float(design_panel[pupil].std())
    transfer_std = float(transfer_panel[pupil].std())

    return {
        "upstream": upstream_evidence,
        "adapter": adapter_evidence,
        "runtime": {
            "deterministic": deterministic,
            "phase_shape": list(phase.shape),
            "phase_dtype": str(phase.dtype),
            "phase_max_abs_rad": float(np.max(np.abs(phase))),
            "panel_shape": list(panel.shape),
            "weights_loaded": bool(migration["weights_loaded"]),
            "design_is_surrogate": True,
            "shaping_quality_claim": "none",
        },
        "design_amplitude": {
            "newton_panel_pupil_std_rad": design_std,
            "real_transfer_panel_pupil_std_rad": transfer_std,
            "ratio": design_std / transfer_std if transfer_std else None,
            "note": "设计盘相位幅度远低于真实迁移整形终稿，不能据此宣称整形能力",
        },
        "differences_from_upstream": [
            "上游为 InShaPe 复通路、泊松损失与全 Hessian 精确牛顿步、30次迭代",
            "本实现为离线扩展：Fresnel MSE 损失、方向曲率近似、20次迭代与阻尼回退",
            "PhaseGAN侧论文没有牛顿–拉夫逊结果，本实现不冒充论文复现",
        ],
    }


def _capture_hash_gate() -> dict[str, Any]:
    """只读既有采集清单，报告哈希门与留存帧数。"""
    manifest_path = DERIVED_CAPTURE / "capture_manifest.json"
    if not manifest_path.exists():
        return {"status": "missing_manifest", "decision": "NO-GO"}
    manifest = _read_json(manifest_path)
    frames = manifest.get("frames", [])
    verified = 0
    failed = 0
    for frame in frames:
        rel = frame.get("path", "")
        expected = frame.get("file_sha256", "")
        path = ROOT / rel if rel and not Path(rel).is_absolute() else Path(rel)
        if not rel or not expected or not path.is_file() or _sha256(path) != expected:
            failed += 1
        else:
            verified += 1
    planned = int(manifest.get("planned_frame_count", 20))
    passed = failed == 0 and verified >= planned
    return {
        "status": "pass" if passed else "blocked",
        "planned_frame_count": planned,
        "retained_frame_count": len(frames),
        "hash_verified": verified,
        "hash_failed": failed,
        "decision": "GO" if passed else "NO-GO",
        "note": "同名碰撞覆盖帧与不足额留存均不按部分通过处理",
    }


def _candidate_plate_gate() -> dict[str, Any]:
    """牛顿侧没有冻结几何相位盘与配对实测帧时，明确记为证据缺口。"""
    root = ROOT / "data/debug/yan2026_newton_raphson_prebench_20261222"
    plates = sorted(root.glob("*panel_rad.npy")) if root.is_dir() else []
    frames = sorted(root.glob("*frame.npy")) if root.is_dir() else []
    sufficient = bool(plates) and bool(frames)
    return {
        "status": "sufficient" if sufficient else "insufficient",
        "candidate_phase_plates": [str(p.relative_to(ROOT)) for p in plates],
        "candidate_frames": [str(p.relative_to(ROOT)) for p in frames],
        "required": [
            "牛顿侧1200×1920弧度相位盘",
            "同一冻结几何的配对实测帧",
            "采集前冻结的全帧能量与核心区分母",
        ],
        "decision": "GO" if sufficient else "NO-GO",
        "note": "迁移检查中的256×256设计盘只是格式契约产物，不是冻结几何的上机相位盘",
    }


def audit(out: Path) -> dict[str, Any]:
    """冻结仿真门、实现差异与整形证据审计。"""
    gate = _recompute_gate()
    implementation = _implementation_audit()
    capture = _capture_hash_gate()
    candidate = _candidate_plate_gate()
    result: dict[str, Any] = {
        "created_at_utc": _utc(),
        "device_access": "none; no SLM/CCD/laser, no device lock, no acquisition",
        "frozen_gate": gate,
        "implementation": implementation,
        "capture_hash": capture,
        "candidate_plate": candidate,
        "shaping_claim": {
            "verdict": "insufficient",
            "reason": "牛顿侧无冻结几何相位盘与配对实测帧；重建诊断量不得充当整形质量",
        },
    }
    blockers = []
    if not gate["frozen_gate_pass"] or not gate["evidence_consistent"]:
        blockers.append("冻结仿真门未通过或证据漂移")
    if capture["decision"] != "GO":
        blockers.append("采集哈希门未通过")
    if candidate["decision"] != "GO":
        blockers.append("牛顿侧冻结几何整形证据不足")
    result["blockers"] = blockers
    result["decision"] = "NO-GO" if blockers else "GO"
    return _write_json(out / "audit.json", result)


def dry_run(out: Path, *, execute: bool = False, device_release: bool = False,
            confirm: str = "") -> dict[str, Any]:
    """只读门禁自检与计划命令；默认不执行，任何设备步骤都由显式开关阻断。"""
    gate = _read_json(out / "audit.json") if (out / "audit.json").exists() else audit(out)
    calibration = (
        _read_json(out / "calibration.json")
        if (out / "calibration.json").exists()
        else calibrate(out)
    )
    check = lambda ok: "GO" if ok else "NO-GO"  # noqa: E731
    gates = {
        "frozen_simulation_gate": check(
            gate["frozen_gate"]["frozen_gate_pass"]
            and gate["frozen_gate"]["evidence_consistent"]
        ),
        "real_transfer_calibration": check(
            calibration["pass"] and calibration["max_abs_error"] <= TOL
        ),
        "capture_hash_gate": gate["capture_hash"]["decision"],
        "candidate_plate": gate["candidate_plate"]["decision"],
    }
    blockers = [name for name, verdict in gates.items() if verdict != "GO"]
    if execute and not (device_release and confirm == "RUN"):
        blockers.append("显式执行需同时提供 --device-release 与 --confirm RUN")
    status = "BLOCKED" if blockers else ("EXECUTE_REQUESTED" if execute else "DRY_RUN")
    result: dict[str, Any] = {
        "created_at_utc": _utc(),
        "status": status,
        "mode": "dry_run_only_no_device_access",
        "gates": gates,
        "blockers": blockers,
        "decision": "NO-GO" if blockers else "GO",
        "planned_device_sequence": [
            "复核冻结仿真门、真实迁移整形终稿定标与采集哈希门",
            "核对牛顿侧相位盘哈希、冻结几何与配对实测帧",
            "取得权威设备锁并人工放行后单次开启设备",
            "先采平场冻结分母，再按相位盘逐帧采集并完成自动停止判定",
            "释放设备锁并写盘；未完成门禁时在任何设备步骤前停止",
        ],
        "auto_stop_conditions": [
            "冻结仿真门未通过",
            "相位盘哈希或几何与冻结批次不一致",
            "冻结分母缺失或曝光/饱和/漂移质量门失败",
            "缺少配对实测帧时不得构造冻结三项",
        ],
        "commands": [
            f"{sys.executable} scripts/phase_retrieval/newton_raphson_offline_20261222.py calibrate",
            f"{sys.executable} scripts/phase_retrieval/newton_raphson_offline_20261222.py audit",
            f"{sys.executable} scripts/phase_retrieval/newton_raphson_offline_20261222.py dry-run",
            f"{sys.executable} scripts/phase_retrieval/newton_raphson_offline_20261222.py simulate",
        ],
    }
    return _write_json(out / "dry_run.json", result)


def simulate(out: Path) -> dict[str, Any]:
    """用已落盘冻结批次实测帧充当模拟采集输出，自检复算链路与停止条件。"""
    manifest = _read_json(OFFZERO_LIVE / "capture_manifest.json")
    frozen = _load_frozen(manifest)
    audit = _read_json(OFFZERO_LIVE / "audit.json")
    camera_xy = np.load(OFFZERO_PHASES / "camera_xy.npy", allow_pickle=False)
    plates = _frozen_plates()

    shapes: dict[str, Any] = {}
    for shape in SHAPES:
        objective = ShapeObjective(
            np.load(OFFZERO_PHASES / f"target_{shape}.npy", allow_pickle=False)
        )
        frame = np.load(
            OFFZERO_LIVE / "plan" / f"{shape}_transfer_frame.npy", allow_pickle=False
        )
        recomputed = _verdict_of(_group_metrics(frame, camera_xy, objective, frozen, shape))
        golden = _verdict_of(audit["recomputed"][shape]["transfer"])
        shapes[shape] = {
            "recomputed": recomputed,
            "golden_match": all(
                abs(float(recomputed[key]) - float(golden[key])) <= TOL
                for key in VERDICT_KEYS
            ),
            "plate_is_transfer_final": plates[shape]["transfer_equals_final"]
            and plates[shape]["manifest_sha256_match"],
        }

    missing_key_error = False
    incomplete = {key: value for key, value in frozen.items() if key != "total_energy"}
    try:
        _load_frozen({"frozen_denominators": incomplete})
    except KeyError:
        missing_key_error = True

    pass_all = (
        all(item["golden_match"] and item["plate_is_transfer_final"] for item in shapes.values())
        and missing_key_error
    )
    result: dict[str, Any] = {
        "created_at_utc": _utc(),
        "mode": "simulated_device_no_hardware_access",
        "source": "已落盘离轴冻结批次实测帧（仅作模拟采集输出）",
        "authoritative_metric_source": AUTHORITATIVE_METRIC_SOURCE,
        "shapes": shapes,
        "missing_frozen_denominator_rejected": missing_key_error,
        "pass": pass_all,
        "note": "牛顿侧无配对实测帧，本模拟只验证复算链路，不构成牛顿整形实测证据",
    }
    return _write_json(out / "simulate.json", result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("calibrate", "audit", "dry-run", "simulate", "all"),
        help="离线子命令",
    )
    parser.add_argument("--out", default=str(OUT_ROOT), help="派生输出目录")
    parser.add_argument("--execute", action="store_true", help="仅构造执行意图，默认不执行")
    parser.add_argument("--device-release", action="store_true", help="人工放行声明")
    parser.add_argument("--confirm", default="", help="显式确认串，执行时需为 RUN")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.command == "calibrate":
        result = calibrate(out)
    elif args.command == "audit":
        result = audit(out)
    elif args.command == "dry-run":
        result = dry_run(
            out, execute=args.execute, device_release=args.device_release,
            confirm=args.confirm,
        )
    elif args.command == "simulate":
        result = simulate(out)
    else:
        results = {
            "calibrate": calibrate(out),
            "audit": audit(out),
            "dry-run": dry_run(out),
            "simulate": simulate(out),
        }
        gate = results["audit"]["frozen_gate"]
        decision = (
            "GO"
            if results["calibrate"]["pass"]
            and results["simulate"]["pass"]
            and gate["frozen_gate_pass"]
            and gate["evidence_consistent"]
            else "NO-GO"
        )
        result = _write_json(
            out / "summary.json",
            {
                "created_at_utc": _utc(),
                "decision": decision,
                "commands": ["calibrate", "audit", "dry-run", "simulate"],
                "note": "NO-GO为冻结门禁结论，不是脚本执行失败",
            },
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "calibrate":
        return 0 if result["pass"] else 1
    if args.command == "simulate":
        return 0 if result["pass"] else 1
    if args.command == "all":
        return 0 if result["decision"] == "GO" else 1
    return 0 if result["decision"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
