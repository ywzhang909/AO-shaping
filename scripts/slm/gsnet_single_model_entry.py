"""GSNet 单模型下一轮上机入口：离线前置门禁、无设备模拟回放与冻结协议命令。

本入口只读取已落盘产物，默认不导入设备 SDK、不枚举设备、不申请采集锁。

* ``preflight``：核对候选相位盘、真实迁移整形对照盘、冻结几何、目标掩膜、
  采样网格与光瞳判定；任一项硬失败即给出 NO_GO，不放宽门限。
* ``simulate``：用内存构造的模拟相机帧走一遍冻结指标与自动停止条件，
  支持注入饱和、曝光、漂移与探针调制故障。输出明确标为模拟证据，
  不构成任何上机验收结论。
* ``build-plan``：门禁全过时才生成四盘上机计划（每种形状候选盘 + 迁移盘）。
* ``analyze``：对下一轮真实采集目录复算冻结三指标与联胜，扣台基/扣零级
  等其他量只作并列诊断。
* ``execute``：只检查三重放行开关并打印冻结协议命令，本入口自身不采集。

用法（仓库根，项目虚拟环境）::

    .\\.venv\\Scripts\\python.exe scripts/slm/gsnet_single_model_entry.py preflight
    .\\.venv\\Scripts\\python.exe scripts/slm/gsnet_single_model_entry.py simulate --fault none
    .\\.venv\\Scripts\\python.exe scripts/slm/gsnet_single_model_entry.py simulate --fault drift

退出码：0 = 本次离线检查通过；1 = 门禁拒绝或模拟停止条件未按预期触发；2 = 输入错误。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

DEFAULT_CONFIG = "data/debug/gsnet_single_entry_20261222/config.json"
DEFAULT_OUT = "data/debug/gsnet_single_entry_20261222"
SHAPES = ("cross", "star")
FROZEN_METRICS = ("ee_roi", "cv", "target_pearson")

DEFAULT_CONFIG_SPEC: dict[str, Any] = {'schema': 'gsnet-single-model-entry/v1',
 'candidate': {'method': 'gsnet_hybrid',
               'model': 'src/ml/gsnet/hybrid_phase.py',
               'state': '仅离线审计；没有可用 checkpoint 与已验证的 target→phase 推理链，候选盘未指定',
               'plates': {},
               'next_step': '先补齐光瞳内门控与已验证模型推理产物，再用本配置登记候选盘 SHA256'},
 'reference': {'transfer': {'cross': {'path': 'data/debug/target_phase_tool_20261211/phases/cross_transfer_gray993.npy',
                                      'sha256': '25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526'},
                            'star': {'path': 'data/debug/target_phase_tool_20261211/phases/star_transfer_gray993.npy',
                                     'sha256': '2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085'}}},
 'frozen': {'plan': 'data/debug/target_phase_net_machine_20261214/comparison_v4/comparison_plan_v4.json',
            'frozen_config': 'data/debug/target_phase_net_machine_20261214/comparison_v4/formal_capture/frozen_config.json',
            'frozen_config_sha256': '199af199027bd7fa0081d7e2e919f59085b5dabe1cc4c70e2dd94b00b4ee35fc',
            'metric_plates_dir': 'data/debug/target_phase_offzero_20261211/phases',
            'camera_xy_sha256': '692ddb34fb09ac9d0c1235043b701d05270152b4b7e465465ab437776c31e19b',
            'target_sha256': {'cross': 'f0a1840f357e0fb66d7c26847175d10c13814f940b291aa2901a3d64e0b2cf76',
                              'star': 'cec8d439f181f40e5a8cef7f5d59c396fbd8ed5f6199f31bd653361c4b5767c1'},
            'geometry': {'coordinate_system': 'CCD_xy_not_SLM_xy',
                         'ccd_shape_hw': [1944, 2592],
                         'target_centre_xy': [1654.8, 1107.1],
                         'target_side_px': 600.0,
                         'target_bounds': {'x_min': 1354.8,
                                           'x_max': 1954.8,
                                           'y_min': 807.0999999999999,
                                           'y_max': 1407.1},
                         'software_window_shape_hw': [401, 401],
                         'software_window_bounds': {'x_min': 1254.8,
                                                    'x_max': 2054.8,
                                                    'y_min': 707.0999999999999,
                                                    'y_max': 1507.1},
                         'zero_order_centre_xy': [1234.0, 1106.0],
                         'zero_order_radius_px': 40.0,
                         'zero_centre_to_target_box_distance_px': 120.79999999999995,
                         'target_box_to_zero_disc_clearance_px': 80.79999999999995,
                         'zero_disc_target_box_overlap': False,
                         'target_inside_full_ccd': True,
                         'software_window_inside_full_ccd': True,
                         'software_window_covers_target': True}},
 'pupil_gate': {'summary_path': 'data/capture/halfplane_boundary_20261215_y/summary.json',
                'expected_verdict': 'PASS',
                'expected_radius_px': 262.0,
                'tolerance_px': 40.0},
 'gates': {'saturation_max_px': 0,
           'exposure_peak_min': 1000.0,
           'exposure_peak_max': 64000.0,
           'drift_max_px': 20.0,
           'probe_modulation_min': 0.05,
           'diagnostics_only': ['扣台基后能量', '扣零级后能量', 'β', 'cosine相似度', 'diff_snr']},
 'run_args': {'out': 'data/debug/gsnet_single_entry_20261222/next_run',
              'method': 'compare',
              'dry_run_first': True},
 'auto_stop_conditions': ['饱和像素超过 0 时停止',
                          '平场峰值不在 1000–64000 的模拟门限时停止；真实采集用设备 GetMin/GetMax 与线性区复核',
                          '零级中心相对平场漂移超过 20 px 时停止',
                          '探针帧调制度低于 0.05 时停止',
                          '采集锁被占用或设备枚举失败时停止'],
 'preflight_gates': ['GS 目标相位盘须在实测受照光瞳内门控，光瞳外保持零相位',
                     '冻结三指标 EE_ROI、核心区 CV、Pearson 不得放宽或互换',
                     '对照必须是真实迁移整形 final 灰度盘，不得用 blaze 或几何对照冒充',
                     '采样网格、目标掩膜、冻结分母与几何须与登记 SHA256 一致',
                     '候选模型产物缺失时禁止构造上机采集计划'],
 'provenance': {'v4_transfer_ee_roi': 7.403e-05,
                'v4_transfer_core_cv': 0.0027682,
                'v4_transfer_target_pearson': -0.038382,
                'v4_group_joint_win': False,
                'v4_instance_joint_wins': '0/10'}}


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gate(name: str, ok: bool, evidence: str, *, blocking: bool = True) -> dict[str, Any]:
    return {"name": name, "pass": bool(ok), "blocking": bool(blocking), "evidence": evidence}


def _gray_plate_ok(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, "文件缺失"
    array = np.load(path, allow_pickle=False)
    valid = (
        array.shape == (1200, 1920)
        and array.dtype == np.dtype("uint16")
        and int(array.min()) >= 0
        and int(array.max()) <= 993
    )
    return bool(valid), f"shape={array.shape} dtype={array.dtype} max={int(array.max())}"


def _geometry_ok(frozen: dict[str, Any]) -> tuple[bool, str]:
    required = (
        "coordinate_system", "ccd_shape_hw", "target_centre_xy", "target_side_px",
        "software_window_shape_hw", "software_window_bounds", "zero_order_centre_xy",
        "zero_order_radius_px", "zero_disc_target_box_overlap",
        "target_inside_full_ccd", "software_window_inside_full_ccd",
    )
    missing = [key for key in required if key not in frozen]
    if missing:
        return False, "缺字段：" + ",".join(missing)
    if frozen["coordinate_system"] != "CCD_xy_not_SLM_xy":
        return False, "坐标语义不是已冻结的 CCD xy"
    if frozen["zero_disc_target_box_overlap"] or not frozen["target_inside_full_ccd"]:
        return False, "目标框与零级盘相交或目标越出全幅"
    if not frozen["software_window_inside_full_ccd"]:
        return False, "软件采样窗越出全幅"
    return True, "CCD xy 语义、全幅内采样窗与零级盘避让均符合冻结登记"


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    """逐条核对上机前置条件；只读，不接触设备。"""
    gates: list[dict[str, Any]] = []
    gates.append(_gate(
        "配置格式", config.get("schema") == "gsnet-single-model-entry/v1",
        f"schema={config.get('schema')}",
    ))
    plan_path = _resolve(config["frozen"]["plan"])
    if not plan_path.is_file():
        gates.append(_gate("冻结计划存在", False, f"缺失 {plan_path}"))
        frozen: dict[str, Any] = {}
    else:
        frozen = _load_json(plan_path)
        gates.append(_gate("冻结计划存在", True, str(plan_path)))
    geometry_ok, geometry_evidence = _geometry_ok(frozen.get("geometry", {}))
    gates.append(_gate("冻结几何", geometry_ok, geometry_evidence))
    if config.get("frozen", {}).get("geometry") is not None:
        gates.append(_gate(
            "配置几何与冻结登记一致",
            config["frozen"]["geometry"] == frozen.get("geometry"),
            "相同" if config["frozen"]["geometry"] == frozen.get("geometry") else "漂移",
        ))

    for shape in SHAPES:
        expected = config["reference"]["transfer"][shape]["sha256"]
        path = _resolve(config["reference"]["transfer"][shape]["path"])
        registered = frozen.get("plates", {}).get(f"{shape}_transfer", {}).get("gray_sha256")
        actual = _sha256_file(path) if path.is_file() else "<missing>"
        ok, detail = _gray_plate_ok(path)
        gates.append(_gate(
            f"真实迁移整形对照盘 {shape}",
            ok and actual == expected and actual == registered,
            f"sha={actual} 登记={expected} 冻结={registered} {detail}",
        ))

    for shape in SHAPES:
        item = config["candidate"].get("plates", {}).get(shape, {})
        path = _resolve(item.get("path", ""))
        ok, detail = _gray_plate_ok(path)
        actual = _sha256_file(path) if path.is_file() else "<missing>"
        declared = item.get("sha256")
        gates.append(_gate(
            f"候选盘 {shape}",
            ok and (not declared or actual == declared),
            f"sha={actual} 声明={declared} {detail}",
        ))
        reference = _resolve(config["reference"]["transfer"][shape]["path"])
        distinct = (
            path.is_file() and reference.is_file()
            and path.read_bytes() != reference.read_bytes()
        )
        gates.append(_gate(
            f"候选盘与对照盘不同 {shape}", distinct,
            "逐位不同" if distinct else "相同、缺失或无法比较",
        ))

    frozen_config = _resolve(config["frozen"]["frozen_config"])
    frozen_config_ok = frozen_config.is_file() and (
        _sha256_file(frozen_config) == config["frozen"]["frozen_config_sha256"]
    )
    gates.append(_gate(
        "冻结分母配置", frozen_config_ok,
        f"sha={_sha256_file(frozen_config) if frozen_config.is_file() else '<missing>'}",
    ))

    plates_dir = _resolve(config["frozen"]["metric_plates_dir"])
    for name, expected in (
        ("camera_xy", config["frozen"]["camera_xy_sha256"]),
        *((f"target_{shape}", config["frozen"]["target_sha256"][shape]) for shape in SHAPES),
    ):
        path = plates_dir / f"{name}.npy"
        actual = _sha256_file(path) if path.is_file() else "<missing>"
        gates.append(_gate(f"采样资产 {name}", actual == expected, f"sha={actual}"))

    pupil_path = _resolve(config["pupil_gate"]["summary_path"])
    if not pupil_path.is_file():
        gates.append(_gate("受照光瞳判定", False, f"缺实测判定 {pupil_path}"))
    else:
        pupil = _load_json(pupil_path)
        verdict = pupil.get("verdict")
        gates.append(_gate(
            "受照光瞳判定", verdict == "PASS",
            f"verdict={verdict} fails={pupil.get('criterion_fails')} "
            f"centre_deviation_px={pupil.get('centre_deviation_px')}",
        ))

    blockers = [g["name"] for g in gates if g["blocking"] and not g["pass"]]
    gates_cfg = config.get("gates", {})
    auto_stop = list(config.get("auto_stop_conditions", []))
    commands = [
        f"{sys.executable} scripts/slm/gsnet_single_model_entry.py preflight --config {config['_config_path']}",
        f"{sys.executable} scripts/slm/gsnet_single_model_entry.py build-plan --config {config['_config_path']}",
        (
            f"{sys.executable} scripts/slm/target_phase_net_20261214/machine_capture_v4.py "
            f"compare --out {config['run_args']['out']}/dry_run --plan "
            f"{config['run_args']['out']}/plan.json --dry-run"
        ),
        (
            f"{sys.executable} scripts/slm/target_phase_net_20261214/machine_capture_v4.py "
            f"compare --out {config['run_args']['out']}/formal_capture --plan "
            f"{config['run_args']['out']}/plan.json"
        ),
        (
            f"{sys.executable} scripts/slm/gsnet_single_model_entry.py analyze "
            f"--capture-dir {config['run_args']['out']}/formal_capture "
            f"--config {config['_config_path']}"
        ),
    ]
    return {
        "stage": "preflight",
        "verdict": "GO" if not blockers else "NO_GO",
        "blockers": blockers,
        "gates": gates,
        "auto_stop_conditions": auto_stop,
        "frozen_metrics": list(FROZEN_METRICS),
        "group_rule": "各形状先取冻结三指标中位数，再三指标同时优于真实迁移整形对照盘",
        "diagnostics_only": gates_cfg.get("diagnostics_only", []),
        "commands": commands,
        "note": "本轮设备停机；以上命令仅作下一轮冻结协议模板，未执行采集。",
    }


def build_plan(config: dict[str, Any], out: Path) -> dict[str, Any]:
    """生成四盘上机计划；门禁未过时拒绝。"""
    status = preflight(config)
    if status["blockers"]:
        raise ValueError("前置门禁未通过：" + ",".join(status["blockers"]))
    frozen = _load_json(_resolve(config["frozen"]["plan"]))
    plates: dict[str, dict[str, Any]] = {}
    for shape in SHAPES:
        candidate = config["candidate"]["plates"][shape]
        candidate_path = _resolve(candidate["path"])
        reference = config["reference"]["transfer"][shape]
        reference_path = _resolve(reference["path"])
        plates[f"{shape}_{config['candidate']['method']}"] = {
            "gray_path": str(candidate_path.resolve()),
            "gray_sha256": _sha256_file(candidate_path),
        }
        plates[f"{shape}_transfer"] = {
            "gray_path": str(reference_path.resolve()),
            "gray_sha256": _sha256_file(reference_path),
            "optimizer_source": frozen["plates"][f"{shape}_transfer"]["optimizer_source"],
        }
    plan = {
        "schema": "gsnet-single-model-plan/v1",
        "plates": plates,
        "geometry": frozen["geometry"],
        "candidate_exposures_ms": frozen["candidate_exposures_ms"],
        "flat_exposure_ms": frozen["flat_exposure_ms"],
        "metric_source": frozen["metric_source"],
        "geometry_note": frozen["geometry_note"],
        "frozen_reference": {
            "config_path": str(_resolve(config["frozen"]["frozen_config"]).resolve()),
            "sha256": config["frozen"]["frozen_config_sha256"],
        },
        "metric_plates_dir": str(_resolve(config["frozen"]["metric_plates_dir"]).resolve()),
        "camera_xy_sha256": config["frozen"]["camera_xy_sha256"],
        "target_sha256": config["frozen"]["target_sha256"],
        "source_sha256": frozen["source_sha256"],
        "group_rule": "三指标先按形状取中位数，再三指标同时优于真实迁移整形对照盘",
        "diagnostics_only": "扣台基/扣零级与其他辅助量只作诊断，不参与冻结判定",
    }
    plan_path = out / "plan.json"
    _write_json(plan_path, plan)
    return {"plan": str(plan_path), "sha256": _sha256_file(plan_path), "status": status}


def _synthetic_setup(
    plates_dir: Path, *, ccd_hw: tuple[int, int] = (256, 320), side_px: float = 48.0,
) -> tuple[np.ndarray, SimpleNamespace, dict[str, np.ndarray]]:
    """构造小尺寸模拟设备的采样网格、目标与冻结参数；不读设备也不读归档。"""
    plates_dir.mkdir(parents=True, exist_ok=True)
    height, width = ccd_hw
    centre = (0.45 * width, 0.5 * height)
    zero = (0.30 * width, 0.5 * height)
    span = 32.0
    count = 33
    xs = np.linspace(centre[0] - span, centre[0] + span, count)
    ys = np.linspace(centre[1] - span, centre[1] + span, count)
    camera_xy = np.stack(np.meshgrid(xs, ys), axis=-1)
    target = np.zeros((count, count), dtype=np.float32)
    target[13:20, 13:20] = 1.0
    for shape in SHAPES:
        np.save(plates_dir / f"target_{shape}.npy", target)
    np.save(plates_dir / "camera_xy.npy", camera_xy)
    args = SimpleNamespace(
        zero_order_radius=8.0, plates_dir=str(plates_dir),
        target_centre=centre, target_side=side_px,
    )
    objectives = {shape: _shape_objective(target) for shape in SHAPES}
    return camera_xy, args, objectives


def _shape_objective(target: np.ndarray) -> Any:
    from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective

    return ShapeObjective(target)


def _synthetic_frame(
    *, ccd_hw: tuple[int, int], zero: tuple[float, float], fault: str,
) -> np.ndarray:
    height, width = ccd_hw
    yy, xx = np.mgrid[:height, :width]
    frame = 2600.0 * np.exp(
        -((xx - zero[0]) ** 2 + (yy - zero[1]) ** 2) / (2.0 * 16.0 ** 2)
    )
    if fault == "drift":
        frame = 2600.0 * np.exp(
            -((xx - zero[0] - 25.0) ** 2 + (yy - zero[1]) ** 2) / (2.0 * 16.0 ** 2)
        )
    elif fault == "probe":
        frame = np.full((height, width), 2600.0)
    result = np.ascontiguousarray(frame, dtype=np.uint16)
    if fault == "saturation":
        result[:4, :4] = 65535
    elif fault == "exposure":
        result = np.ascontiguousarray(frame / 26.0, dtype=np.uint16)
    return result


def _auto_stop(
    frame: np.ndarray, flat_centroid: tuple[float, float], *,
    saturation_max_px: int, peak_min: float, peak_max: float, drift_max_px: float,
    modulation_min: float,
) -> dict[str, Any]:
    from ao_shaping.utils.image.frame_analysis import measure_spot

    spot = measure_spot(frame)
    array = np.asarray(frame, dtype=np.float64)
    drift = math.hypot(spot.centroid_x - flat_centroid[0],
                       spot.centroid_y - flat_centroid[1])
    modulation = (float(array.max()) - float(array.min())) / max(float(array.mean()), 1e-12)
    peak = float(array.max())
    saturated = int((array >= 65535).sum())
    checks = {
        "saturation": saturated > saturation_max_px,
        "exposure": not (peak_min <= peak <= peak_max),
        "drift": drift > drift_max_px,
        "probe": modulation < modulation_min,
    }
    reasons = [name for name, triggered in checks.items() if triggered]
    return {
        "stop": bool(reasons), "reasons": reasons,
        "saturated_px": saturated, "peak": peak, "drift_px": drift,
        "modulation": modulation, "centroid_xy": [spot.centroid_x, spot.centroid_y],
    }


def simulate(config: dict[str, Any], out: Path, fault: str) -> dict[str, Any]:
    """模拟设备回放：冻结指标链与自动停止条件的无设备烟测。"""
    from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy

    if fault not in ("none", "saturation", "exposure", "drift", "probe"):
        raise ValueError(f"未知故障注入类型: {fault}")
    ccd_hw = (256, 320)
    frame_dir = out / "simulated_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    plate_dir = out / "synthetic_plates"
    camera_xy, args, objectives = _synthetic_setup(plate_dir, ccd_hw=ccd_hw)
    zero = (0.30 * ccd_hw[1], 0.5 * ccd_hw[0])
    flats = [
        _synthetic_frame(ccd_hw=ccd_hw, zero=zero, fault="none") for _ in range(3)
    ]
    for index, frame in enumerate(flats):
        np.save(frame_dir / f"flat_{index:03d}.npy", frame)
    spot = legacy._measure_spot(flats[0])
    frozen = legacy._freeze_denominators(flats[0], camera_xy, spot, args)
    flat_centroid = (float(spot.centroid_x), float(spot.centroid_y))

    method = config["candidate"]["method"]
    gate_cfg = config["gates"]
    stop_cfg = dict(
        saturation_max_px=int(gate_cfg["saturation_max_px"]),
        peak_min=float(gate_cfg["exposure_peak_min"]),
        peak_max=float(gate_cfg["exposure_peak_max"]),
        drift_max_px=float(gate_cfg["drift_max_px"]),
        modulation_min=float(gate_cfg["probe_modulation_min"]),
    )
    records: dict[str, Any] = {}
    for shape in SHAPES:
        for label in (f"{shape}_{method}", f"{shape}_transfer"):
            frame = _synthetic_frame(ccd_hw=ccd_hw, zero=zero, fault=fault)
            np.save(frame_dir / f"{label}_000.npy", frame)
            metrics = legacy._group_metrics(frame, camera_xy, objectives[shape], frozen, shape)
            records[label] = {
                "frozen": {key: metrics[key] for key in FROZEN_METRICS},
                "diagnostics": {
                    key: metrics[key] for key in metrics
                    if key not in FROZEN_METRICS and key not in ("mean", "target_peak")
                },
                "auto_stop": _auto_stop(frame, flat_centroid, **stop_cfg),
            }
    expected = [] if fault == "none" else [fault]
    observed = records[f"cross_{method}"]["auto_stop"]["reasons"]
    behaviour_ok = (observed == expected) if fault == "none" else (fault in observed)
    return {
        "stage": "simulate",
        "evidence_class": "simulated_device_no_hardware_access",
        "bench_acceptance": False,
        "note": "模拟帧由内存合成，只验证门禁与自动停止逻辑，不构成上机证据。",
        "fault_injected": fault,
        "expected_stop": expected,
        "observed_stop": observed,
        "behaviour_ok": behaviour_ok,
        "flat_centroid_xy": list(flat_centroid),
        "records": records,
    }


def _joint_win(candidate: dict[str, float], reference: dict[str, float]) -> bool:
    return (
        candidate["ee_roi"] > reference["ee_roi"]
        and candidate["cv"] < reference["cv"]
        and candidate["target_pearson"] > reference["target_pearson"]
    )


def analyze(capture_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """对真实采集目录复算冻结三指标；诊断量并列但不参与裁定。"""
    from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy

    manifest = _load_json(capture_dir / "capture_manifest.json")
    frozen_cfg_path = capture_dir / "frozen_config.json"
    frozen_cfg = _load_json(frozen_cfg_path)
    plates_dir = _resolve(config["frozen"]["metric_plates_dir"])
    camera_xy = np.load(plates_dir / "camera_xy.npy", allow_pickle=False)
    args = SimpleNamespace(
        zero_order_radius=float(frozen_cfg["zero_order_radius"]),
        plates_dir=str(plates_dir),
        target_centre=tuple(frozen_cfg["target_centre_xy"]),
        target_side=float(frozen_cfg["target_side_px"]),
    )
    factor = float(frozen_cfg["flat_extrapolation_factor"])
    flat_frames = [
        np.load(_resolve(row["path"]), allow_pickle=False)
        if Path(row["path"]).is_absolute()
        else np.load(capture_dir / row["path"], allow_pickle=False)
        for row in manifest["frames"] if row["label"].startswith("flat_")
    ]
    if len(flat_frames) != 3:
        raise ValueError("冻结平场门禁要求恰好 3 帧")
    per_flat = [
        legacy._freeze_denominators(frame, camera_xy, legacy._measure_spot(frame), args)
        for frame in flat_frames
    ]
    frozen = {
        **per_flat[0],
        "total_energy": float(np.median([f["total_energy"] for f in per_flat])) * factor,
        "flat_centroid_xy": list(np.median(
            np.asarray([f["flat_centroid_xy"] for f in per_flat], dtype=np.float64), axis=0
        )),
        "flat_core_mean_by_shape": {
            shape: float(np.median([f["flat_core_mean_by_shape"][shape] for f in per_flat]))
            * factor
            for shape in SHAPES
        },
    }
    objectives = {
        shape: legacy._load_target_objective(shape, plates_dir) for shape in SHAPES
    }
    method = config["candidate"]["method"]
    records: list[dict[str, Any]] = []
    for row in manifest["frames"]:
        label = row["label"]
        matched: tuple[str, str] | None = None
        for shape in SHAPES:
            for method_label in (method, "transfer"):
                if label.startswith(f"{shape}_{method_label}_"):
                    matched = (shape, method_label)
                    break
            if matched is not None:
                break
        if matched is None:
            continue
        shape, method_label = matched
        frame_path = Path(row["path"])
        if not frame_path.is_absolute():
            frame_path = capture_dir / frame_path
        frame = np.load(frame_path, allow_pickle=False)
        metrics = legacy._group_metrics(frame, camera_xy, objectives[shape],
                                        frozen, shape)
        records.append({
            "label": label, "shape": shape, "method": method_label,
            "frozen": {key: metrics[key] for key in FROZEN_METRICS},
            "diagnostics": {key: metrics[key] for key in metrics if key not in FROZEN_METRICS},
        })
    medians: dict[str, dict[str, float]] = {}
    for shape in SHAPES:
        for label in (method, "transfer"):
            rows = [r["frozen"] for r in records if r["shape"] == shape and r["method"] == label]
            if not rows:
                raise ValueError(f"缺少采集帧：{shape}_{label}")
            medians[f"{shape}_{label}"] = {
                key: float(np.median([r[key] for r in rows])) for key in FROZEN_METRICS
            }
    wins = {
        shape: _joint_win(medians[f"{shape}_{method}"], medians[f"{shape}_transfer"])
        for shape in SHAPES
    }
    return {
        "stage": "analyze",
        "evidence_class": "archived_or_new_measured_capture",
        "capture_dir": str(capture_dir),
        "frozen_config_sha256": _sha256_file(frozen_cfg_path),
        "records": records,
        "group_medians": medians,
        "group_joint_win": wins,
        "pass": all(wins.values()),
        "note": "扣台基/扣零级等诊断量只作并列记录，不参与三指标联胜裁定。",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[
        "preflight", "simulate", "build-plan", "analyze", "execute",
    ])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--fault", default="none",
                        choices=["none", "saturation", "exposure", "drift", "probe"])
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device-release", action="store_true")
    parser.add_argument("--confirm", default="")
    args = parser.parse_args(argv)

    config_path = _resolve(args.config)
    if config_path.is_file():
        config = _load_json(config_path)
    elif args.config == DEFAULT_CONFIG:
        config = copy.deepcopy(DEFAULT_CONFIG_SPEC)
    else:
        print(f"[error] 配置缺失：{config_path}", file=sys.stderr)
        return 2
    config["_config_path"] = str(config_path)
    out = _resolve(args.out)

    if args.command == "preflight":
        status = preflight(config)
        _write_json(out / "preflight.json", status)
        print(f"verdict={status['verdict']} blockers={status['blockers']}")
        return 0 if status["verdict"] == "GO" else 1

    if args.command == "simulate":
        status = simulate(config, out, args.fault)
        _write_json(out / f"simulate_{args.fault}.json", status)
        print(f"fault={args.fault} behaviour_ok={status['behaviour_ok']} "
              f"observed_stop={status['observed_stop']}")
        return 0 if status["behaviour_ok"] else 1

    if args.command == "build-plan":
        try:
            status = build_plan(config, out)
        except ValueError as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 1
        _write_json(out / "build_plan.json", status["status"])
        print(f"plan={status['plan']} sha256={status['sha256']}")
        return 0

    if args.command == "analyze":
        if args.capture_dir is None:
            print("[error] analyze 需要 --capture-dir", file=sys.stderr)
            return 2
        result = analyze(args.capture_dir.resolve(), config)
        target = out / "analysis.json"
        _write_json(target, result)
        print(f"pass={result['pass']} out={target}")
        return 0 if result["pass"] else 1

    status = preflight(config)
    if not (args.execute and args.device_release and args.confirm == "RUN"):
        print("execute 被拒：须同时给出 --execute --device-release --confirm RUN", file=sys.stderr)
        return 2
    if status["blockers"]:
        print("execute 被拒：前置门禁未通过：" + ",".join(status["blockers"]), file=sys.stderr)
        return 1
    print("冻结协议命令：")
    for command in status["commands"]:
        print("  " + command)
    print("本入口不采集；上机由冻结后端命令执行，自动停止条件见 preflight.json。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
