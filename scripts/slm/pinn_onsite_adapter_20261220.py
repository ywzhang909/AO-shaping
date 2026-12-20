"""PINN 相位 → 面板灰度盘 → 实机采集 → 冻结三指标评估的样板脚本（2026-12-20）。

本脚本分四个阶段：

* ``generate``：把上游 PINN 的 ``phi``（1000×1000）缩放为 240×240 控制网格，
  用 12-14 冻结链路的 ``to_panel`` + ``gray993`` 编码成 1200×1920 灰度盘；
  上游 npz / 权重 SHA256 锁定，输出 manifest 与六盘预注册 plan。
* ``check``：校验生成盘的 shape/dtype/SHA256 与灰度→相位解码往返误差。
* ``capture``：只做 plan 校验 + 设备锁只读检查 + 命令构造；默认 dry-run，
  不获取锁、不打开 SDK。真正执行需要显式 ``--execute --device-release --confirm RUN``
  且逐项前置门（含六步光路探测探针盘）齐备。
* ``evaluate``：复用 ``legacy._freeze_denominators`` / ``legacy._group_metrics``
  与 12-14 冻结口径，对任意 capture 目录复算未扣减三指标；对 12-14 黄金样本
  强制与 ``analysis_v4.json`` 逐位比对。

关于目标映射：issue-269 明确列出四个独立目标（上游 DT 字母、上游星形、主仓库
十字、主仓库星形）。本样板只生成上游 DT / 星形的 PINN 相位盘；**不把上游 DT
映射到冻结 cross 槽位**。上游目标的 600px 映射掩膜须在采集前另行冻结并登记
SHA256，本脚本不伪造掩膜、不改写任何冻结判据。

所有 numpy 运算用 ``.venv\\Scripts\\python.exe`` 运行。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS_SLM = ROOT / "scripts" / "slm"
for _p in (ROOT, SRC, SCRIPTS_SLM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ao_shaping.algorithm.signal_processing.multishape_objective import (
    ShapeObjective,
)
from ao_shaping.tools.slm.transfer.capture import to_panel
from scripts.slm import target_phase_inversion_bench_capture_20261211 as legacy
from target_phase_net_20261214 import export_plates

GRID = 240
PANEL_SHAPE = (1200, 1920)
GRAY_FOR_2PI = 993.0
UPSTREAM_DIR = ROOT / "data" / "debug" / "pinn_upstream_repro_20261216"
FROZEN_BASE = ROOT / "data" / "debug" / "target_phase_net_machine_20261214" / "comparison_v4"
FROZEN_PLAN_PATH = FROZEN_BASE / "comparison_plan_v4.json"
FORMAL_CAPTURE = FROZEN_BASE / "formal_capture"
FROZEN_ANALYSIS = FORMAL_CAPTURE / "analysis_v4.json"
DUMP_PLATES = ROOT / "dump" / "data_debug" / "target_phase_adapt_20261214" / "phases_20261214"
OUT_DIR = ROOT / "data" / "debug" / "pinn_onsite_adapter_20261220"

#: 上游权重与 npz 的 SHA256 锁定（summary.json 中的作者权重 SHA）。
TARGET_SPECS: dict[str, dict[str, str]] = {
    "dt": {
        "npz": str(UPSTREAM_DIR / "dt_pretrained.npz"),
        "npz_sha256": "fabb5fbd87c8a8d3e878f731edcd06e8611151eff907e2fd5d81ed7103ea3f9e",
        "weights_sha256": "8861bf5ecfc3f2f039448d3a47a308de9108b4874b1f61d988d16f047985691a",
        "upstream_image": "images/DT.png",
    },
    "star": {
        "npz": str(UPSTREAM_DIR / "star_pretrained.npz"),
        "npz_sha256": "6887b5420a4003ac071a221cc2915112ea08b715f197a692bc8a46bb4c73bc0f",
        "weights_sha256": "ddd3fee364f46d8a55164205794410b5ef259701cd0411002f797683fcd282b8",
        "upstream_image": "images/star.png",
    },
}

#: 在盘冻结灰盘；cross_net / star_net 灰盘已缺失，禁止引用。
ON_DISK_PLATES: dict[str, dict[str, str]] = {
    "cross_transfer": {
        "gray_path": str(ROOT / "data" / "debug" / "target_phase_tool_20261211" / "phases" / "cross_transfer_gray993.npy"),
        "gray_sha256": "25ffe48b63e42a33f2c457458c3d55a64f3a11398da5a3131a878e4addc63526",
        "phase_path": str(DUMP_PLATES / "cross_transfer_phase_rad.npy"),
        "phase_sha256": "ec8b607b6c25d819",
        "target": "cross",
    },
    "star_transfer": {
        "gray_path": str(ROOT / "data" / "debug" / "target_phase_tool_20261211" / "phases" / "star_transfer_gray993.npy"),
        "gray_sha256": "2e31e7ac53a317ab4d1c187657b97be984cdab1fdc4c920750e1fe42201eb085",
        "phase_path": str(DUMP_PLATES / "star_transfer_phase_rad.npy"),
        "phase_sha256": "1aa5e29f89269e7c",
        "target": "star",
    },
    "cross_net_tto": {
        "gray_path": str(FROZEN_BASE / "network_plates_v4" / "cross" / "net_tto_gray993.npy"),
        "gray_sha256": "80de947485d7",
        "phase_path": str(DUMP_PLATES / "cross_inverted_phase_rad.npy"),
        "phase_sha256": "73523b2d39b6cfb7",
        "target": "cross",
    },
    "star_net_tto": {
        "gray_path": str(FROZEN_BASE / "network_plates_v4" / "star" / "net_tto_gray993.npy"),
        "gray_sha256": "5d05f17af00f",
        "phase_path": str(DUMP_PLATES / "star_inverted_phase_rad.npy"),
        "phase_sha256": "4d7e456634d870ce",
        "target": "star",
    },
}
EXCLUDED_PLATES = ("cross_net", "star_net")
GOLD_METHODS = ("net", "net_tto", "transfer")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    """复用 12-14 文件记录：字节 SHA + 数组 shape/dtype。"""
    return export_plates.file_record(Path(path))


def require_sha(path: Path, expected: str, label: str) -> str:
    if not Path(path).exists():
        raise FileNotFoundError(f"{label} 不存在：{path}")
    actual = sha256(path)
    if not actual.startswith(expected):
        raise ValueError(f"{label} SHA256 不符：{actual[:16]} 不以 {expected} 开头：{path}")
    return actual


def zoom_to_grid(phi: np.ndarray, grid: int = GRID) -> np.ndarray:
    """1000×1000 上游 phi → grid×grid 控制网格（order=3, mode=nearest）。"""
    arr = np.asarray(phi, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"上游 phi 必须是方阵，得到 {arr.shape}")
    factor = float(grid) / float(arr.shape[0])
    out = np.asarray(zoom(arr, factor, order=3, mode="nearest"), dtype=np.float64)
    if out.shape != (grid, grid):
        raise ValueError(f"缩放后网格 {out.shape} 不是 {(grid, grid)}")
    return np.ascontiguousarray(out)


def encode_plate(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """控制网格 → 面板弧度（float64）+ 993 灰度盘（uint16）。"""
    panel = np.ascontiguousarray(to_panel(grid), dtype=np.float64)
    if panel.shape != PANEL_SHAPE:
        raise ValueError(f"面板展开得到 {panel.shape}，应为 {PANEL_SHAPE}")
    gray = export_plates.gray993(panel)
    if gray.shape != PANEL_SHAPE or gray.dtype != np.dtype("uint16"):
        raise ValueError(f"灰度盘格式不符：{gray.shape} {gray.dtype}")
    return panel, gray


def panel_to_control(panel: np.ndarray) -> np.ndarray:
    """面板弧度 → 控制网格（与 12-14 ``to_panel`` 平铺语义互逆）。"""
    arr = np.asarray(panel, dtype=np.float64)
    if arr.shape != PANEL_SHAPE:
        raise ValueError(f"面板形状不符：{arr.shape}")
    pitch = 1920 // GRID
    ctrl = np.zeros((GRID, GRID), dtype=np.float64)
    rows = min(arr.shape[0] // pitch, GRID)
    ctrl[:rows] = arr[::pitch, ::pitch][:rows]
    return np.ascontiguousarray(ctrl)


def wrap_error(a: np.ndarray, b: np.ndarray) -> float:
    """环绕相位差的最大绝对值（rad）。"""
    d = np.remainder(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) + np.pi, 2 * np.pi) - np.pi
    return float(np.abs(d).max())


def plate_dir(target: str, out: Path = OUT_DIR) -> Path:
    return out / "plates" / f"{target}_pinn"


def generate(targets: list[str], out: Path) -> dict[str, Any]:
    """离线生成 PINN 灰度盘 + manifest + 六盘预注册 plan。"""
    out.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Any] = {}
    for target in targets:
        spec = TARGET_SPECS.get(target)
        if spec is None:
            raise ValueError(f"未知目标：{target}")
        npz_path = Path(spec["npz"])
        require_sha(npz_path, spec["npz_sha256"], f"{target} npz")
        summary = json.loads((UPSTREAM_DIR / "summary.json").read_text(encoding="utf-8"))
        weight_sha = summary["results"][target]["pretrained"]["weights_sha256"]
        if weight_sha != spec["weights_sha256"]:
            raise ValueError(f"{target} 权重 SHA256 与锁定值不符：{weight_sha}")

        with np.load(npz_path, allow_pickle=False) as z:
            phi = z["phi"]
        grid = zoom_to_grid(phi)
        panel, gray = encode_plate(grid)
        decoded = panel_to_control(gray.astype(np.float64) * (2 * np.pi / GRAY_FOR_2PI))
        err = wrap_error(decoded[:150], grid[:150])
        if err > (2 * np.pi / GRAY_FOR_2PI) + 1e-9:
            raise ValueError(f"{target} 灰度解码往返误差 {err:.6f} rad 超过量化上限")

        dest = plate_dir(target, out)
        dest.mkdir(parents=True, exist_ok=True)
        arrays = {
            "grid_240.npy": grid,
            "phase_rad.npy": panel,
            "gray993.npy": gray,
        }
        records: dict[str, Any] = {}
        for name, arr in arrays.items():
            path = dest / name
            np.save(path, arr, allow_pickle=False)
            records[name] = file_record(path)
        generated[target] = {
            "npz_sha256": sha256(npz_path),
            "weights_sha256": weight_sha,
            "upstream_image": spec["upstream_image"],
            "files": records,
            "decode_roundtrip_max_error_rad": err,
            "decode_control_rows": 150,
        }

    plan = build_plan(generated, out)
    manifest = {
        "schema": "pinn-onsite-adapter/v1",
        "generated_utc": now_utc(),
        "upstream_commit": "fc0339866bbe3dac3ad537e3c2ead5230476296f",
        "chain": "phi(1000x1000) -> zoom(order=3,mode=nearest) -> 240x240 -> to_panel -> gray993",
        "gray_for_2pi": GRAY_FOR_2PI,
        "targets": generated,
        "plan_path": str(plan),
        "plan_sha256": sha256(plan),
        "note": (
            "仅生成相位盘；上游 DT/星形的 600px 映射掩膜须在采集前冻结并登记 SHA256，"
            "本脚本不伪造掩膜。DT 字母不映射到冻结 cross 槽位（issue-269 四目标）。"
        ),
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"generate 完成：{len(generated)} 个 PINN 盘，plan={plan}")
    return manifest


def build_plan(generated: dict[str, Any], out: Path) -> Path:
    """复用 12-14 冻结几何构造六盘 plan；只引用存在的盘。"""
    frozen = json.loads(FROZEN_PLAN_PATH.read_text(encoding="utf-8"))
    plates: dict[str, Any] = {}
    for target in generated:
        label = f"{target}_pinn"
        dest = plate_dir(target, out)
        rec = generated[target]["files"]
        plates[label] = {
            "gray_path": str(dest / "gray993.npy"),
            "gray_sha256": rec["gray993.npy"]["sha256"],
            "phase_path": str(dest / "phase_rad.npy"),
            "phase_sha256": rec["phase_rad.npy"]["sha256"],
            "target": target,
        }
    for label, spec in ON_DISK_PLATES.items():
        gray_path = Path(spec["gray_path"])
        phase_path = Path(spec["phase_path"])
        if not gray_path.exists() or not phase_path.exists():
            raise FileNotFoundError(f"在盘冻结盘缺失：{label}")
        plates[label] = {
            "gray_path": str(gray_path),
            "gray_sha256": require_sha(gray_path, spec["gray_sha256"], f"{label} gray"),
            "phase_path": str(phase_path),
            "phase_sha256": require_sha(phase_path, spec["phase_sha256"], f"{label} phase"),
            "target": spec["target"],
        }
    if len(plates) != 6:
        raise ValueError(f"六盘 plan 要求恰好 6 盘，得到 {len(plates)}")
    plan = {
        "schema": "pinn-onsite-adapter/plan-v1",
        "status": "PRE_REGISTRATION_DRAFT",
        "device_release": False,
        "generated_utc": now_utc(),
        "geometry": frozen["geometry"],
        "candidate_exposures_ms": frozen["candidate_exposures_ms"],
        "flat_exposure_ms": 0.022,
        "gate": {"window_peak_min": 2000, "window_peak_max": 3600, "saturated_px": 0},
        "preferred_margin": {"window_peak_min": 2050, "window_peak_max": 3450},
        "plates": plates,
        "excluded_plates": list(EXCLUDED_PLATES),
        "excluded_reason": "cross_net / star_net 灰盘缺失，禁止引用",
        "target_mapping": {
            "dt_pinn": "上游 DT 字母（issue-269 独立目标，非冻结 cross）",
            "star_pinn": "上游星形（issue-269 独立目标，非主仓库 star）",
            "cross_transfer": "主仓库十字",
            "star_transfer": "主仓库星形",
            "cross_net_tto": "主仓库十字",
            "star_net_tto": "主仓库星形",
        },
        "target_masks_pending": ["dt", "star"],
        "frozen_chain_reference": (
            "scripts/slm/target_phase_net_20261214/machine_capture_v4.py:compare; "
            "scripts/slm/target_phase_inversion_bench_capture_20261211.py:_freeze_denominators/_group_metrics"
        ),
    }
    path = out / "comparison_plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def check(plan_path: Path, out: Path) -> dict[str, Any]:
    """校验生成盘与 plan：shape/dtype/SHA/解码往返 + 缺失盘门禁。"""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    result: dict[str, Any] = {"plan": str(plan_path), "plates": {}, "pass": True}
    if len(plan.get("plates", {})) != 6:
        raise ValueError("六盘 plan 要求恰好 6 盘")
    if any(name in plan["plates"] for name in EXCLUDED_PLATES):
        raise ValueError("plan 引用了缺失的 cross_net / star_net 灰盘")
    for label, item in plan["plates"].items():
        gray_path, phase_path = Path(item["gray_path"]), Path(item["phase_path"])
        gray_rec = file_record(gray_path)
        phase_rec = file_record(phase_path)
        ok = (
            gray_rec["sha256"].startswith(item["gray_sha256"])
            and phase_rec["sha256"].startswith(item["phase_sha256"])
            and gray_rec["shape"] == list(PANEL_SHAPE)
            and gray_rec["dtype"] == "uint16"
            and phase_rec["shape"] == list(PANEL_SHAPE)
            and phase_rec["dtype"] == "float64"
        )
        entry: dict[str, Any] = {"gray": gray_rec, "phase": phase_rec, "pass": bool(ok)}
        if label.endswith("_pinn"):
            ctrl = panel_to_control(np.load(phase_path, allow_pickle=False))
            gray = np.load(gray_path, allow_pickle=False)
            decoded = panel_to_control(gray.astype(np.float64) * (2 * np.pi / GRAY_FOR_2PI))
            err = wrap_error(decoded[:150], ctrl[:150])
            entry["decode_roundtrip_max_error_rad"] = err
            entry["pass"] = bool(ok and err <= (2 * np.pi / GRAY_FOR_2PI) + 1e-9)
        result["plates"][label] = entry
        result["pass"] = bool(result["pass"] and entry["pass"])
    check_path = out / "check.json"
    check_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"check {'PASS' if result['pass'] else 'FAIL'}：{check_path}")
    return result


def freeze_one(flat: np.ndarray, xy: np.ndarray, spot: Any, args: Any,
               objectives: dict[str, ShapeObjective]) -> dict[str, Any]:
    """逐帧冻结分母：与 legacy._freeze_denominators 同口径，目标可任意命名。"""
    total = float(np.asarray(flat, dtype=np.float64).sum())
    cx, cy = float(spot.centroid_x), float(spot.centroid_y)
    sampled = legacy._sample_window(flat, xy)
    means: dict[str, float] = {}
    for shape, objective in objectives.items():
        core_vals = sampled[objective.core]
        if core_vals.size == 0:
            raise ValueError(f"{shape}: 冻结核心掩膜为空")
        value = float(core_vals.mean())
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{shape}: 平场核心均值非法 {value}")
        means[shape] = value
    return {
        "total_energy": total,
        "flat_core_mean_by_shape": means,
        "flat_centroid_xy": [cx, cy],
        "zero_order_radius_px": float(args.zero_order_radius),
        "dark_level_estimated": legacy._corner_dark_level(flat),
    }


def load_frozen_ex(capture: Path, factor: float, plates_dir: Path,
                   objectives: dict[str, ShapeObjective]) -> tuple[dict[str, Any], dict[str, Any]]:
    """从三帧平场冻结分母；口径与 analyze_machine_v4.load_frozen 一致。"""
    args = SimpleNamespace(
        zero_order_radius=40.0,
        plates_dir=str(plates_dir),
        target_centre=(1654.8, 1107.1),
        target_side=600.0,
    )
    xy_path = plates_dir / "camera_xy.npy"
    xy = np.load(xy_path, allow_pickle=False)
    rows = json.loads((capture / "capture_manifest.json").read_text(encoding="utf-8"))
    flat_paths = [Path(r["path"]) for r in rows["frames"] if r["label"].startswith("flat_")]
    if len(flat_paths) != 3:
        raise ValueError("v4 平场门禁帧必须恰好 3 帧")
    per_frame = []
    for p in flat_paths:
        path = p if p.is_absolute() else ROOT / p
        arr = np.load(path, allow_pickle=False)
        per_frame.append(freeze_one(arr, xy, legacy._measure_spot(arr), args, objectives))
    frozen = {
        "total_energy": float(np.median([f["total_energy"] for f in per_frame])) * factor,
        "flat_core_mean_by_shape": {
            shape: float(np.median([f["flat_core_mean_by_shape"][shape] for f in per_frame])) * factor
            for shape in objectives
        },
        "flat_centroid_xy": list(np.median(
            np.asarray([f["flat_centroid_xy"] for f in per_frame], dtype=np.float64), axis=0)),
        "zero_order_radius_px": 40.0,
        "dark_level_estimated": float(np.median(
            [f["dark_level_estimated"] for f in per_frame])) * factor,
    }
    provenance = {
        "camera_xy_path": str(xy_path),
        "camera_xy_sha256": sha256(xy_path),
        "plates_dir": str(plates_dir),
        "flat_frame_sha256": [sha256(p if p.is_absolute() else ROOT / p) for p in flat_paths],
        "extrapolation_factor": factor,
    }
    return frozen, provenance


def joint_win(candidate: dict[str, float], reference: dict[str, float]) -> bool:
    return bool(
        candidate["ee_roi"] > reference["ee_roi"]
        and candidate["cv"] < reference["cv"]
        and candidate["target_pearson"] > reference["target_pearson"]
    )


def median_of(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.median([r["metrics"][key] for r in rows]))


def evaluate(capture: Path, plates_dir: Path, out: Path,
             targets: dict[str, Path] | None = None) -> dict[str, Any]:
    """用冻结口径复算三指标；对黄金样本强制逐位比对。"""
    capture = Path(capture).resolve()
    plates_dir = Path(plates_dir).resolve()
    cfg = json.loads((capture / "frozen_config.json").read_text(encoding="utf-8"))
    factor = float(cfg["flat_extrapolation_factor"])
    exposure, flat_exp = float(cfg["exposure_ms"]), float(cfg["flat_exposure_ms"])
    if abs(factor - exposure / flat_exp) > 1e-9 * max(1.0, factor):
        raise ValueError(f"冻结系数 {factor} 与 E_new/E_flat_new={exposure / flat_exp} 不一致")

    xy = np.load(plates_dir / "camera_xy.npy", allow_pickle=False)
    if targets is None:
        targets = {s: plates_dir / f"target_{s}.npy" for s in ("cross", "star")}
    objectives = {s: ShapeObjective(np.load(Path(p), allow_pickle=False)) for s, p in targets.items()}
    frozen, provenance = load_frozen_ex(capture, factor, plates_dir, objectives)

    rows = json.loads((capture / "capture_manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    sha_count = sha_bad = 0
    for row in rows["frames"]:
        label = row["label"]
        path = Path(row["path"])
        path = path if path.is_absolute() else ROOT / path
        if label.startswith(("flat_", "flatlin_")) or "_" not in label:
            continue
        actual = sha256(path)
        sha_count += 1
        sha_bad += int(actual != row["sha256"])
        shape = "cross" if label.startswith("cross_") else "star"
        method = label.rsplit("_", 1)[0].split("_", 1)[1]
        repeat = int(label.rsplit("_", 1)[1])
        if shape not in objectives:
            raise ValueError(f"帧 {label} 的目标 {shape} 没有冻结掩膜")
        frame = np.load(path, allow_pickle=False)
        metrics = legacy._group_metrics(frame, xy, objectives[shape], frozen, shape)
        records.append({
            "label": label, "shape": shape, "method": method, "repeat": repeat,
            "exposure_ms": row["exposure_ms"], "sha256": actual, "metrics": metrics,
        })

    methods = tuple(m for m in GOLD_METHODS if any(r["method"] == m for r in records))
    grouped = {m: [r for r in records if r["method"] == m] for m in methods}
    medians = {m: {k: median_of(grouped[m], k) for k in ("ee_roi", "cv", "target_pearson")} for m in methods}
    reference = medians.get("transfer")
    group_joint_win = {m: joint_win(medians[m], reference) for m in methods if m != "transfer" and reference}
    pair_index = {(r["shape"], r["repeat"]): r for r in grouped.get("transfer", [])}
    instance_wins: dict[str, Any] = {}
    for method in methods:
        if method == "transfer":
            continue
        pairs = []
        for r in grouped[method]:
            ref = pair_index.get((r["shape"], r["repeat"]))
            if ref is None:
                continue
            pairs.append({
                "label": r["label"],
                "win": joint_win(r["metrics"], ref["metrics"]),
                "ee_up": bool(r["metrics"]["ee_roi"] > ref["metrics"]["ee_roi"]),
                "cv_down": bool(r["metrics"]["cv"] < ref["metrics"]["cv"]),
                "pearson_up": bool(r["metrics"]["target_pearson"] > ref["metrics"]["target_pearson"]),
            })
        instance_wins[method] = {
            "total": len(pairs), "joint_wins": sum(p["win"] for p in pairs),
        }

    result: dict[str, Any] = {
        "capture_dir": str(capture),
        "config_sha256": sha256(capture / "frozen_config.json"),
        "exposure_ms": exposure,
        "flat_exposure_ms": flat_exp,
        "extrapolation_factor": factor,
        "frozen_denominators": frozen,
        "provenance": provenance,
        "metric_source": cfg.get("metric_source"),
        "negative_result_disclosure": (
            "分子帧曝光 E_new 与平场分母曝光 E_flat_new 不同；"
            "分母由 E_flat_new 线性外推到 E_new，未做背景扣除。"
        ),
        "sha_verify": {"count": sha_count, "bad": sha_bad},
        "group_medians": medians,
        "group_joint_win": group_joint_win,
        "instance_joint_wins": instance_wins,
        "records": records,
    }
    gold_check = compare_gold(result)
    result["gold_check"] = gold_check
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "analysis_recomputed.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger_print(f"evaluate 写出 {result_path}；gold_check={gold_check['status']}")
    if gold_check["status"] == "FAIL":
        raise ValueError("黄金样本复算与 analysis_v4.json 不一致：" + json.dumps(gold_check, ensure_ascii=False))
    return result


def compare_gold(result: dict[str, Any]) -> dict[str, Any]:
    """12-14 黄金样本强制逐位比对；非黄金样本返回 SKIP。"""
    if not FROZEN_ANALYSIS.exists() or Path(result["capture_dir"]) != FORMAL_CAPTURE:
        return {"status": "SKIP", "reason": "非 12-14 黄金样本"}
    gold = json.loads(FROZEN_ANALYSIS.read_text(encoding="utf-8"))
    diffs: list[str] = []
    for key in ("exposure_ms", "flat_exposure_ms", "extrapolation_factor"):
        if result[key] != gold[key]:
            diffs.append(f"{key}: {result[key]} != {gold[key]}")
    for method in GOLD_METHODS:
        for metric in ("ee_roi", "cv", "target_pearson"):
            a, b = result["group_medians"][method][metric], gold["group_medians"][method][metric]
            if a != b:
                diffs.append(f"{method}.{metric}: {a!r} != {b!r}")
    if result["group_joint_win"] != gold["group_joint_win"]:
        diffs.append("group_joint_win 不一致")
    if result["sha_verify"] != gold["sha_verify"]:
        diffs.append("sha_verify 不一致")
    for key in ("total_energy", "zero_order_radius_px", "flat_centroid_xy"):
        if result["frozen_denominators"][key] != gold["frozen_denominators"][key]:
            diffs.append(f"frozen.{key} 不一致")
    for shape in ("cross", "star"):
        a = result["frozen_denominators"]["flat_core_mean_by_shape"][shape]
        b = gold["frozen_denominators"]["flat_core_mean_by_shape"][shape]
        if a != b:
            diffs.append(f"frozen.flat_core_mean.{shape}: {a!r} != {b!r}")
    return {
        "status": "PASS" if not diffs else "FAIL",
        "compared": "analysis_v4.json group_medians / group_joint_win / sha_verify / frozen_denominators",
        "diffs": diffs,
    }


def capture_status(plan_path: Path, execute: bool, device_release: bool, confirm: str) -> dict[str, Any]:
    """只读校验 plan + 设备锁，构造 12-14 冻结链命令；默认不占设备。"""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan.get("device_release") is not False:
        raise ValueError("plan 必须保持 device_release=false，由用户显式放行")
    if len(plan.get("plates", {})) != 6:
        raise ValueError("六盘 plan 要求恰好 6 盘")
    for label, item in plan["plates"].items():
        gray_path = Path(item["gray_path"])
        if not gray_path.exists() or not sha256(gray_path).startswith(item["gray_sha256"]):
            raise ValueError(f"盘 {label} 缺失或 SHA 不符")
    from ao_shaping.tools.kernels.device_mutex import DeviceLock

    lock = DeviceLock.default("bench")
    status = {
        "plan": str(plan_path),
        "plan_sha256": sha256(plan_path),
        "lock_held": bool(lock.is_locked()),
        "lock_holder": lock.holder() if lock.is_locked() else None,
        "device_release": device_release,
        "execute": execute,
        "confirm": confirm,
        "commands": [],
        "blockers": [],
    }
    py = sys.executable
    probe_dir = OUT_DIR / "probe_observe"
    formal_dir = OUT_DIR / "formal_capture"
    status["commands"] = [
        f"{py} scripts/slm/target_phase_net_20261214/machine_capture.py observe --out {probe_dir} "
        f"--probe-gray <FROZEN_PROBE_GRAY> --probe-grid <FROZEN_PROBE_GRID>",
        f"{py} scripts/slm/target_phase_net_20261214/machine_capture_v4.py compare --out {formal_dir} "
        f"--plan {plan_path} --flat-exposure-ms 0.022 --repeats 5",
    ]
    status["blockers"].append("六步光路探测探针盘（probe_plate/gray993.npy、model_phase.npy）当前缺失，须先行恢复")
    if status["lock_held"]:
        status["blockers"].append(f"设备锁被占用：{status['lock_holder']}")
    if execute:
        if not device_release or confirm != "RUN":
            status["blockers"].append("实机执行需同时提供 --device-release 与 --confirm RUN")
        status["status"] = "BLOCKED" if status["blockers"] else "READY"
    else:
        status["status"] = "DRY_RUN"
    return status


def logger_print(message: str) -> None:
    from loguru import logger

    logger.info(message)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    p_gen = sub.add_parser("generate", help="离线生成 PINN 灰度盘 + plan")
    p_gen.add_argument("--targets", nargs="+", default=["dt", "star"], choices=list(TARGET_SPECS))
    p_gen.add_argument("--out", type=Path, default=OUT_DIR)

    p_check = sub.add_parser("check", help="校验盘与 plan")
    p_check.add_argument("--plan", type=Path, default=OUT_DIR / "comparison_plan.json")
    p_check.add_argument("--out", type=Path, default=OUT_DIR)

    p_capture = sub.add_parser("capture", help="plan 校验 + 设备只读检查 + 命令构造（默认 dry-run）")
    p_capture.add_argument("--plan", type=Path, default=OUT_DIR / "comparison_plan.json")
    p_capture.add_argument("--execute", action="store_true")
    p_capture.add_argument("--device-release", action="store_true")
    p_capture.add_argument("--confirm", default="")

    p_eval = sub.add_parser("evaluate", help="冻结三指标复算")
    p_eval.add_argument("--capture-dir", type=Path, default=FORMAL_CAPTURE)
    p_eval.add_argument("--plates-dir", type=Path, default=DUMP_PLATES)
    p_eval.add_argument("--out", type=Path, default=OUT_DIR / "evaluation")
    p_eval.add_argument("--targets-json", type=Path, default=None,
                        help="可选：目标名 → 401×401 掩膜 npy 路径的 JSON")

    args = parser.parse_args(argv)
    if args.stage == "generate":
        generate(args.targets, args.out)
    elif args.stage == "check":
        result = check(args.plan, args.out)
        return 0 if result["pass"] else 1
    elif args.stage == "capture":
        status = capture_status(args.plan, args.execute, args.device_release, args.confirm)
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0 if status["status"] != "BLOCKED" else 2
    elif args.stage == "evaluate":
        targets = None
        if args.targets_json is not None:
            targets = {k: Path(v) for k, v in json.loads(
                Path(args.targets_json).read_text(encoding="utf-8")).items()}
        evaluate(args.capture_dir, args.plates_dir, args.out, targets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
