# -*- coding: utf-8 -*-
"""SiSPRNet 下一轮机上对照入口（离线准备 / 自检 / 受控实机）。

本脚本只负责把 SiSPRNet 离线产物变成可审计的机上对照输入，并在实机前设置
硬门禁。它不替代已有的公平对照采集程序：实机采集与分析复用
``scripts/slm/target_phase_bench_verify_20261210.py`` 的冻结分母、三指标联合
判定、探针/漂移/饱和自动停手与设备锁流程。

三个子命令：

``prepare``（默认，离线）
    只读封存相位盘与冻结权重，生成 transfer 与 sisprnet 两块相位灰度盘及
    manifest/config。所有输出在 ``data/debug/sisprnet_bench_next_20261222/``。
    不开 SLM/CCD/激光，不取设备锁，不碰设备序列号。

``self-test``（离线）
    用既有对照程序的 stub 设备跑一遍采集→分析链路，验证冻结分母、文件命名、
    相位盘互异与三指标联合裁定可运行；产物标注 ``dry_run=true``，不是实测证据。

``device``（实机，默认禁用）
    必须同时给出 ``--device-released``。若 SiSPRNet 冻结门未通过，直接拒绝，
    不导入驱动、不取锁、不写采集证据。门通过后才转交既有采集程序。

口径约束
--------
* SiSPRNet 输出是 *替代式设计*（surrogate design），不是拟合相位，不得据此
  宣称整形质量；``design_is_surrogate=true`` 与 ``shaping_quality_claim=false``
  写入 manifest 与配置。
* 真实 transfer 基线来自 ``phases/{shape}_final.npz::panel_phase``；既有
  ``run_20261210T020143Z/plan_a/*_3_transfer.npy`` 是 32 级 blaze 几何对照，
  不得作为 transfer 基线。
* 冻结判定只用 EE_ROI（全帧 E(0) 分母）/ 核心区 CV / 目标 Pearson 三指标
  联合裁定；扣台基与扣零级只作诊断，不翻案。
* 目标与光瞳坐标均按 CCD 语义；不为网络 256 输入把 CCD +x 当成 SLM +x。

用法::

    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\sisprnet_bench_next_20261222.py prepare
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\sisprnet_bench_next_20261222.py self-test
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\sisprnet_bench_next_20261222.py dry-run
    .venv\\Scripts\\python.exe scripts\\phase_retrieval\\sisprnet_bench_next_20261222.py device --device --device-released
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from ml.phase_retrieval import sim_verdict, wrap_phase
from ml.phase_retrieval.adapters import SISPRNET_INPUT_GRID, SiSPRNetAdapter
from ml.phase_retrieval.registry import (
    EFFECTIVE_FRCM_MAX,
    EFFECTIVE_MAE_MAX,
    EFFECTIVE_SSIM_MIN,
)
from ao_shaping.tools.slm.transfer.capture import to_panel

TASK_DIR = ROOT / "data/debug/sisprnet_bench_next_20261222"
CONFIG_PATH = TASK_DIR / "config.json"
PLATES_DIR = TASK_DIR / "plates"
ADAPTED_ROOT = TASK_DIR / "plates_for_verify"
REPRO = ROOT / "data/debug/yan2026_phase_retrieval/repro/phasegan/sisprnet"
BENCH_ROOT = ROOT / "data/debug/target_phase_bench_capture_20261209"
TARGETS_DIR = BENCH_ROOT / "phases"
VERIFY_SCRIPT = ROOT / "scripts/slm/target_phase_bench_verify_20261210.py"

SHAPES = ("cross", "star")
SIDES = ("transfer", "sisprnet")
GRID_FOR_PANEL = 384  # 1920/384=5、1200/5=240，可直接平铺到物理面板
PANEL_H, PANEL_W = 1200, 1920
TWO_PI_GRAY_1064 = 993


class BenchPreflightError(RuntimeError):
    """门禁 / 输入校验失败；实机路径必须停手。"""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _adaptive_resize(array: np.ndarray, size: int) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(array, dtype=np.float32))
    return torch.nn.functional.interpolate(
        tensor[None, None], size=(size, size), mode="bilinear",
        align_corners=False,
    ).squeeze().numpy()


def gate_status() -> dict[str, Any]:
    verdict = sim_verdict("sisprnet").to_dict()
    return {
        "algorithm": "sisprnet",
        "passed": bool(verdict["passed"]),
        "metrics": {
            key: float(verdict[key]) for key in ("mae", "ssim", "frcm")
        },
        "thresholds": {
            "mae_max": EFFECTIVE_MAE_MAX,
            "ssim_min": EFFECTIVE_SSIM_MIN,
            "frcm_max": EFFECTIVE_FRCM_MAX,
        },
        "note": (
            "冻结三项必须同时满足；未通过时 device 子命令拒绝实机，"
            "prepare/self-test 仍可离线运行以准备下一轮"
        ),
    }


def default_config() -> dict[str, Any]:
    return {
        "task": "sisprnet_next_round_bench_20261222",
        "created_at_utc": _utc(),
        "scope": "single_model_sisprnet_surrogate_design",
        "offline_only_until_gate_passes": True,
        "frozen_gate": gate_status(),
        "shapes": list(SHAPES),
        "sides": list(SIDES),
        "canonical_plate_names": [
            f"{shape}_{side}_gray993.npy" for shape in SHAPES for side in SIDES
        ],
        "verify_slot_alias": {
            "inverted": "sisprnet_surrogate_design",
            "reason": (
                "既有公平对照采集程序固定使用 transfer/inverted 两个槽位；"
                "本轮第二侧实际为 SiSPRNet 替代式设计，经过别名目录传入，"
                "其内容与来源在 manifest 中独立标注，绝不称为反演相位"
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
        "design_semantics": {
            "design_is_surrogate": True,
            "shaping_quality_claim": False,
            "network_input_grid": SISPRNET_INPUT_GRID,
            "resample_chain": "221x221 target -> 256x256 -> 384x384 -> 1200x1920 panel",
        },
        "true_transfer_source": "phases/{shape}_final.npz::panel_phase",
        "disallowed_transfer_source": (
            "run_20261210T020143Z/plan_a/*_3_transfer.npy 是 32 级 blaze 几何对照"
        ),
        "frozen_verdict": {
            "metrics": ["ee_roi", "core_area_cv", "target_pearson"],
            "ee_roi_denominator": "全帧 E(0)，采集开始时冻结，不回退",
            "core_cv_denominator": "各形状 objective.core 掩膜内平场均值",
            "joint_rule": "三指标同时达标方可判定；扣减口径不翻案",
        },
        "device_preconditions": [
            "冻结门禁三项同时通过",
            "--device 与 --device-released 同时给出",
            "输出目录为空，不覆盖既有证据",
            "权威台架锁获取成功且 bench.lock 哨兵未变",
            "设备序列号与既有对照程序固化值一致",
            "相位盘 sha256 与 manifest 一致且四盘互异",
        ],
        "auto_stop_conditions": [
            "门禁未过 / 缺 --device-released",
            "锁失败或并发哨兵变化",
            "探针曝光超出 0.01–2.0 ms 或峰值越界",
            "回位平场漂移超过 15 px",
            "样本饱和或相位盘 sha256 漂移",
            "采集未标记 capture_complete=true 时拒绝分析",
        ],
        "outputs": {
            "plates": str(PLATES_DIR.relative_to(ROOT)),
            "adapted_plates": str(ADAPTED_ROOT.relative_to(ROOT)),
            "self_test": "data/debug/sisprnet_bench_next_20261222/self_test_<UTC>/",
            "device_run": "data/debug/sisprnet_bench_next_20261222/device_<UTC>/",
        },
    }


def prepare() -> int:
    if not (REPRO / "weights.pth").is_file():
        raise BenchPreflightError(f"缺少冻结权重：{REPRO / 'weights.pth'}")
    state = torch.load(REPRO / "weights.pth", map_location="cpu", weights_only=True)
    adapter = SiSPRNetAdapter(weights=state, device="cpu")
    adapter._build()  # 严格加载，缺层立即失败

    PLATES_DIR.mkdir(parents=True, exist_ok=True)
    entries: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for shape in SHAPES:
        npz_path = TARGETS_DIR / f"{shape}_final.npz"
        with np.load(npz_path, allow_pickle=True) as z:
            panel_rad = np.asarray(z["panel_phase"], dtype=np.float64)
            target = np.asarray(z["target"], dtype=np.float32)
        if panel_rad.shape != (PANEL_H, PANEL_W):
            raise BenchPreflightError(f"相位盘尺寸异常：{npz_path}")
        transfer_gray = _gray993(panel_rad)
        transfer_path = PLATES_DIR / f"{shape}_transfer_gray993.npy"
        np.save(transfer_path, transfer_gray, allow_pickle=False)

        resized = _adaptive_resize(target, SISPRNET_INPUT_GRID)
        design = adapter.design_phase(resized)
        if not (design.meta["design_is_surrogate"] is True
                and design.meta["shaping_quality_claim"] is False):
            raise BenchPreflightError("SiSPRNet 替代式设计元数据缺失")
        design_grid = _adaptive_resize(
            wrap_phase(design.phase), GRID_FOR_PANEL
        )
        sisprnet_panel = to_panel(design_grid.astype(np.float64))
        sisprnet_gray = _gray993(sisprnet_panel)
        sisprnet_path = PLATES_DIR / f"{shape}_sisprnet_gray993.npy"
        np.save(sisprnet_path, sisprnet_gray, allow_pickle=False)

        for side, path, source in (
            ("transfer", transfer_path, "transfer_optimizer_final_panel_phase"),
            ("sisprnet", sisprnet_path, "sisprnet_surrogate_design"),
        ):
            entries[path.name] = {
                "sha256": _sha(path),
                "source": source,
                "target_shape": shape,
                "dtype": str(np.load(path).dtype),
                "shape": [PANEL_H, PANEL_W],
                "gray_min": int(np.load(path).min()),
                "gray_max": int(np.load(path).max()),
                "design_is_surrogate": side == "sisprnet",
                "shaping_quality_claim": False,
            }
        provenance[shape] = {
            "target_npz": str(npz_path.relative_to(ROOT)),
            "target_npz_sha256": _sha(npz_path),
            "target_shape": list(target.shape),
            "design_phase_min_max_rad": [
                float(design.phase.min()), float(design.phase.max())
            ],
            "design_phase_std_rad": float(design.phase.std()),
            "transfer_panel_min_max_rad": [
                float(panel_rad.min()), float(panel_rad.max())
            ],
        }

    if len({e["sha256"] for e in entries.values()}) != len(entries):
        raise BenchPreflightError("相位盘 sha256 重复，无法做公平对照")
    manifest = {
        "task": "sisprnet_next_round_bench_20261222",
        "generated_at_utc": _utc(),
        "offline_prepare": True,
        "device_access": "none",
        "files": entries,
        "provenance": provenance,
        "frozen_gate": gate_status(),
        "note": (
            "transfer 来自真实迁移优化相位；sisprnet 为替代式设计，"
            "两者均非扣减口径，不参与相位重建 MAE/SSIM/FRCM 判定"
        ),
    }
    _write_json(PLATES_DIR / "manifest.json", manifest)
    config = default_config()
    config["prepared_at_utc"] = _utc()
    config["plate_manifest_sha256"] = _sha(PLATES_DIR / "manifest.json")
    _write_json(CONFIG_PATH, config)
    print(f"prepared {len(entries)} plates at {PLATES_DIR.relative_to(ROOT)}")
    print(f"config: {CONFIG_PATH.relative_to(ROOT)}")
    print(f"gate passed={config['frozen_gate']['passed']}")
    return 0


def _load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise BenchPreflightError(f"缺少配置，请先运行 prepare：{CONFIG_PATH}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _load_verify_module() -> Any:
    if not VERIFY_SCRIPT.is_file():
        raise BenchPreflightError(f"缺少既有公平对照程序：{VERIFY_SCRIPT}")
    spec = importlib.util.spec_from_file_location(
        "sisprnet_next_verify", VERIFY_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise BenchPreflightError("无法加载既有公平对照程序")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _adapted_plates(tag: str) -> Path:
    """把 sisprnet 盘映射到既有程序的 inverted 槽位，保留来源标注。"""
    src_manifest = json.loads((PLATES_DIR / "manifest.json").read_text(encoding="utf-8"))
    out = ADAPTED_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    adapted: dict[str, Any] = {}
    for shape in SHAPES:
        for side in ("transfer", "sisprnet"):
            src = PLATES_DIR / f"{shape}_{side}_gray993.npy"
            slot = "inverted" if side == "sisprnet" else side
            dst = out / f"{shape}_{slot}_gray993.npy"
            shutil.copyfile(src, dst)
            expected = src_manifest["files"][src.name]
            if _sha(dst) != expected["sha256"]:
                raise BenchPreflightError(f"相位盘复制后 sha256 漂移：{dst}")
            adapted[dst.name] = dict(expected, verify_slot=slot, canonical_file=src.name)
    _write_json(out / "manifest.json", {
        "task": "sisprnet_next_round_bench_20261222",
        "generated_at_utc": _utc(),
        "offline_prepare": True,
        "device_access": "none",
        "alias": {"inverted": "sisprnet_surrogate_design"},
        "files": adapted,
        "frozen_gate": gate_status(),
    })
    return out


def _verify_args_real(module: Any, plates_dir: Path, out_dir: Path) -> Any:
    argv = [
        "capture",
        "--plates-dir", str(plates_dir),
        "--targets-dir", str(TARGETS_DIR),
        "--out-dir", str(out_dir),
        "--repeats", "1",
    ]
    return module._parse_args(argv)


def self_test() -> int:
    config = _load_config()
    if not (PLATES_DIR / "manifest.json").is_file():
        raise BenchPreflightError("相位盘 manifest 缺失，请先运行 prepare")
    module = _load_verify_module()
    tag = f"selftest_{_utc().replace(':', '').replace('-', '')}"
    plates_dir = _adapted_plates(tag)
    out_dir = TASK_DIR / f"self_test_{_utc().replace(':', '').replace('-', '')}"
    out_dir.mkdir(parents=True, exist_ok=False)

    args = module._parse_args([
        "capture",
        "--plates-dir", str(plates_dir),
        "--targets-dir", str(TARGETS_DIR),
        "--out-dir", str(out_dir),
        "--repeats", "1",
        "--dry-run",
    ])
    module._capture(args)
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
                "analysis_mode": analysis.get("analysis_mode"),
                "frozen_e0": analysis.get("frozen_e0"),
                "radii": list(analysis.get("radii", {})),
                "verdict_summary": analysis.get("verdict_summary"),
                "slot_alias": "inverted slot = sisprnet surrogate design",
            }
    report = {
        "generated_at_utc": _utc(),
        "offline": True,
        "device_access": "none; stub devices inside dry-run capture only",
        "run_dir": str(out_dir),
        "plates_dir": str(plates_dir),
        "checks": checks,
        "passed": all(checks.values()),
        "analysis_summary": analysis_summary,
        "note": "自检产物不是实测证据；不得用于判决机上整形质量",
    }
    _write_json(TASK_DIR / "self_test_report.json", report)
    for key, value in checks.items():
        print(f"self-test {key}={value}")
    print(f"self-test passed={report['passed']}")
    print(f"run_dir={out_dir}")
    return 0 if report["passed"] else 3


def device(args: argparse.Namespace) -> int:
    gate = gate_status()  # 实时重读冻结摘要，不信任 prepare 时缓存
    if not gate["passed"]:
        print(
            "拒绝实机：SiSPRNet 冻结门未通过 "
            f"MAE={gate['metrics']['mae']:.6f} "
            f"SSIM={gate['metrics']['ssim']:.6f} "
            f"FRCM={gate['metrics']['frcm']:.6f}"
        )
        print("未导入驱动、未取设备锁、未采集任何帧")
        return 2
    if not args.device_released:
        print("拒绝实机：需要 --device-released 人工放行")
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else (
        TASK_DIR / f"device_{_utc().replace(':', '').replace('-', '')}"
    )
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"拒绝实机：输出目录非空 {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    module = _load_verify_module()
    plates_dir = _adapted_plates(f"device_{_utc().replace(':', '').replace('-', '')}")
    capture_args = _verify_args_real(module, plates_dir, out_dir)
    module._capture(capture_args)
    manifest = json.loads((out_dir / "capture_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("capture_complete"):
        print("采集未完成，拒绝分析")
        return 4
    analysis_args = module._parse_args([
        "analyse", "--run-dir", str(out_dir),
        "--targets-dir", str(TARGETS_DIR),
    ])
    module._analyse_multi(analysis_args, manifest)
    _write_json(out_dir / "entry_record.json", {
        "task": "sisprnet_next_round_bench_20261222",
        "generated_at_utc": _utc(),
        "gate": gate,
        "device_released": True,
        "run_dir": str(out_dir),
        "note": "三指标联合判定；替代式设计不宣称整形质量",
    })
    print(f"device run complete: {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("prepare", help="离线生成相位盘与配置（默认）")
    sub.add_parser("self-test", help="离线 stub 设备自检采集→分析链路")
    dev = sub.add_parser("device", help="受控实机入口（门禁未过时拒绝）")
    dev.add_argument("--device", action="store_true", help="必须与 --device-released 同时给出")
    dev.add_argument("--device-released", action="store_true", help="人工放行声明")
    dev.add_argument("--out-dir", type=Path, default=None)
    sub.add_parser("dry-run", help="打印计划与门禁状态，不触碰设备")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "dry-run"
    if command == "prepare":
        return prepare()
    if command == "self-test":
        return self_test()
    if command == "device":
        if not args.device:
            print("device 子命令需要 --device（仅声明，不自动放行）")
            return 2
        return device(args)
    config = _load_config() if CONFIG_PATH.is_file() else default_config()
    gate = gate_status()
    print(f"command=dry-run gate_passed={gate['passed']}")
    print(f"thresholds={gate['thresholds']}")
    print("offline plan: prepare -> self-test -> (gate must pass) -> device --device --device-released")
    print(f"plates={PLATES_DIR}")
    print("device command after gate passes:")
    print(
        "  .venv\\Scripts\\python.exe scripts\\phase_retrieval\\"
        "sisprnet_bench_next_20261222.py device --device --device-released"
    )
    print("auto-stop:", "；".join(config["auto_stop_conditions"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
