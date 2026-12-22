"""#267 y 轴半平面下降沿加密重跑 —— 冻结补记包装脚本（2026-12-16）。

唯一变更：``SWEEP_Y`` 由 ``(420, 1190, 15)`` 加密为 ``(420, 1190, 3)``。
其余全部复用冻结脚本 ``hwverify_halfplane_20261214.py`` 的采集、拟合、判据与判序，
不放宽任何门限（两遍 R 差 ≤4.0 px、两遍 d* 差 ≤4.0 px、C5b ≤10%、曝光 ≤0.1 ms）。

冻结补记：``report/beam-shaping/logs/plans/issue267_halfplane_y_dense_rerun_20261216.md``（绑定 #267）。
既有 ``data/capture/halfplane_boundary_20261215_y/`` 的 hard_fail 证据不覆盖、不翻案。

用法（采前冻结命令）::

    .venv\\Scripts\\python.exe scripts/slm/hwverify_halfplane_y_dense_20261216.py \
        --out data/capture/halfplane_boundary_20261216_y_dense1 \
        --exposure-ms 0.02 --wait-until-idle 900 --post-acquire-delay-s 210 \
        --precheck-manifest data/capture/modulation_precheck_postrotation_20261215/manifest.json

离线自检：加 ``--simulate``（不接设备、不获取 bench.lock）。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FROZEN_SCRIPT = Path(__file__).resolve().parent / "hwverify_halfplane_20261214.py"
ADDENDUM = ROOT / "report/beam-shaping/logs/plans/issue267_halfplane_y_dense_rerun_20261216.md"

# 冻结补记 §2：唯一变更项（均匀网格，仅加密步进，区间不变）
DENSE_SWEEP_Y = (420.0, 1190.0, 3.0)
ORIGINAL_SWEEP_Y = (420.0, 1190.0, 15.0)
DEFAULT_OUT = "data/capture/halfplane_boundary_20261216_y_dense1"

# 冻结补记 §3：不得放宽的门限快照（漂移即拒绝运行）
FROZEN_THRESHOLDS: dict[str, Any] = {
    "TWO_PASS_R_TOL": 4.0,
    "TWO_PASS_DSTAR_TOL": 4.0,
    "FIT_STABILITY_R_TOL": 0.10,
    "FIT_STABILITY_CX_TOL": 40.0,
    "EXPOSURE_CAP_MS": 0.1,
    "CENTRE_PRIOR_TOL": 80.0,
    "MIN_SHIFT_CAM": 150.0,
    "SIGNAL_MIN_RANGE": 500.0,
    "SIGNAL_MIN_SNR": 20.0,
    "MONO_MAX_REVERSAL": 0.10,
    "FIT_MAX_RESID": 0.05,
    "DSTAR_LEVEL_FRAC": 0.05,
    "PERIOD": 32,
    "FIRST_ORDER_HALF": 64,
    "PUPIL_CENTRE_PANEL": (1320.0, 824.5),
}

# 采集前记录项（补记 §4）：平台 / 过渡区点数估计区间（面板 y，px）
PLATEAU_REGION = (420.0, 700.0)
TRANSITION_REGION = (824.5, 1050.0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_module() -> Any:
    """按路径加载冻结脚本（不修改其源文件）。"""
    spec = importlib.util.spec_from_file_location(
        "hwverify_halfplane_20261214_frozen", FROZEN_SCRIPT
    )
    if spec is None or spec.loader is None:  # pragma: no cover - 防御
        raise RuntimeError(f"无法加载冻结脚本: {FROZEN_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_frozen_thresholds(module: Any) -> dict[str, Any]:
    """核对冻结门限未漂移；任何一项不符即拒绝采集。"""
    observed = {name: getattr(module, name) for name in FROZEN_THRESHOLDS}
    for name, expected in FROZEN_THRESHOLDS.items():
        value = observed[name]
        same = (
            tuple(value) == tuple(expected)
            if isinstance(expected, tuple)
            else value == expected
        )
        if not same:
            raise RuntimeError(
                f"冻结门限漂移: {name} 当前={value!r} 冻结={expected!r}，停止采集"
            )
    if tuple(module.SWEEP_Y) != ORIGINAL_SWEEP_Y:
        raise RuntimeError(
            f"冻结脚本 SWEEP_Y 已被改动: {module.SWEEP_Y!r}，与本补记基线不符"
        )
    return observed


def dense_edges() -> np.ndarray:
    lo, hi, step = DENSE_SWEEP_Y
    return np.arange(lo, hi + 1e-9, step)


def region_counts(edges: np.ndarray) -> dict[str, Any]:
    """补记 §4 采集前记录项：平台 / 过渡区覆盖点数。"""
    def _count(region: tuple[float, float]) -> int:
        return int(np.count_nonzero((edges >= region[0]) & (edges <= region[1])))

    return {
        "edge_points_per_pass": int(edges.size),
        "plateau_region_panel_y": list(PLATEAU_REGION),
        "plateau_points": _count(PLATEAU_REGION),
        "transition_region_panel_y": list(TRANSITION_REGION),
        "transition_points": _count(TRANSITION_REGION),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=str, default=DEFAULT_OUT, help="全新输出目录")
    p.add_argument("--simulate", action="store_true", help="离线仿真，不接设备")
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--exposure-ms", type=float, default=0.02)
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    p.add_argument(
        "--precheck-manifest",
        type=str,
        default=str(
            ROOT / "data/capture/modulation_precheck_postrotation_20261215/manifest.json"
        ),
    )
    return p


def guard_out_dir(out_root: Path) -> None:
    """新目录纪律：拒绝写入已存在且非空的目录，避免覆盖既有证据。"""
    if out_root.exists() and any(out_root.iterdir()):
        raise RuntimeError(f"输出目录已存在且非空，拒绝覆盖: {out_root}")


def write_provenance(
    out_root: Path,
    observed_thresholds: dict[str, Any],
    argv: list[str],
    exit_code: int,
) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "halfplane_manifest.json"
    sim_path = out_root / "halfplane_sim.json"
    summary: dict[str, Any] = {}
    if sim_path.exists():
        sim = json.loads(sim_path.read_text(encoding="utf-8"))
        summary = {
            "mode": "simulate",
            "verdict": sim.get("summary", {}).get("verdict"),
            "fails": sim.get("summary", {}).get("fails"),
            "y_all_pass": sim.get("y", {}).get("all_pass"),
            "fit_recovers_planted": sim.get("fit_recovers_planted"),
            "recovered": sim.get("recovered"),
            "sim_sha256": _sha256(sim_path),
        }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        axis = manifest.get("summary", {}).get("axis_status", {}).get("y", {})
        summary = {
            "verdict": manifest.get("summary", {}).get("verdict"),
            "axis_status_y": axis,
            "config_sha256": manifest.get("config_sha256"),
            "manifest_sha256": _sha256(manifest_path),
            "exposure": manifest.get("exposure"),
            "cleanup": manifest.get("cleanup"),
        }
    record = {
        "schema": "halfplane-y-dense-rerun-provenance/1",
        "github_issue": 267,
        "addendum": str(ADDENDUM.relative_to(ROOT)),
        "addendum_sha256": _sha256(ADDENDUM),
        "wrapper_script": str(Path(__file__).resolve().relative_to(ROOT)),
        "wrapper_sha256": _sha256(Path(__file__).resolve()),
        "frozen_script": str(FROZEN_SCRIPT.relative_to(ROOT)),
        "frozen_script_sha256": _sha256(FROZEN_SCRIPT),
        "original_sweep_y": list(ORIGINAL_SWEEP_Y),
        "dense_sweep_y": list(DENSE_SWEEP_Y),
        "only_changed_item": "SWEEP_Y step 15.0 -> 3.0（区间与判据不变）",
        "frozen_thresholds": {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in observed_thresholds.items()
        },
        "precapture_region_counts": region_counts(dense_edges()),
        "frozen_argv": argv,
        "exit_code": int(exit_code),
        "summary": summary,
    }
    path = out_root / "dense_rerun_provenance.json"
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def main() -> int:
    args = build_parser().parse_args()
    module = load_frozen_module()
    observed = check_frozen_thresholds(module)
    out_root = Path(args.out)
    guard_out_dir(out_root)

    # 唯一变更：加密 y 网格（模块全局，采集与仿真同源）
    module.SWEEP_Y = DENSE_SWEEP_Y

    frozen_argv = [
        "--out", str(args.out),
        "--axis", "y",
        "--exposure-ms", str(args.exposure_ms),
        "--wait-until-idle", str(args.wait_until_idle),
        "--post-acquire-delay-s", str(args.post_acquire_delay_s),
        "--precheck-manifest", str(args.precheck_manifest),
    ]
    if args.simulate:
        frozen_argv += ["--simulate", "--seed", str(args.seed)]

    # 让 manifest 记录实际展开的冻结命令，而非包装层参数
    original_argv = sys.argv[:]
    sys.argv = [str(FROZEN_SCRIPT), *frozen_argv]
    try:
        frozen_args = module.build_parser().parse_args(frozen_argv)
        if args.simulate:
            rc = module.run_simulate(frozen_args)
        else:
            rc = module.run_device(frozen_args)
    finally:
        sys.argv = original_argv

    path = write_provenance(out_root, observed, frozen_argv, rc)
    print(f"[dense-rerun] provenance: {path}")
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
