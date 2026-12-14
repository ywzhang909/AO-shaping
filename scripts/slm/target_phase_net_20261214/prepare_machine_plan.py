from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from loguru import logger


def checked_record(path: Path, expected: str | None = None) -> str:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"输入文件哈希不符：{path}")
    return actual


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    network = json.loads((args.network / "manifest.json").read_text(encoding="utf-8"))
    transfer = json.loads((args.transfer / "manifest.json").read_text(encoding="utf-8"))
    geometry = transfer["geometry"]
    net_geometry = network["meta"]["geometry"]
    for name in ("target_centre_xy", "target_side_px"):
        if geometry[name] != net_geometry[name]:
            raise ValueError(f"网络与迁移盘几何不一致：{name}")
    plates = {}
    for shape in ("cross", "star"):
        for method in ("net", "net_tto"):
            records = network["per_shape"][shape][method]
            gray = Path(records["gray993"]["path"])
            phase = Path(records["phase_rad"]["path"])
            plates[f"{shape}_{method}"] = {
                "gray_path": str(gray.resolve()),
                "gray_sha256": checked_record(gray, records["gray993"]["sha256"]),
                "phase_path": str(phase.resolve()),
                "phase_sha256": checked_record(phase, records["phase_rad"]["sha256"]),
            }
        gray = args.transfer / f"{shape}_transfer_gray993.npy"
        phase = args.transfer / f"{shape}_transfer_phase_rad.npy"
        final = args.transfer / f"{shape}_final_phase_rad.npy"
        if final.read_bytes() != phase.read_bytes():
            raise ValueError(f"迁移final别名不一致：{shape}")
        plates[f"{shape}_transfer"] = {
            "gray_path": str(gray.resolve()),
            "gray_sha256": checked_record(gray, transfer["files"][gray.name]["sha256"]),
            "phase_path": str(phase.resolve()),
            "phase_sha256": checked_record(
                phase, transfer["files"][phase.name]["sha256"]
            ),
            "final_identical_bytes": True,
            "optimizer_source": "target_phase_predict_20261211._run_transfer;60steps",
        }
    plan = {
        "geometry": geometry,
        "plates": plates,
        "candidate_exposures_ms": [1.1, 1.2, 1.3, 1.4],
        "flat_exposure_ms": 0.034,
        "gate": {"window_peak_min": 2000, "window_peak_max": 3600, "saturated_px": 0},
        "preferred_margin": {"window_peak_min": 2050, "window_peak_max": 3450},
        "geometry_annotation_correction": (
            "原600px离轴为标注错误：600px是目标边长；固定中心(1654.8,1107.1)"
            "相对历史冻结零级(1234,1106)约421px，不改任何相位或原始数据。"
            "当日零级峰位另由本次flat实测，实际位移按该峰位重新记录。"
        ),
        "frozen_metric_source": "scripts/slm/target_phase_bench_capture_20261209.py::_group_metrics",
        "target_source": str(args.transfer.resolve()),
        "network_manifest_sha256": checked_record(args.network / "manifest.json"),
        "transfer_manifest_sha256": checked_record(args.transfer / "manifest.json"),
        "ladder_role": "候选曝光筛选专用，禁止进入正式指标或联合判定",
        "formal_repeats": 5,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("六盘来源和几何核对通过：{}", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
