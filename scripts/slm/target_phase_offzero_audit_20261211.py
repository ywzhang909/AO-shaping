"""复核本次原生全幅帧、哈希与冻结口径；不访问设备。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.slm.target_phase_inversion_bench_capture_20261211 import _group_metrics, _load_target_objective


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repair-shape-metadata", action="store_true",
                        help="保留原清单后修正 shape 名称覆盖数组尺寸的元数据错误；不修改 npy")
    args = parser.parse_args()
    manifest = json.loads((args.run / "capture_manifest.json").read_text(encoding="utf-8"))
    raw = json.loads((args.run / "raw_manifest.json").read_text(encoding="utf-8"))
    if args.repair_shape_metadata:
        corrections = []
        for name, document, key in (("capture_manifest.json", manifest, "frames"),
                                    ("raw_manifest.json", raw, "raw_files")):
            backup = args.run / (name + ".before_shape_repair")
            if backup.exists():
                raise FileExistsError(backup)
            for row in document[key]:
                if isinstance(row["shape"], str):
                    path = args.run / row["path"]
                    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                        raise ValueError(f"原文件哈希不符，禁止修复: {path}")
                    arr = np.load(path, allow_pickle=False)
                    corrections.append({"manifest": name, "path": row["path"],
                                        "before": row["shape"], "after": list(arr.shape)})
                    row["target_shape"] = row["shape"]
                    row["shape"] = list(arr.shape)
            backup.write_bytes((args.run / name).read_bytes())
            (args.run / name).write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.run / "shape_metadata_corrections.json").write_text(json.dumps(corrections, ensure_ascii=False, indent=2), encoding="utf-8")
    checks = []
    sensor_frames = []
    for row in raw["raw_files"]:
        path = args.run / row["path"]
        arr = np.load(path, allow_pickle=False)
        ok = (hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
              and list(arr.shape) == row["shape"] and str(arr.dtype) == row["dtype"])
        if row["role"] != "phase_command":
            ok = ok and arr.shape == (1944, 2592) and arr.dtype == np.dtype("uint16")
            sensor_frames.append({"label": row["label"], "shape": list(arr.shape),
                                  "dtype": str(arr.dtype), "peak": int(arr.max()),
                                  "saturation_px": int((arr >= 4095).sum())})
        checks.append({"path": row["path"], "ok": bool(ok)})
    recomputed = {}
    if manifest.get("plan_results"):
        plates = Path(manifest["plates_dir"])
        xy = np.load(plates / "camera_xy.npy")
        for shape, result in manifest["plan_results"].items():
            obj = _load_target_objective(shape, plates)
            recomputed[shape] = {}
            for variant in ("zero", "transfer", "inversion"):
                frame = np.load(args.run / result[variant]["rel_path"])
                metrics = _group_metrics(frame, xy, obj, manifest["frozen_denominators"], shape)
                recomputed[shape][variant] = metrics
                for metric in ("ee_roi", "cv", "target_pearson"):
                    checks.append({"path": f"{shape}/{variant}/{metric}",
                                   "ok": bool(np.isclose(metrics[metric], result[variant]["metrics"][metric], rtol=1e-12))})
    summary = {"mode": manifest["mode"], "raw_ok": sum(c["ok"] for c in checks[:len(raw["raw_files"])]),
               "raw_bad": sum(not c["ok"] for c in checks[:len(raw["raw_files"])]),
               "checks": checks, "sensor_frames": sensor_frames, "recomputed": recomputed, "verdicts": manifest.get("verdicts"),
               "stop_reason": manifest.get("stop_reason"), "complete": bool(manifest.get("verdicts"))}
    (args.run / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(not all(c["ok"] for c in checks))


if __name__ == "__main__":
    raise SystemExit(main())
