"""构建正向传播模型评估用的只读派生数据集。

输入为 2026-12-22 三次真实采集的原始 ``manifest.json``、灰度面板与相机帧；
输出仅写入 ``data/debug/forward_model_20261222/dataset/``，不触碰原始目录，
不导入设备驱动，不获取设备锁。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from skimage.transform import resize

from scripts.forward_model_20261222 import run_meta

ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data" / "debug" / "sim2f_issue272_onsite_20261222"
OUT_ROOT = ROOT / "data" / "debug" / "forward_model_20261222" / "dataset"

TWO_PI_GRAY = 993
CCD_CY = 1118
CCD_CX = 1374
CCD_CROP = 128
PUPIL_CX = 1011
PUPIL_CY = 489
PUPIL_SPAN = 520
PHASE_SIZE = 128
FULL_H = 96
FULL_W = 128

DOMAINS: dict[str, str] = {
    "A": "capture_20261222T141240Z",
    "B": "capture_20261222T131233Z",
    "C": "capture_20261222T0836Z",
}
DOMAINS_ALL: tuple[str, ...] = ("A", "B", "C", "D")
D_DOMAIN = ROOT / "data" / "debug" / "model_in_loop_hw_sweep" / "20261019_105952"


def sha256_file(path: Path) -> str:
    """Return the SHA256 of a file, streaming in binary mode."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def panel_inputs(gray: np.ndarray, phase: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Convert a panel command to the two frozen input representations."""
    if phase is None:
        phase_full = (2.0 * np.pi * gray.astype(np.float64) / TWO_PI_GRAY).astype(np.float32)
    else:
        phase_full = phase.astype(np.float32)
    pupil = phase_full[
        PUPIL_CY - PUPIL_SPAN // 2 : PUPIL_CY + PUPIL_SPAN // 2,
        PUPIL_CX - PUPIL_SPAN // 2 : PUPIL_CX + PUPIL_SPAN // 2,
    ]
    pupil_small = resize(pupil, (PHASE_SIZE, PHASE_SIZE), order=1, anti_aliasing=True, preserve_range=True)
    full_small = resize(phase_full, (FULL_H, FULL_W), order=1, anti_aliasing=True, preserve_range=True)
    return pupil_small.astype(np.float32), full_small.astype(np.float32)


def normalized_crop(frame: np.ndarray, center_yx: tuple[int, int]) -> np.ndarray:
    """Background-subtracted, sum-normalized frozen CCD crop."""
    cy, cx = center_yx
    crop = frame[
        cy - CCD_CROP // 2 : cy + CCD_CROP // 2,
        cx - CCD_CROP // 2 : cx + CCD_CROP // 2,
    ].astype(np.float32)
    crop = np.clip(crop - float(np.median(frame)), 0.0, None)
    total = float(crop.sum())
    if total <= 0:
        raise ValueError("empty CCD crop after background subtraction")
    return crop / total


def load_domain(domain: str) -> dict[str, Any]:
    """Load one capture domain into arrays plus per-frame metadata."""
    folder = RAW_ROOT / DOMAINS[domain]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    phases: list[np.ndarray] = []
    fulls: list[np.ndarray] = []
    images: list[np.ndarray] = []
    for frame in manifest["frames"]:
        gray_file = frame.get("gray_file")
        frame_file = frame.get("frame_file")
        if not gray_file or not frame_file:
            continue
        if not (folder / gray_file).exists() or not (folder / frame_file).exists():
            continue
        phase_file = frame.get("phase_file")
        phase = None
        if phase_file:
            phase = np.load(folder / phase_file)
        gray = np.load(folder / gray_file)
        pupil, full = panel_inputs(gray, phase)
        image = normalized_crop(np.load(folder / frame_file), (CCD_CY, CCD_CX))
        phases.append(pupil)
        fulls.append(full)
        images.append(image)
        spec = frame.get("spec") or {}
        records.append(
            {
                "domain": domain,
                "frame_index": int(frame["index"]),
                "group": str(spec.get("group", "unknown")),
                "probe_id": spec.get("probe_id"),
                "gray_sha256": frame["gray_sha256"],
                "frame_sha256": frame["frame_sha256"],
                "exposure_ms": float(
                    frame.get("exposure_ms", manifest.get("exposure_ms_readback", 0.1))
                ),
                "peak": int(frame.get("peak", frame.get("frame_max", -1))),
                "saturated_pixels": int(frame.get("saturated_pixels", -1)),
            }
        )
    return {
        "phase_pupil": np.stack(phases),
        "phase_full": np.stack(fulls),
        "image": np.stack(images),
        "records": records,
        "manifest_sha256": sha256_file(folder / "manifest.json"),
    }


def load_domain_d() -> dict[str, Any]:
    """Load the 2026-10-19 real sweep as the cross-date domain."""
    paths = sorted(D_DOMAIN.glob("*.pkl"))
    with paths[0].open("rb") as fh:
        records_raw = pickle.load(fh)
    centers = np.array(
        [[float(r["centroid_y"]), float(r["centroid_x"])] for r in records_raw.values()]
    )
    center = (int(round(float(np.median(centers[:, 0])))), int(round(float(np.median(centers[:, 1])))))
    phases: list[np.ndarray] = []
    fulls: list[np.ndarray] = []
    images: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for index, raw in sorted(records_raw.items()):
        phase = np.asarray(raw["_phase"])
        pupil, full = panel_inputs(np.zeros_like(phase, dtype=np.uint16), phase)
        image = normalized_crop(np.asarray(raw["_img"]), center)
        phases.append(pupil)
        fulls.append(full)
        images.append(image)
        records.append(
            {
                "domain": "D",
                "frame_index": int(index),
                "group": "cross_date_sweep",
                "probe_id": int(index),
                "gray_sha256": hashlib.sha256(phase.tobytes()).hexdigest(),
                "frame_sha256": hashlib.sha256(np.asarray(raw["_img"]).tobytes()).hexdigest(),
                "exposure_ms": 0.1,
                "mode_id": float(raw.get("mode_id", -1.0)),
                "coefficient": float(raw["coefficient"]),
            }
        )
    return {
        "phase_pupil": np.stack(phases),
        "phase_full": np.stack(fulls),
        "image": np.stack(images),
        "records": records,
        "manifest_sha256": sha256_file(paths[0]),
        "ccd_center_yx": list(center),
    }


def main() -> None:
    """Build and persist all domains in one reproducible pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS_ALL))
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "frozen_protocol": "data/debug/forward_model_20261222/plan.md",
        "device_free": True,
        "constants": {
            "two_pi_gray": TWO_PI_GRAY,
            "ccd_center_yx": [CCD_CY, CCD_CX],
            "ccd_crop": CCD_CROP,
            "pupil_center_xy": [PUPIL_CX, PUPIL_CY],
            "pupil_span": PUPIL_SPAN,
            "phase_size": PHASE_SIZE,
            "full_size": [FULL_H, FULL_W],
        },
    }
    for domain in args.domains:
        payload[domain] = load_domain_d() if domain == "D" else load_domain(domain)
        print(f"{domain}: {len(payload[domain]['records'])} frames")
    np.savez_compressed(
        OUT_ROOT / "dataset.npz",
        **{
            f"{d}_{key}": payload[d][key]
            for d in args.domains
            for key in ("phase_pupil", "phase_full", "image")
        },
    )
    meta = {
        k: v
        for k, v in payload.items()
        if k not in ("phase_pupil", "phase_full", "image")
    }
    meta.update(run_meta.record(OUT_ROOT / "dataset.npz", OUT_ROOT / "dataset_meta.json"))
    (OUT_ROOT / "dataset_meta.json").write_text(
        json.dumps(
            meta,
            ensure_ascii=False,
            indent=2,
            default=lambda obj: obj.tolist() if hasattr(obj, "tolist") else str(obj),
        ),
        encoding="utf-8",
    )
    print(f"written: {OUT_ROOT / 'dataset.npz'}")


if __name__ == "__main__":
    main()
