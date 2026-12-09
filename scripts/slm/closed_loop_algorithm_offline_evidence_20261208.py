"""闭环整形测量口径离线修正的证据复现脚本（只读，不接设备）。

用法::

    .venv\\Scripts\\python.exe scripts/dev/closed_loop_algorithm_offline_evidence_20261208.py \
        --out report/shape_trials/closed_loop_algorithm_offline_20261208T113203Z/evidence.json

读取两份历史采集（只读）并打印 F1-F4 的数值证据：

* F1  核查 G1 的 972x1296 帧是否真被旧边长规则误 binning（结论：没有）；
* F2  原生帧饱和占比与 2x2 合并后统计的差异；
* F3  MONO8 目标灰度到 MONO12 raw counts 的换算；
* F4  暗偏置对门禁质心的稀释，以及扣背景/半高权重后的 1 px 响应。

不修改任何数据；不打开 SLM / CCD / 激光。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import shift as nd_shift

from ao_shaping.gui.ccd.beam_quality.analyzer import (
    analyze_frame,
    bin_2x2,
)
from ao_shaping.gui.ccd.beam_quality.exposure_control import target_counts
from ao_shaping.gui.slm.closed_loop_shaping import _centroid

ROOT = Path(__file__).resolve().parents[2]
G1_DIR = ROOT / "data" / "capture" / "closed_loop_shaping_ab_20261207_g1"
RUN8_DIR = ROOT / "data" / "capture" / "run8_e1e2e3_deviceverify_r3_20261208"


def _full_frame_centroid(frame: np.ndarray) -> tuple[float, float]:
    """修正前的口径：全幅强度加权（复现旧行为，仅用于对照）。"""
    total = float(frame.sum())
    ys, xs = np.indices(frame.shape, dtype=np.float64)
    return float((frame * xs).sum() / total), float((frame * ys).sum() / total)


def _f1_g1_shape() -> dict[str, Any]:
    """核查「G1 被误 2x2 binning」这一前提是否成立。"""
    with np.load(G1_DIR / "frames.npz") as data:
        shape = tuple(int(n) for n in data["before"].shape[1:])
    return {
        "frame_shape": list(shape),
        "pixels": int(shape[0] * shape[1]),
        "edge_rule_would_bin": bool(shape[0] > 1080 or shape[1] > 1920),
        "premise_holds": False,
        "note": "972x1296 两个方向都未超过 1080/1920，旧边长规则本来就不 binning",
    }


def _f2_saturation_dilution() -> dict[str, Any]:
    native = np.zeros((16, 16), dtype=np.uint16)
    native[3, 5] = 4095
    native[8:12, 8:12] = 300
    binned = bin_2x2(native)
    return {
        "native_saturated_pixels": int(np.count_nonzero(native >= 4095)),
        "binned_max": float(binned.max()),
        "sat_ratio_from_binned": analyze_frame(binned, full_scale=4095.0).sat_ratio,
        "sat_ratio_with_native_frame": analyze_frame(
            binned, full_scale=4095.0, saturation_img=native
        ).sat_ratio,
    }


def _f3_target_counts() -> dict[str, Any]:
    return {
        "target_mono8": 200.0,
        "mono8_frame_target_counts": target_counts(200.0, 255.0),
        "mono12_frame_target_counts": target_counts(200.0, 4095.0),
        "mono12_target_fraction": target_counts(200.0, 4095.0) / 4095.0,
        "uncorrected_fraction": 200.0 / 4095.0,
    }


def _f4_centroid() -> dict[str, Any]:
    with np.load(RUN8_DIR / "sample_0000.npz") as data:
        frames = np.asarray(data["raw_frames"], dtype=np.float64)
    frame = frames[0]
    background = float(np.median(frame))
    beam_mass_fraction = float(np.clip(frame - background, 0.0, None).sum() / frame.sum())

    base = np.asarray(_centroid(frame))
    moved = nd_shift(frame, (0.5, 1.0), order=3, mode="nearest")
    response = np.asarray(_centroid(moved)) - base
    old_base = np.asarray(_full_frame_centroid(frame))
    old_response = np.asarray(_full_frame_centroid(moved)) - old_base
    jitter = np.asarray([_centroid(f) for f in frames], dtype=np.float64)

    with np.load(G1_DIR / "frames.npz") as data:
        g1_before = np.asarray(data["before"][0], dtype=np.float64)
    g1_old = np.asarray(_full_frame_centroid(g1_before))
    g1_new = np.asarray(_centroid(g1_before))

    return {
        "run8_pedestal_median": background,
        "run8_peak": float(frame.max()),
        "run8_beam_mass_fraction_above_pedestal": beam_mass_fraction,
        "old_centroid_base": old_base.tolist(),
        "new_centroid_base": base.tolist(),
        "old_response_to_1px_shift": old_response.tolist(),
        "new_response_to_1px_shift": response.tolist(),
        "dilution_factor_x": float(old_response[0] / response[0]),
        "new_centroid_jitter_std": jitter.std(axis=0).tolist(),
        "g1_zero_pedestal_old": g1_old.tolist(),
        "g1_zero_pedestal_new": g1_new.tolist(),
        "g1_delta": (g1_new - g1_old).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="写入 JSON 的路径")
    args = parser.parse_args()

    evidence = {
        "F1_g1_binning_trigger": _f1_g1_shape(),
        "F2_native_saturation": _f2_saturation_dilution(),
        "F3_mono8_target_conversion": _f3_target_counts(),
        "F4_gate_centroid_background": _f4_centroid(),
    }
    text = json.dumps(evidence, ensure_ascii=False, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
