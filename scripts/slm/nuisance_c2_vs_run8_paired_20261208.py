# -*- coding: utf-8 -*-
"""C2 vs run8 同口径配对离线比较（只读既有数据，2026-12-08）。

Lead 裁决 B：C2 冻结判负保持，做离线差异归因，不重启硬件、不改门禁。
本脚本只做**一张配对表**与差异分解，不产出任何新的验收结论。

同口径的含义
------------
两次采集都用 `scripts/slm/direction_amplitude_abba_analysis_20261201.py` 判读，
窗口同为 `64@[582,520]`、模板降采样因子同为 2（run8 帧 972×1296 是 run7 半幅；
C2 帧也是 972×1296），two_pi_gray 同为 993、grid 同为 128、SLM #1、12 bit。

输出
----
`data/analysis/nuisance_recapture_c1_c4_20261208/c2_vs_run8_paired.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "analysis" / "nuisance_recapture_c1_c4_20261208"
C2_JSON = OUT_DIR / "c2_frozen_analysis.json"
R8_JSON = OUT_DIR / "run8_frozen_analysis_same_scale.json"
C2_DIR = REPO_ROOT / "data" / "capture" / "nuisance_c2_direction_20261208T081809Z"
R8_DIR = REPO_ROOT / "data" / "capture" / "run8_e1e2e3_20261207T130948Z"
C1_DIR = REPO_ROOT / "data" / "capture" / "nuisance_c1_flat_20261208T070500Z"
OUT_JSON = OUT_DIR / "c2_vs_run8_paired.json"

WINDOW_Y0 = 520
WINDOW_X0 = 582
WINDOW_CROP = 64


def _index(doc: dict[str, Any]) -> dict[tuple[str, float], dict[str, Any]]:
    table: dict[tuple[str, float], dict[str, Any]] = {}
    for block in doc["directions"]:
        for amp in block["amps"]:
            table[(str(block["name"]), float(amp["amp_rad"]))] = amp
    return table


def _block_rows(amp: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for block in amp.get("blocks", []):
        rows.append(
            {
                "block": int(block["block"]),
                "cosine": float(block["cosine_vs_predicted"]),
                "beta": float(block["beta"]),
                "beta_ci": [float(block["beta_ci_low"]), float(block["beta_ci_high"])],
                "beta_ci_state": str(block["beta_ci_state"]),
                "template_gate": (block.get("template_gate") or {}).get("state"),
                "diff_snr": float(block["diff_snr"]),
                "diff_rms": float(block["diff_rms"]),
                "noise_rms": float(block["noise_rms"]),
            }
        )
    return rows


def _capture_facts(run_dir: Path) -> dict[str, Any]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    exposures = [round(float(row["exposure_ms"]), 6) for row in manifest]
    histogram: dict[str, int] = {}
    for value in exposures:
        histogram[str(value)] = histogram.get(str(value), 0) + 1
    return {
        "dir": str(run_dir),
        "exposure_lock_ms": config.get("exposure_lock_ms"),
        "exposure_seed_policy": config.get("exposure_seed_policy"),
        "exposure_histogram": histogram,
        "n_probes": len(manifest),
        "n_stable_false": int(sum(1 for row in manifest if not row.get("stable"))),
        "stable_false_labels": [
            str(row["label"]) for row in manifest if not row.get("stable")
        ],
        "saturation_pixels_total": int(
            sum(int(row.get("saturation_pixels") or 0) for row in manifest)
        ),
        "two_pi_values": sorted({float(row["slm_physical_two_pi_gray"]) for row in manifest}),
        "wavelength_nm": sorted({float(row["slm_wavelength_nm"]) for row in manifest}),
        "grid": config.get("grid"),
        "bit_depth": config.get("bit_depth"),
        "settle_gate": config.get("settle_gate"),
        "peak_range": [
            min(float(r["peak"]) for r in manifest),
            max(float(r["peak"]) for r in manifest),
        ],
        "per_label_exposure": {
            str(row["label"]): float(row["exposure_ms"]) for row in manifest
        },
    }


def _flat_light_stats(run_dir: Path, label: str) -> dict[str, Any] | None:
    """零相位探针在窗口内的峰值与总能量，作为光路亮度证据。"""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    row = next((r for r in manifest if str(r["label"]) == label), None)
    if row is None:
        return None
    with np.load(run_dir / str(row["file"])) as state:
        stack = np.asarray(state["raw_frames"], dtype=np.float64)
    window = (
        stack[
            :,
            WINDOW_Y0 : WINDOW_Y0 + WINDOW_CROP,
            WINDOW_X0 : WINDOW_X0 + WINDOW_CROP,
        ]
        / float(row["exposure_ms"])
    )
    median = np.median(window, axis=0)
    return {
        "label": label,
        "exposure_ms": float(row["exposure_ms"]),
        "window_peak_counts_per_ms": float(median.max()),
        "window_sum_counts_per_ms": float(median.sum()),
        "frames": int(stack.shape[0]),
    }


def main() -> int:
    c2_doc = json.loads(C2_JSON.read_text(encoding="utf-8"))
    r8_doc = json.loads(R8_JSON.read_text(encoding="utf-8"))
    c2_table = _index(c2_doc)
    r8_table = _index(r8_doc)

    pairs = []
    for key in sorted(c2_table):
        left, right = c2_table[key], r8_table.get(key)
        if right is None:
            continue
        pairs.append(
            {
                "direction": key[0],
                "amp_rad": key[1],
                "c2": {
                    "cosine_median": float(left["cosine_median"]),
                    "beta_median": float(left["beta_median"]),
                    "snr_median": float(left["snr_median"]),
                    "two_block_cosine": float(left["two_block_cosine"]),
                    "two_block_rms_ratio": float(left["two_block_rms_ratio"]),
                    "encoding_compression_factor": float(left["encoding_compression_factor"]),
                    "blocks": _block_rows(left),
                },
                "run8": {
                    "cosine_median": float(right["cosine_median"]),
                    "beta_median": float(right["beta_median"]),
                    "snr_median": float(right["snr_median"]),
                    "two_block_cosine": float(right["two_block_cosine"]),
                    "two_block_rms_ratio": float(right["two_block_rms_ratio"]),
                    "encoding_compression_factor": float(right["encoding_compression_factor"]),
                    "blocks": _block_rows(right),
                },
                "delta_cosine": float(right["cosine_median"] - left["cosine_median"]),
                "delta_beta": float(right["beta_median"] - left["beta_median"]),
            }
        )

    drift_units_note = (
        "位移以判读窗口内的 native CCD 像元计。C2 与 run8 帧都是 972x1296"
        "（run7 1944x2592 的 1/2），窗口 64@[582,520] 是冻结设计 128@[1164,1040] 的"
        "精确半幅、无插值。故 C2 与 run8 的 px 彼此可比；但与 run7 全分辨率下的 px "
        "不可直接互换（run7 的 1 px 等于此处的 2 px）。"
    )

    document = {
        "schema": "c2_vs_run8_paired/1",
        "generated_at_utc_note": "离线只读；不占设备、不改门禁、不改采集文件",
        "inputs": {
            "c2_analysis": str(C2_JSON),
            "run8_analysis_same_scale": str(R8_JSON),
        },
        "same_scale_settings": {
            "window_origin_xy": [WINDOW_X0, WINDOW_Y0],
            "crop": WINDOW_CROP,
            "template_downsample": 2,
            "downsample_mode": "mean",
            "full_scale": float(c2_doc["full_scale"]),
            "encoding_max_gray": int(c2_doc["slm_encoding"]["encoding_max_gray"]),
            "physical_two_pi_gray": float(c2_doc["slm_encoding"]["physical_two_pi_gray"]),
        },
        "thresholds": c2_doc["thresholds"],
        "capture_facts": {
            "c2": _capture_facts(C2_DIR),
            "run8": _capture_facts(R8_DIR),
        },
        "reference_drift": {
            "c2": {
                "worst_shift_px": float(c2_doc["reference_drift"]["worst_shift_px"]),
                "ok": bool(c2_doc["reference_drift"]["drift_ok"]),
                "units_note": drift_units_note,
            },
            "run8": {
                "worst_shift_px": float(r8_doc["reference_drift"]["worst_shift_px"]),
                "ok": bool(r8_doc["reference_drift"]["drift_ok"]),
                "entries": [
                    {"label": str(e["label"]), "shift_px": float(e["shift_px"])}
                    for e in r8_doc["reference_drift"].get("entries", [])
                ],
                "units_note": drift_units_note,
            },
        },
        "flat_light_window_stats": {
            "c2_reference_start": _flat_light_stats(C2_DIR, "reference_start"),
            "run8_reference_start": _flat_light_stats(R8_DIR, "reference_start"),
            "c1_reference_start": _flat_light_stats(C1_DIR, "reference_start"),
        },
        "paired": pairs,
    }
    OUT_JSON.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'dir':4s}{'amp':>6s}{'C2cos':>8s}{'R8cos':>8s}{'C2beta':>8s}{'R8beta':>8s}{'C2snr':>7s}{'R8snr':>7s}")
    for item in pairs:
        print(
            f"{item['direction']:4s}{item['amp_rad']:6.3f}"
            f"{item['c2']['cosine_median']:8.4f}{item['run8']['cosine_median']:8.4f}"
            f"{item['c2']['beta_median']:8.4f}{item['run8']['beta_median']:8.4f}"
            f"{item['c2']['snr_median']:7.2f}{item['run8']['snr_median']:7.2f}"
        )
    print(
        "drift C2", round(document["reference_drift"]["c2"]["worst_shift_px"], 4),
        document["reference_drift"]["c2"]["ok"],
        "| run8", round(document["reference_drift"]["run8"]["worst_shift_px"], 4),
        document["reference_drift"]["run8"]["ok"],
    )
    for tag in ("c2", "run8"):
        facts = document["capture_facts"][tag]
        print(tag, "exposure", facts["exposure_histogram"], "stable_false", facts["n_stable_false"])
    for tag, stats in document["flat_light_window_stats"].items():
        print("flat", tag, stats)
    print(f"written {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())