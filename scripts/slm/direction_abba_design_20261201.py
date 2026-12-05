# -*- coding: utf-8 -*-
"""智能采样设计（离线）：用 B-1 实测逐模式差分构造经验响应矩阵，导出探测方向。

背景（2026-12-01）
------------------
``single_mode_abba_sampling_design_20261130.py`` 用**模型**差分响应的 SVD 选方向，
得到 3 个去相关方向。但 B-1 判读显示冻结模型的绝对尺度与符号都不可信
（predicted diff RMS 1–4 counts vs measured 124–1245；β 正负混杂），
按模型范数等化振幅并不等于按器件灵敏度等化。

本脚本改用**实测**响应矩阵 ``D``（7 模式 × 每 rad 的单位曝光差分图）做 SVD：

1. ``D`` 的每行取自 B-1 同一 `(mode, repeat)` 的 ABBA 差分，重复间取中位数，
   全部按 ``counts / exposure_ms`` 归一；
2. 左奇异向量给出器件真正可观测的去相关方向；
3. 振幅按「单位振幅经验响应 RMS」反推，使每个方向的单块差分 RMS 大致相同，
   并夹在 ``[min_amp, max_amp]``（默认 0.03–0.10 rad，落在 B-1 已验证的线性区）；
4. 另外导出模型 SVD 的 u2 作为对照方向（模型方向中唯一经验响应可观者），
   用于验证「模型方向能否迁移到器件」。

输出
----
* ``direction_design.json``：方向系数、振幅、预期差分 RMS/SNR、奇异值谱；
* ``direction_design.npz``：``response_per_rad``、``predicted_diff`` 等大数组，
  供判读脚本直接比对「经验线性预测 vs 实测」，不必重读 B-1 的 168 个 npz。

用法::

    python scripts/slm/direction_abba_design_20261201.py \
        --in data/debug/slm_transfer/b1_single_mode_20261130 \
        --model-design report/shape_trials/single_mode_abba_20261130/abba_sampling_design.json \
        --out-dir report/shape_trials/direction_abba_20261201
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

import single_mode_response_ratio_20261130 as rr

from ao_shaping.utils.image.direction_metrics import cosine, direction_dedup

SCHEMA = "direction_abba_design/1"
LABEL_RE = re.compile(r"^p(\d+)_Z(\d+)_([+-])(\d+(?:\.\d+)?)$")
MODES: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11)
#: B-1 单模探针的施加幅度（rad）；响应矩阵据此归一到「每 rad」。
B1_AMP_RAD = 0.10


def load_probe(row: dict[str, Any], data_dir: Path, x0: int, y0: int) -> tuple[np.ndarray, float]:
    """返回（单位曝光均值图，均值图的逐像素噪声 RMS 中位数）。"""
    with np.load(data_dir / str(row["file"])) as state:
        raw = np.asarray(state["raw_frames"], dtype=np.float64)
    box = raw[:, y0 : y0 + int(rr.CROP), x0 : x0 + int(rr.CROP)] / float(row["exposure_ms"])
    mean = box.mean(axis=0)
    var_of_mean = box.var(axis=0, ddof=1) / box.shape[0]
    return mean, float(np.median(np.sqrt(var_of_mean)))


def probe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if LABEL_RE.match(str(row["label"]))]


def select(
    rows: list[dict[str, Any]], repeat: int, mode: int, sign: str
) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    for row in rows:
        match = LABEL_RE.match(str(row["label"]))
        if match is None:
            continue
        if int(match.group(1)) == repeat and int(match.group(2)) == mode and match.group(3) == sign:
            picked.append(row)
    return picked


def build_response(
    rows: list[dict[str, Any]], data_dir: Path, repeats: int
) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int]]:
    """构造 ``(7, N)`` 经验响应矩阵（counts / exposure_ms per rad）与噪声水平。"""
    xs = np.asarray([float(row["spot_xy"][0]) for row in rows], dtype=np.float64)
    ys = np.asarray([float(row["spot_xy"][1]) for row in rows], dtype=np.float64)
    size = int(rr.CROP)
    x0 = int(round(float(np.median(xs)))) - size // 2
    y0 = int(round(float(np.median(ys)))) - size // 2

    diffs: dict[int, list[np.ndarray]] = {mode: [] for mode in MODES}
    noises: list[float] = []
    for mode in MODES:
        for repeat in range(1, repeats + 1):
            plus = select(rows, repeat, mode, "+")
            minus = select(rows, repeat, mode, "-")
            if len(plus) != 2 or len(minus) != 2:
                continue
            loaded = [load_probe(row, data_dir, x0, y0) for row in (*plus, *minus)]
            noise = float(np.median([value[1] for value in loaded]))
            images = [value[0] for value in loaded]
            diff = np.mean(images[:2], axis=0) - np.mean(images[2:], axis=0)
            diffs[mode].append(diff)
            noises.append(noise)
    response = np.stack(
        [np.median(np.stack(diffs[mode]), axis=0) for mode in MODES], axis=0
    ).reshape(len(MODES), -1) / B1_AMP_RAD
    return response, np.asarray(noises), float(np.median(noises)), (x0, y0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="in_dir", type=Path, required=True, help="B-1 采集目录")
    parser.add_argument("--model-design", type=Path, default=None, help="模型 SVD 设计 JSON（可选对照方向）")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3, help="用于取中位数的 ABBA 重复数")
    parser.add_argument("--directions", type=int, default=3, help="经验方向个数")
    parser.add_argument("--target-rms", type=float, default=400.0, help="目标单块差分 RMS（counts/exposure_ms）")
    parser.add_argument("--min-amp", type=float, default=0.03)
    parser.add_argument("--max-amp", type=float, default=0.10)
    parser.add_argument("--target-snr", type=float, default=3.5, help="保守 SNR（差分噪声含 sqrt2）目标")
    parser.add_argument("--max-blocks", type=int, default=3)
    parser.add_argument(
        "--dedup-phase-distance-max",
        type=float,
        default=1e-8,
        help="联合去重的相位系数距离上限（默认仅近重复）",
    )
    parser.add_argument(
        "--dedup-response-similarity-min",
        type=float,
        default=0.999999,
        help="联合去重的实测响应余弦下限（默认仅近重复）",
    )
    parser.add_argument(
        "--dedup-response-opposition-min",
        type=float,
        default=0.9,
        help="联合去重的实测响应余弦反平行上限（余弦 <= -该值即判冗余，默认 0.9）",
    )
    args = parser.parse_args()

    manifest = json.loads((args.in_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = probe_rows(manifest)
    if not rows:
        raise SystemExit("manifest.json 中没有 p** ABBA 探针")
    response, noises, noise_median, (x0, y0) = build_response(
        rows, args.in_dir, args.repeats
    )
    response_rms = np.linalg.norm(response, axis=1) / np.sqrt(response.shape[1])

    u, s, _vt = np.linalg.svd(response, full_matrices=False)
    energy = s**2 / (s**2).sum()

    def amp_for(sensitivity_rms: float) -> float:
        if sensitivity_rms <= 0.0:
            return float(args.max_amp)
        return float(np.clip(args.target_rms / sensitivity_rms, args.min_amp, args.max_amp))

    directions: list[dict[str, Any]] = []
    for index in range(min(int(args.directions), u.shape[0])):
        # 左奇异向量是 u 的**列**（u[:, i]）；取行得到的是非正交的线性组合，
        # 会让「去相关方向」名不副实（2026-12-01 修）。
        coeff = u[:, index]
        predicted = (coeff @ response).reshape(int(rr.CROP), int(rr.CROP))
        sensitivity = float(np.linalg.norm(predicted) / np.sqrt(predicted.size))
        amp = amp_for(sensitivity)
        directions.append(
            {
                "name": f"E{index + 1}",
                "kind": "empirical_svd",
                "zernike_coefficients": [float(value) for value in coeff],
                "empirical_sensitivity_rms": sensitivity,
                "amp_rad": amp,
                "expected_diff_rms": sensitivity * amp,
                "expected_snr_frame_noise": sensitivity * amp / noise_median,
                "expected_snr_diff_noise": sensitivity * amp / (noise_median * np.sqrt(2.0)),
                "singular_value": float(s[index]),
                "energy_share": float(energy[index]),
            }
        )

    if args.model_design is not None and args.model_design.exists():
        model_doc = json.loads(args.model_design.read_text(encoding="utf-8"))
        candidates = model_doc.get("adaptive_plan", {}).get("candidate_directions", [])
        bridge = next(
            (
                candidate
                for candidate in candidates
                if abs(float(candidate["unit_amplitude_response_norm"]) - 1814.918) < 1.0
            ),
            None,
        )
        if bridge is not None:
            coeff = np.asarray(bridge["zernike_coefficients"], dtype=np.float64)
            predicted = (coeff @ response).reshape(int(rr.CROP), int(rr.CROP))
            sensitivity = float(np.linalg.norm(predicted) / np.sqrt(predicted.size))
            amp = amp_for(sensitivity)
            directions.append(
                {
                    "name": "M2",
                    "kind": "model_svd_bridge",
                    "zernike_coefficients": [float(value) for value in coeff],
                    "empirical_sensitivity_rms": sensitivity,
                    "amp_rad": amp,
                    "expected_diff_rms": sensitivity * amp,
                    "expected_snr_frame_noise": sensitivity * amp / noise_median,
                    "expected_snr_diff_noise": sensitivity * amp / (noise_median * np.sqrt(2.0)),
                    "singular_value": float(bridge["unit_amplitude_response_norm"]),
                    "energy_share": float("nan"),
                }
            )

    # 只有相位距离与实测响应相似性同时满足才去除，单独相近不构成冗余。
    candidate_coefficients = np.stack(
        [np.asarray(direction["zernike_coefficients"], dtype=np.float64) for direction in directions]
    )
    candidate_responses = candidate_coefficients @ response
    phase_distances = np.linalg.norm(
        candidate_coefficients[:, None, :] - candidate_coefficients[None, :, :], axis=2
    )
    response_similarities = np.asarray(
        [
            [cosine(left, right) for right in candidate_responses]
            for left in candidate_responses
        ]
    )
    noise_stability = noise_median * np.linalg.norm(candidate_coefficients, axis=1)
    dedup = direction_dedup(
        candidate_coefficients,
        phase_distances,
        response_similarities,
        phase_distance_max=float(args.dedup_phase_distance_max),
        response_similarity_min=float(args.dedup_response_similarity_min),
        response_opposition_min=float(args.dedup_response_opposition_min),
        noise_stability=noise_stability,
        measured_responses=candidate_responses,
    )
    directions = [directions[int(index)] for index in dedup["retained_indices"]]

    # 方向之间的经验预测余弦（判读时用来核对是否真的去相关）。
    cosines: list[list[float]] = []
    for a in directions:
        row: list[float] = []
        for b in directions:
            pa = np.asarray(a["zernike_coefficients"]) @ response
            pb = np.asarray(b["zernike_coefficients"]) @ response
            den = float(np.linalg.norm(pa) * np.linalg.norm(pb))
            row.append(float(pa @ pb / den) if den > 0 else float("nan"))
        cosines.append(row)

    predicted_stack = np.stack(
        [
            ((np.asarray(direction["zernike_coefficients"]) @ response) * float(direction["amp_rad"]))
            .reshape(int(rr.CROP), int(rr.CROP))
            .astype(np.float32)
            for direction in directions
        ]
    )

    doc = {
        "schema": SCHEMA,
        "source_dir": str(args.in_dir),
        "mode_order": list(MODES),
        "crop_origin_xy": [x0, y0],
        "crop": int(rr.CROP),
        "repeats_used": int(args.repeats),
        "noise_rms_median": noise_median,
        "noise_rms_frame_list": [float(value) for value in noises],
        "empirical_response_rms_per_rad": [float(value) for value in response_rms],
        "empirical_singular_values": [float(value) for value in s],
        "empirical_energy_share": [float(value) for value in energy],
        "empirical_effective_directions": int(
            (np.flatnonzero(np.cumsum(energy) >= 0.90)[0] + 1)
            if np.any(np.cumsum(energy) >= 0.90)
            else 0
        ),
        "empirical_gram": (
            (response @ response.T) / np.outer(np.linalg.norm(response, axis=1), np.linalg.norm(response, axis=1))
        ).tolist(),
        "direction_dedup": {
            "retained_indices": [int(index) for index in dedup["retained_indices"]],
            "duplicates": dedup["duplicates"],
            "independent_direction_count_before": int(
                dedup["independent_direction_count_before"]
            ),
            "independent_direction_count_after": int(
                dedup["independent_direction_count_after"]
            ),
            "effective_directions_before": {
                "n_eff": int(dedup["effective_directions_before"]["n_eff"]),
                "shares": [
                    float(value)
                    for value in dedup["effective_directions_before"]["shares"]
                ],
                "cumulative_shares": [
                    float(value)
                    for value in dedup["effective_directions_before"]["cumulative_shares"]
                ],
            },
            "effective_directions_after": {
                "n_eff": int(dedup["effective_directions_after"]["n_eff"]),
                "shares": [
                    float(value)
                    for value in dedup["effective_directions_after"]["shares"]
                ],
                "cumulative_shares": [
                    float(value)
                    for value in dedup["effective_directions_after"]["cumulative_shares"]
                ],
            },
            "measured_spectrum": {
                "singular_values": [
                    float(value)
                    for value in dedup["measured_spectrum"]["singular_values"]
                ],
                "energy_shares": [
                    float(value)
                    for value in dedup["measured_spectrum"]["energy_shares"]
                ],
            },
            "noise_stability": dedup["noise_stability"],
            "phase_distance_max": float(args.dedup_phase_distance_max),
            "response_similarity_min": float(args.dedup_response_similarity_min),
            "response_opposition_min": float(args.dedup_response_opposition_min),
        },
        "direction_expected_cosines": cosines,
        "target_diff_rms": float(args.target_rms),
        "amp_bounds_rad": [float(args.min_amp), float(args.max_amp)],
        "target_snr_diff_noise": float(args.target_snr),
        "max_blocks": int(args.max_blocks),
        "directions": directions,
        "notes": [
            "振幅按经验响应等化，不按模型范数；模型绝对尺度在 B-1 已证伪。",
            "方向来自实测响应矩阵 SVD，因此模态混合比例反映器件灵敏度，而不是模型偏差。",
            "M2 是模型 SVD 的 u2，作为模型方向能否迁移到器件的对照。",
        ],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "direction_design.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "direction_design.npz",
        mode_order=np.asarray(MODES, dtype=np.int64),
        response_per_rad=response.astype(np.float32),
        predicted_diff=predicted_stack,
        direction_names=np.asarray([direction["name"] for direction in directions]),
    )
    print(json.dumps(
        {
            "noise_rms_median": noise_median,
            "empirical_singular_values": doc["empirical_singular_values"],
            "empirical_effective_directions": doc["empirical_effective_directions"],
            "direction_dedup": {
                "retained_indices": doc["direction_dedup"]["retained_indices"],
                "independent_direction_count_before": doc["direction_dedup"][
                    "independent_direction_count_before"
                ],
                "independent_direction_count_after": doc["direction_dedup"][
                    "independent_direction_count_after"
                ],
            },
            "direction_expected_cosines": cosines,
            "directions": [
                {k: direction[k] for k in ("name", "amp_rad", "expected_diff_rms", "expected_snr_diff_noise")}
                for direction in directions
            ],
        },
        indent=2,
        ensure_ascii=False,
    ))
    print(f"design -> {args.out_dir / 'direction_design.json'}")


if __name__ == "__main__":
    main()
