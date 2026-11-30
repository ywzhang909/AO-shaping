# -*- coding: utf-8 -*-
"""B-1 ABBA 的智能采样设计：先诊断逐 Zernike 探针的病态，再给出自适应 ABBA 方案。

本脚本只做离线模型侧设计，不接触 SLM/CCD/激光。它回答两个问题：

1. **当前逐模式 ±Z5..Z11 探针是否病态？**
   把每个模式在单位振幅下的模型差分响应展成向量，构造 ``7 x N`` 响应矩阵，
   用 SVD、条件数、有效秩与归一化 Gram 特征值量化模式间耦合。

2. **下一次 ABBA 应怎么采？**
   * 用前若干个左奇异向量构造去相关的探针方向，替代高度耦合的逐 Zernike 方向；
   * 振幅按单位振幅响应范数归一，使各方向的模型可观测响应大致相等；
   * 重复次数按已观测差分 RMS、噪声 RMS 与目标 SNR 反推；
   * 对低可观测性模式先做小预算筛查，达到阈值再进入全量 ABBA，避免无效占用设备。

输出 ``abba_sampling_design.json``，只保存设计建议与证据，不改动采集目录。

用法::

    python scripts/slm/single_mode_abba_sampling_design_20261130.py \
        --in data/debug/slm_transfer/b1_single_mode_20261130 \
        --analysis report/shape_trials/single_mode_abba_20261130/abba_analysis.json \
        --out report/shape_trials/single_mode_abba_20261130/abba_sampling_design.json
"""

from __future__ import annotations

import argparse
import json
import math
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

SCHEMA = "single_mode_abba_sampling_design/1"
LABEL_RE = re.compile(r"^p(\d+)_Z(\d+)_([+-])(\d+(?:\.\d+)?)$")
MODES: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11)
BASE_AMP_RAD = 0.10
MIN_AMP_RAD = 0.03
FRAME_COUNT = 5
PROBES_PER_ABBA_BLOCK = 4
TARGET_DIFF_SNR = 6.0
MAX_REPEATS = 8


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def predict(forward: rr.FrozenDefocusForward, phase: np.ndarray) -> np.ndarray:
    image = np.asarray(forward.predict(phase), dtype=np.float64)
    return image[0] if image.ndim == 3 else image


def select_probe(rows: list[dict[str, Any]], mode: int, repeat: int = 1, sign: str = "+") -> dict[str, Any]:
    for row in rows:
        match = LABEL_RE.match(str(row["label"]))
        if match and int(match.group(1)) == repeat and int(match.group(2)) == mode and match.group(3) == sign:
            return row
    raise SystemExit(f"missing probe p{repeat:02d}_Z{mode}_{sign}")


def effective_rank(singular_values: np.ndarray) -> float:
    """参与熵式有效秩：exp(-sum(p ln p))，p 为奇异值能量占比。"""
    if singular_values.size == 0:
        return 0.0
    energy = singular_values**2
    total = float(energy.sum())
    if total <= 0.0:
        return 0.0
    shares = np.maximum(energy / total, 1e-30)
    return float(np.exp(-float((shares * np.log(shares)).sum())))


def repeats_for_target(noise_rms: float, signal_rms: float, target_snr: float) -> int:
    """按 ABBA 块内 4 探针、每探针多帧的方差缩减近似反推重复块数。"""
    if signal_rms <= 0.0 or noise_rms <= 0.0:
        return MAX_REPEATS
    needed = math.ceil((noise_rms * target_snr / signal_rms) ** 2)
    return max(1, min(MAX_REPEATS, needed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="in_dir", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--fit", type=Path, default=rr.DEFAULT_FIT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-snr", type=float, default=TARGET_DIFF_SNR)
    args = parser.parse_args()

    rows = [row for row in load_json(args.in_dir / "manifest.json") if str(row["label"]).startswith("p")]
    analysis = load_json(args.analysis)
    entries = analysis["entries"] if isinstance(analysis.get("entries"), list) else analysis

    fit = load_json(args.fit)
    forward, _ = rr.build_forward(fit)

    # 单位振幅的模型差分响应；使用 p01 的 +/- 相位，模型侧不需要实测裁剪盒。
    response_rows: list[np.ndarray] = []
    basis_phases: list[np.ndarray] = []
    for mode in MODES:
        plus_row = select_probe(rows, mode, sign="+")
        minus_row = select_probe(rows, mode, sign="-")
        with np.load(args.in_dir / str(plus_row["file"])) as plus_state:
            plus_phase = np.asarray(plus_state["model_phase"], dtype=np.float32)
        with np.load(args.in_dir / str(minus_row["file"])) as minus_state:
            minus_phase = np.asarray(minus_state["model_phase"], dtype=np.float32)
        response_rows.append(
            (predict(forward, plus_phase) - predict(forward, minus_phase)).ravel() / (2.0 * BASE_AMP_RAD)
        )
        basis_phases.append(plus_phase / BASE_AMP_RAD)
    response_matrix = np.stack(response_rows, axis=0)
    norms = np.linalg.norm(response_matrix, axis=1)

    u, s, vt = np.linalg.svd(response_matrix, full_matrices=False)
    energy_share = (s**2 / (s**2).sum()).tolist()
    gram_normalized = response_matrix @ response_matrix.T
    gram_normalized = gram_normalized / np.outer(norms, norms)
    gram_eigenvalues = np.linalg.eigvalsh(gram_normalized)[::-1]

    median_sensitivity = float(np.median(norms))
    noise_rms = float(np.median([float(row["noise_rms"]) for row in entries]))
    observed_diff_rms = float(np.median([float(row["measured_diff_rms"]) for row in entries]))

    candidate_directions: list[dict[str, Any]] = []
    for rank in range(min(3, s.size)):
        sensitivity = float(s[rank])
        # 将单位振幅响应等化到当前逐模式响应的中位数；振幅下限避免相位量化过弱。
        amp_rad = max(MIN_AMP_RAD, BASE_AMP_RAD * median_sensitivity / sensitivity)
        relative_sensitivity = sensitivity / median_sensitivity
        expected_signal_rms = observed_diff_rms * relative_sensitivity * (amp_rad / BASE_AMP_RAD)
        repeats = repeats_for_target(noise_rms, expected_signal_rms, args.target_snr)
        candidate_directions.append(
            {
                "rank": rank + 1,
                "zernike_coefficients": [float(value) for value in u[rank]],
                "unit_amplitude_response_norm": sensitivity,
                "amp_rad": amp_rad,
                "expected_diff_rms_model_scaled": expected_signal_rms,
                "adaptive_repeats": repeats,
                "probes": repeats * PROBES_PER_ABBA_BLOCK,
                "frames": repeats * PROBES_PER_ABBA_BLOCK * FRAME_COUNT,
                "exposure_ms_recommended": 0.069 if relative_sensitivity < 0.7 else 0.036,
            }
        )

    screening_directions: list[dict[str, Any]] = []
    for mode in MODES:
        mode_entries = [entry for entry in entries if int(entry["mode"]) == mode]
        noise = float(np.median([float(entry["noise_rms"]) for entry in mode_entries]))
        signal = float(np.median([float(entry["measured_diff_rms"]) for entry in mode_entries]))
        screening_directions.append(
            {
                "mode": mode,
                "current_diff_snr": signal / noise if noise > 0 else float("nan"),
                "screening_repeats": 1,
                "full_repeats": repeats_for_target(noise, signal, args.target_snr),
                "decision_rule": "diff_snr >= 2.0 时进入全量 ABBA，否则只保留一次筛查或跳过",
            }
        )

    doc = {
        "schema": SCHEMA,
        "source_dir": str(args.in_dir),
        "analysis_path": str(args.analysis),
        "fit_path": str(args.fit),
        "base_amp_rad": BASE_AMP_RAD,
        "target_diff_snr": args.target_snr,
        "response_diagnostics": {
            "unit_amplitude_response_norms": norms.tolist(),
            "max_over_min_norm": float(norms.max() / norms.min()) if norms.min() > 0 else float("inf"),
            "singular_values": s.tolist(),
            "singular_value_condition": float(s[0] / s[-1]),
            "energy_share": energy_share,
            "effective_rank": effective_rank(s),
            "normalized_gram_eigenvalues": gram_eigenvalues.tolist(),
            "normalized_gram_condition": float(gram_eigenvalues[0] / max(float(gram_eigenvalues[-1]), 1e-30)),
        },
        "adaptive_plan": {
            "noise_rms_median": noise_rms,
            "observed_diff_rms_median": observed_diff_rms,
            "candidate_directions": candidate_directions,
            "per_mode_screening": screening_directions,
            "rules": [
                "ABBA 保持 + - - + 紧邻，探针内多帧；设备会话内漂移由回文配对抵消。",
                "先采低振幅去相关方向；振幅按单位响应等化，重复次数按目标 SNR 反推。",
                "对当前低 SNR 模式只做 1 次筛查；达到 diff_snr>=2 再按目标 SNR 补足重复。",
                "曝光从 0.036 ms 起步，低响应方向可升到 0.069 ms；每批检查 saturation_pixels_max=0。",
                "探针序列按方向分块；块间记录 spot_xy 与 reference，避免跨长会话漂移混入方向判据。",
            ],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(doc["response_diagnostics"], indent=2, ensure_ascii=False))
    print(json.dumps(doc["adaptive_plan"], indent=2, ensure_ascii=False))
    print(f"sampling design -> {args.out}")


if __name__ == "__main__":
    main()
