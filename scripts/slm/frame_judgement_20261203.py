# -*- coding: utf-8 -*-
"""离线重判：冻结判据（report/beam-shaping/logs/archive/frame_stability_criterion_frozen_20261203.md；2026-12-31 `5002e934` 起由 docs/dev/ 迁入归档）。

只读 npz / json，不 import 任何相机 / SLM SDK，不建设备连接。
输出写入 report/shape_trials/direction_amplitude_abba_20261201/frame_judgement_20261203/。

用法::

    .venv\\Scripts\\python.exe scripts\\slm\\frame_judgement_20261203.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "slm"))
import direction_amplitude_abba_analysis_20261201 as A

BASE = ROOT / "report" / "shape_trials" / "direction_amplitude_abba_20261201"
OUT = BASE / "frame_judgement_20261203"
DESIGN = ROOT / "report" / "shape_trials" / "direction_abba_20261201" / "direction_design.json"
RUNS = ["run3", "run4", "run6", "run7"]
FLATS = [
    "flat_stability_20261203_batch1",
    "flat_stability_20261203_batch2",
    "flat_stability_20261203_batch3",
    "flat_stability_20261203",
]
K = 3.0
OLD_GATE = 0.03
BETA_BAND = (0.75, 1.25)
COS_BAND = (0.80, 1.00)
B_BOOT = 2000
SEED = 20261203


def _overlaps(lo: float, hi: float, band: tuple[float, float]) -> bool:
    return lo <= band[1] and hi >= band[0]


def flat_judgement(sigma_floor: float) -> list[dict]:
    rows = []
    for name in FLATS:
        meas = json.loads((BASE / name / "measurements.json").read_text(encoding="utf-8"))
        peaks = np.array([m["peak"] for m in meas], dtype=float)
        cv = float(np.std(peaks, ddof=1) / np.mean(peaks))
        rows.append(
            {
                "dataset": name,
                "repeats": int(peaks.size),
                "peak_cv": cv,
                "old_pass": cv <= OLD_GATE,
                "new_pass": cv <= K * sigma_floor,
            }
        )
    return rows


def block_bootstrap(frames: list[np.ndarray], signs: list[float], phat: np.ndarray, rng) -> dict:
    """按探针内帧有放回重采样，返回 β 与 cosine 的 bootstrap 分布。

    差分 d = Σ_p (sign_p / 2) · mean_t(F_{p,t})，与分析脚本 block_metric 一致。
    对 β：β_b = β_rep · D_b / D_full，D = <d, p̂>（p̂ 为设计预测差分方向，标量因子在比值中抵消）。
    """
    ns = [f.shape[0] for f in frames]
    F = np.concatenate([f.reshape(f.shape[0], -1) for f in frames], axis=0)
    g = F @ phat.ravel()
    G = F @ F.T
    phat_norm = float(np.linalg.norm(phat))
    offs = np.cumsum([0] + ns[:-1])

    c_full = np.zeros(F.shape[0])
    for p, (n, s, o) in enumerate(zip(ns, signs, offs)):
        c_full[o : o + n] = s / (2.0 * n)
    D_full = float(c_full @ g)
    d_norm_full = math.sqrt(max(float(c_full @ G @ c_full), 0.0))
    cos_full = D_full / (d_norm_full * phat_norm) if d_norm_full > 0 else float("nan")

    C = np.zeros((B_BOOT, F.shape[0]))
    for p, (n, s, o) in enumerate(zip(ns, signs, offs)):
        idx = rng.integers(0, n, size=(B_BOOT, n))
        for j in range(n):
            C[:, o + j] = (s / (2.0 * n)) * np.sum(idx == j, axis=1)
    D = C @ g
    d_norm = np.sqrt(np.maximum(np.sum((C @ G) * C, axis=1), 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = D / (d_norm * phat_norm)
    return {"D_full": D_full, "D": D, "cos_full": cos_full, "cos": cos}


def run_judgement(run: str, design_npz: dict, sigma_floor: float) -> dict:
    run_dir = BASE / run
    analysis = json.loads((run_dir / "amplitude_abba_analysis.json").read_text(encoding="utf-8"))
    stab_json = json.loads((OUT / f"{run}_frame_stability.json").read_text(encoding="utf-8"))
    stab = {b["name"]: b for b in stab_json["blocks"]}
    origin = (int(analysis["origin_xy"][0]), int(analysis["origin_xy"][1]))
    crop = int(analysis["crop"])
    manifest = A.load_manifest(run_dir)

    groups: dict[tuple, dict[int, dict]] = {}
    for row in manifest:
        parsed = A.parse_label(str(row.get("label", "")))
        if parsed is None:
            continue
        key = (str(parsed["name"]), float(parsed["amp"]), int(parsed["block"]))
        groups.setdefault(key, {})[int(parsed["step"])] = row

    rng = np.random.default_rng(SEED)
    blocks_out = []
    dir_names = {str(n): i for i, n in enumerate(design_npz["names"])}
    analysis_blocks = {}
    for d in analysis["directions"]:
        for a in d["amps"]:
            for b in a["blocks"]:
                analysis_blocks[(d["name"], round(float(a["amp_rad"]), 3), int(b["block"]))] = b

    for key in sorted(groups):
        name, amp, block = key
        steps = groups[key]
        if sorted(steps) != [0, 1, 2, 3]:
            continue
        rows = [steps[s] for s in range(4)]
        frames, signs = [], []
        for row in rows:
            with np.load(run_dir / row["file"]) as st:
                raw = np.asarray(st["raw_frames"], dtype=np.float64)
            box = raw[:, origin[1] : origin[1] + crop, origin[0] : origin[0] + crop]
            frames.append(box / float(row["exposure_ms"]))
            signs.append(1.0 if str(row["label"]).endswith("+") else -1.0)
        phat = design_npz["pred"][dir_names[name]].reshape(crop, crop)
        boot = block_bootstrap(frames, signs, phat, rng)
        # 3-帧子集：检验重复次数对 CI 宽度的影响
        rng3 = np.random.default_rng(SEED + 1)
        boot3 = block_bootstrap([f[:3] for f in frames], signs, phat, rng3)

        ab = analysis_blocks[(name, round(amp, 3), block)]
        beta_rep = float(ab["beta"])
        cos_rep = float(ab["cosine_vs_predicted"])
        beta_b = beta_rep * boot["D"] / boot["D_full"]
        beta_lo, beta_hi = np.nanpercentile(beta_b, [2.5, 97.5])
        cos_lo, cos_hi = np.nanpercentile(boot["cos"], [2.5, 97.5])
        beta3 = beta_rep * boot3["D"] / boot3["D_full"]
        b3_lo, b3_hi = np.nanpercentile(beta3, [2.5, 97.5])
        c3_lo, c3_hi = np.nanpercentile(boot3["cos"], [2.5, 97.5])

        s_b = float(stab[f"{name}@amp{amp:.3f}_b{block:02d}"]["peak_std_over_mean"])
        new_stab_ok = s_b <= K * sigma_floor
        new_beta_ok = _overlaps(float(beta_lo), float(beta_hi), BETA_BAND)
        new_cos_ok = _overlaps(float(cos_lo), float(cos_hi), COS_BAND)
        old_stab_ok = s_b <= OLD_GATE
        old_beta_ok = BETA_BAND[0] <= beta_rep <= BETA_BAND[1]
        old_cos_ok = cos_rep >= 0.8
        blocks_out.append(
            {
                "name": name,
                "amp_rad": amp,
                "block": block,
                "stab_peak_std_over_mean": s_b,
                "beta_point": beta_rep,
                "beta_ci95": [float(beta_lo), float(beta_hi)],
                "beta_ci95_n3": [float(b3_lo), float(b3_hi)],
                "cos_point": cos_rep,
                "cos_point_recomputed": float(boot["cos_full"]),
                "cos_ci95": [float(cos_lo), float(cos_hi)],
                "cos_ci95_n3": [float(c3_lo), float(c3_hi)],
                "old_pass": bool(old_stab_ok and old_beta_ok and old_cos_ok),
                "new_pass": bool(new_stab_ok and new_beta_ok and new_cos_ok),
                "new_stab_ok": bool(new_stab_ok),
                "new_beta_ok": bool(new_beta_ok),
                "new_cos_ok": bool(new_cos_ok),
                "old_stab_ok": bool(old_stab_ok),
            }
        )

    n = len(blocks_out)
    old_n = sum(b["old_pass"] for b in blocks_out)
    new_n = sum(b["new_pass"] for b in blocks_out)
    w5 = np.array([b["beta_ci95"][1] - b["beta_ci95"][0] for b in blocks_out])
    w3 = np.array([b["beta_ci95_n3"][1] - b["beta_ci95_n3"][0] for b in blocks_out])
    cw5 = np.array([b["cos_ci95"][1] - b["cos_ci95"][0] for b in blocks_out])
    cw3 = np.array([b["cos_ci95_n3"][1] - b["cos_ci95_n3"][0] for b in blocks_out])
    return {
        "run": run,
        "blocks_total": n,
        "old_pass_blocks": int(old_n),
        "new_pass_blocks": int(new_n),
        "old_pass_fraction": old_n / n if n else float("nan"),
        "new_pass_fraction": new_n / n if n else float("nan"),
        "beta_ci_width_median_n5": float(np.median(w5)),
        "beta_ci_width_median_n3": float(np.median(w3)),
        "cos_ci_width_median_n5": float(np.median(cw5)),
        "cos_ci_width_median_n3": float(np.median(cw3)),
        "blocks": blocks_out,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    design, predicted, design_amp = A.load_design(DESIGN)
    npz = np.load(DESIGN.with_suffix(".npz"))
    names = [str(x) for x in np.asarray(npz["direction_names"]).tolist()]
    design_npz = {"names": names, "pred": np.asarray(npz["predicted_diff"], dtype=np.float64)}

    # 1. 噪声底
    flats_cv = {}
    for name in FLATS:
        meas = json.loads((BASE / name / "measurements.json").read_text(encoding="utf-8"))
        peaks = np.array([m["peak"] for m in meas], dtype=float)
        flats_cv[name] = float(np.std(peaks, ddof=1) / np.mean(peaks))
    sigma_floor = math.sqrt(float(np.mean(np.array(list(flats_cv.values())) ** 2)))
    T = K * sigma_floor


    # 2. 帧稳定性（旧脚本，--json 输出到 OUT，不写入 run 目录）
    import subprocess

    for run in RUNS:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "slm" / "abba_frame_stability_20261203.py"),
             "--run", str(BASE / run), "--json", str(OUT / f"{run}_frame_stability.json")],
            check=False, capture_output=True, cwd=str(ROOT),
        )

    run_results = [run_judgement(r, design_npz, sigma_floor) for r in RUNS]
    flat_rows = flat_judgement(sigma_floor)
    result = {
        "criterion_doc": "docs/dev/frame_stability_criterion_frozen_20261203.md",
        "sigma_floor": sigma_floor,
        "T_effect_k3": T,
        "flat_cv": flats_cv,
        "old_gate": OLD_GATE,
        "bootstrap": {"B": B_BOOT, "seed": SEED},
        "flat_rows": flat_rows,
        "runs": run_results,
    }
    (OUT / "judgement_20261203.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, ensure_ascii=False, indent=2))
    for r in run_results:
        print(r["run"], r["old_pass_blocks"], "/", r["blocks_total"], "->", r["new_pass_blocks"],
              "beta_w5=%.3f beta_w3=%.3f cos_w5=%.3f cos_w3=%.3f" % (
                  r["beta_ci_width_median_n5"], r["beta_ci_width_median_n3"],
                  r["cos_ci_width_median_n5"], r["cos_ci_width_median_n3"]))


if __name__ == "__main__":
    main()

