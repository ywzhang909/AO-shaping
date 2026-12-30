"""历史实测帧只读校准：检验位移估计不确定度 ``sigma_px`` 的覆盖与残差分离。

覆盖三类证据（全部只读 ``stage234`` 落盘的 ABBA 帧，不访问设备）：

1. 同帧注入：同一帧平移 0–5 px，叠加增益、背景与读出噪声，位移真值已知，
   用于检验 ``sigma_px`` 的经验覆盖倍数与置信门；
2. 跨重复帧注入：参考帧 A1、被观测帧 A2 平移注入，保留真实重复帧间的自然差异，
   用于暴露模型残差（mismatch）导致的系统偏差，并检验其与结构性变化的可分性；
3. 结构性变化负例：换相位、换形状、中心孔/竖条缺损与半幅位移篡改，检验
   ``valid`` 与 ``shift_like`` 是否把真误差和结构变化分开。

结果写入 ``data/debug/dynamic_feedback_sigma_20261230/``。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import shift

from ao_shaping.algorithm.signal_processing.dynamic_feedback import (
    MAX_MISMATCH,
    MAX_SIGMA_PX,
    estimate,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z/raw"
DEFAULT_OUT_DIR = ROOT / "data/debug/dynamic_feedback_sigma_20261230"
SHAPES = ("circle", "cross", "square", "star")
DIRECTION = (0.8, 0.6)
SHIFT_LEVELS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
NOISE_LEVELS = (1.5, 8.0, 15.0)
GAIN_LEVELS = (0.85, 1.0, 1.15)
OFFSET_LEVELS = (-120.0, 0.0, 120.0)


def _load(shape: str, tag: str) -> np.ndarray:
    return np.load(RAW / f"s2_{shape}_abba_{tag}.npy").astype(np.float64)


def _compact(motion: Any) -> dict[str, Any]:
    return {
        "dx": round(float(motion.dx), 4),
        "dy": round(float(motion.dy), 4),
        "gain": round(float(motion.gain), 4),
        "background": round(float(motion.background), 4),
        "mismatch": round(float(motion.mismatch), 4),
        "sigma_px": round(float(motion.sigma_px), 5),
        "valid": bool(motion.valid),
        "shift_like": bool(motion.shift_like),
        "confident": bool(motion.confident()),
    }


def _quantiles(values: list[float], qs: tuple[float, ...] = (0.5, 0.9, 0.95, 1.0)) -> list[float]:
    if not values:
        return []
    return [round(float(v), 5) for v in np.quantile(np.asarray(values, dtype=np.float64), qs)]


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for category in sorted({str(r["category"]) for r in rows}):
        group = [r for r in rows if r["category"] == category]
        errs = [float(r["error_px"]) for r in group if r.get("error_px") is not None]
        sigmas = [float(r["sigma_px"]) for r in group if math.isfinite(float(r["sigma_px"]))]
        mismatches = [float(r["mismatch"]) for r in group]
        ratios = [
            float(r["error_px"]) / max(float(r["sigma_px"]), 1e-9)
            for r in group
            if r.get("error_px") is not None and math.isfinite(float(r["sigma_px"]))
            and float(r["sigma_px"]) > 0.0
        ]
        entry: dict[str, Any] = {
            "n": len(group),
            "valid_rate": round(float(np.mean([bool(r["valid"]) for r in group])), 4),
            "confident_rate": round(float(np.mean([bool(r["confident"]) for r in group])), 4),
            "mismatch_q": _quantiles(mismatches),
            "sigma_q": _quantiles(sigmas),
        }
        if errs:
            entry.update(
                {
                    "error_q": _quantiles(errs),
                    "coverage_1sigma": round(
                        float(np.mean([e <= s for e, s in zip(errs, sigmas)])), 4
                    ),
                    "coverage_2sigma": round(
                        float(np.mean([e <= 2.0 * s for e, s in zip(errs, sigmas)])), 4
                    ),
                    "ratio_q": _quantiles(ratios),
                }
            )
        summary[category] = entry
    return summary


def _injection_rows(
    frames: dict[tuple[str, str], np.ndarray],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for shape in SHAPES:
        ref = frames[shape, "A1"]
        for noise in NOISE_LEVELS:
            for index, magnitude in enumerate(SHIFT_LEVELS):
                # 交替使用固定方向与随机方向，既覆盖可预期漂移也覆盖各向同性误差
                if index % 2 == 0:
                    dx, dy = DIRECTION[0] * magnitude, DIRECTION[1] * magnitude
                else:
                    angle = float(rng.uniform(0.0, 2.0 * math.pi))
                    dx, dy = magnitude * math.cos(angle), magnitude * math.sin(angle)
                gain = float(GAIN_LEVELS[(index + int(noise)) % len(GAIN_LEVELS)])
                offset = float(OFFSET_LEVELS[index % len(OFFSET_LEVELS)])
                for base_tag, category in (("A1", "within_frame"), ("A2", "cross_repeat")):
                    base = frames[shape, base_tag]
                    observed = shift(base, (dy, dx), order=1, mode="nearest") * gain + offset
                    observed = observed + rng.normal(0.0, noise, observed.shape)
                    observed = np.clip(np.round(observed), 0.0, 65535.0)
                    motion = estimate(ref, observed)
                    error = math.hypot(motion.dx - dx, motion.dy - dy)
                    rows.append(
                        {
                            "category": category,
                            "shape": shape,
                            "noise": noise,
                            "injected_magnitude_px": magnitude,
                            "injected_dx": round(dx, 4),
                            "injected_dy": round(dy, 4),
                            "gain_applied": gain,
                            "offset_applied": offset,
                            "error_px": round(float(error), 5),
                            **_compact(motion),
                        }
                    )
    return rows


def _structural_rows(frames: dict[tuple[str, str], np.ndarray]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(category: str, shape: str, pair: str, ref: np.ndarray, obs: np.ndarray) -> None:
        motion = estimate(ref, obs)
        rows.append(
            {
                "category": category,
                "shape": shape,
                "pair": pair,
                "error_px": None,
                **_compact(motion),
            }
        )

    for shape in SHAPES:
        add("phase_switch", shape, "A1-B1", frames[shape, "A1"], frames[shape, "B1"])
    for i, a in enumerate(SHAPES):
        for b in SHAPES[i + 1 :]:
            add("shape_switch", f"{a}-{b}", "A1-A1", frames[a, "A1"], frames[b, "A1"])
    for shape in SHAPES:
        ref = frames[shape, "A1"]
        h, w = ref.shape
        hole = ref.copy()
        hole[h // 2 - 32 : h // 2 + 32, w // 2 - 32 : w // 2 + 32] = 0.0
        add("damage", shape, "center_hole_64", ref, hole)
        stripe = ref.copy()
        stripe[:, w // 2 - 16 : w // 2 + 16] = 0.0
        add("damage", shape, "vertical_stripe_32", ref, stripe)
        tampered = ref.copy()
        tampered[h // 2 :, :] = shift(
            tampered[h // 2 :, :], (0.0, 3.0), order=1, mode="nearest"
        )
        add("local_tamper", shape, "half_shift_3px", ref, tampered)
    return rows


def _calibration_notes(summary: dict[str, Any]) -> dict[str, Any]:
    """给出经验覆盖与建议，不修改冻结门控。"""
    within = summary.get("within_frame", {})
    cross = summary.get("cross_repeat", {})
    structural = [k for k in summary if k in {"phase_switch", "shape_switch", "damage", "local_tamper"}]
    return {
        "max_sigma_px": MAX_SIGMA_PX,
        "max_mismatch": MAX_MISMATCH,
        "within_frame_coverage_1sigma": within.get("coverage_1sigma"),
        "within_frame_coverage_2sigma": within.get("coverage_2sigma"),
        "cross_repeat_coverage_1sigma": cross.get("coverage_1sigma"),
        "cross_repeat_coverage_2sigma": cross.get("coverage_2sigma"),
        "structural_categories": structural,
        "note": (
            "sigma_px 为局部拟合统计精度与分区一致性的联合尺度；同帧注入用于检验其标定，"
            "跨重复帧的自然差异属于模型残差，必须由 mismatch 与 valid/shift_like 分离，"
            "不能用诊断性放宽改写冻结门控。"
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    started = time.perf_counter()
    frames = {
        (shape, tag): _load(shape, tag)
        for shape in SHAPES
        for tag in ("A1", "A2", "B1")
    }
    rows = _injection_rows(frames, seed=args.seed)
    rows.extend(_structural_rows(frames))
    summary = _summarise(rows)
    payload = {
        "study": "dynamic_feedback_sigma_calibration_20261230",
        "input_frames": str(RAW.relative_to(ROOT)),
        "seed": int(args.seed),
        "elapsed_s": round(time.perf_counter() - started, 2),
        "summary": summary,
        "notes": _calibration_notes(summary),
        "rows": rows,
    }

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sigma.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# 动态反馈位移不确定度历史帧校准",
        "",
        f"- 输入帧：`{payload['input_frames']}`（只读）",
        f"- 运行耗时：{payload['elapsed_s']} s",
        f"- 冻结估计门限：MAX_MISMATCH={MAX_MISMATCH}，MAX_SIGMA_PX={MAX_SIGMA_PX}",
        "",
        "| 类别 | 数量 | 有效 | 置信 | mismatch 中位/95% | sigma 中位/95% | 误差 95% | 1σ覆盖 | 2σ覆盖 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in summary.items():
        mq = entry["mismatch_q"]
        sq = entry["sigma_q"]
        eq = entry.get("error_q", [])
        lines.append(
            f"| {name} | {entry['n']} | {entry['valid_rate']:.2f} | "
            f"{entry['confident_rate']:.2f} | "
            f"{mq[0] if mq else '-'} / {mq[2] if len(mq) > 2 else '-'} | "
            f"{sq[0] if sq else '-'} / {sq[2] if len(sq) > 2 else '-'} | "
            f"{eq[2] if len(eq) > 2 else '-'} | "
            f"{entry.get('coverage_1sigma', '-')} | {entry.get('coverage_2sigma', '-')} |"
        )
    lines.append("")
    lines.append(f"> {payload['notes']['note']}")
    (out_dir / "sigma.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[: 3 + len(summary) + 1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
