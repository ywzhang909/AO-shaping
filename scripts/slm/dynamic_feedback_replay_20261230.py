"""历史实测帧只读回放：检验同相位重复帧的可辨识性、反例与注入边界。

读取 ``data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z/raw``
的 ABBA 帧，不修改原始数据。覆盖：
* 同相位重复帧（A1-A2、B1-B2）；
* 换相位同形状（A1-B1）；
* 换形状同相位（A1 跨形状）；
* 人为缺损（中心孔、竖条遮挡）；
* 已知位移注入 0–8 px（含越界）；
* 已知增益/背景注入。

结果写入 ``data/debug/dynamic_feedback_replay_20261230/`` 的 JSON 与 Markdown。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import shift

from ao_shaping.algorithm.signal_processing.dynamic_feedback import estimate

RAW = Path("data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z/raw")
SHAPES = ("circle", "cross", "square", "star")
TAGS = ("A1", "A2", "B1", "B2")
DIRECTION = (0.8, 0.6)


def load(shape: str, tag: str) -> np.ndarray:
    return np.load(RAW / f"s2_{shape}_abba_{tag}.npy").astype(np.float64)


def compact(motion) -> dict:
    return {
        "dx": round(float(motion.dx), 4),
        "dy": round(float(motion.dy), 4),
        "gain": round(float(motion.gain), 4),
        "background": round(float(motion.background), 4),
        "mismatch": round(float(motion.mismatch), 4),
        "valid": bool(motion.valid),
    }


def shift_image(image: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    return shift(image, (dy_px, dx_px), order=1, mode="nearest")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default="data/debug/dynamic_feedback_replay_20261230/replay.json",
    )
    args = ap.parse_args()

    frames = {(shape, tag): load(shape, tag) for shape in SHAPES for tag in TAGS}
    rows: list[dict] = []

    def add(category: str, shape: str, pair: str, reference: np.ndarray,
            observed: np.ndarray, **extra) -> None:
        motion = estimate(reference, observed)
        rows.append(
            {
                "category": category,
                "shape": shape,
                "pair": pair,
                **extra,
                **compact(motion),
                "raw_rel_l2": round(
                    float(np.sqrt(np.mean((observed - reference) ** 2))
                          / max(float(reference.std()), 1e-12)), 4
                ),
            }
        )

    # 1) 同相位重复帧、换相位同形状
    for shape in SHAPES:
        add("same_phase", shape, "A1-A2", frames[shape, "A1"], frames[shape, "A2"])
        add("same_phase", shape, "B1-B2", frames[shape, "B1"], frames[shape, "B2"])
        add("phase_switch", shape, "A1-B1", frames[shape, "A1"], frames[shape, "B1"])

    # 2) 换形状同相位
    for i, a in enumerate(SHAPES):
        for b in SHAPES[i + 1 :]:
            add("shape_switch", f"{a}-{b}", "A1-A1", frames[a, "A1"], frames[b, "A1"])

    # 3) 人为缺损：中心孔与竖条遮挡
    for shape in SHAPES:
        ref = frames[shape, "A1"]
        h, w = ref.shape
        hole = ref.copy()
        hole[h // 2 - 32 : h // 2 + 32, w // 2 - 32 : w // 2 + 32] = 0.0
        add("damage", shape, "center_hole_64", ref, hole)
        stripe = ref.copy()
        stripe[:, w // 2 - 16 : w // 2 + 16] = 0.0
        add("damage", shape, "vertical_stripe_32", ref, stripe)

    # 4) 已知位移注入：沿 (0.8, 0.6)，覆盖 0–8 px
    shift_levels = (0.0, 1.0, 3.0, 5.0, 6.0, 8.0)
    for shape in SHAPES:
        ref = frames[shape, "A1"]
        base = frames[shape, "A2"]
        for magnitude in shift_levels:
            dx = DIRECTION[0] * magnitude
            dy = DIRECTION[1] * magnitude
            observed = shift_image(base, dx, dy)
            add(
                "shift_injection",
                shape,
                f"injected_{magnitude:g}px",
                ref,
                observed,
                injected_dx=round(dx, 3),
                injected_dy=round(dy, 3),
                injected_magnitude=magnitude,
            )

    # 5) 已知增益/背景注入
    photometric = (
        (1.0, 0.0),
        (0.9, 0.0),
        (1.1, 0.0),
        (1.0, 120.0),
        (0.9, 120.0),
        (1.1, -120.0),
    )
    for shape in SHAPES:
        ref = frames[shape, "A1"]
        base = frames[shape, "A2"]
        for gain, offset in photometric:
            observed = base * gain + offset
            add(
                "photometric_injection",
                shape,
                f"gain_{gain:g}_offset_{offset:g}",
                ref,
                observed,
                injected_gain=gain,
                injected_background=offset,
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": str(RAW),
        "direction": DIRECTION,
        "rows": rows,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def group(category: str) -> list[dict]:
        return [r for r in rows if r["category"] == category]

    lines = [
        "# 历史实测帧只读回放：可辨识性、反例与注入边界",
        f"原始数据: `{RAW}`（只读，未修改）",
        "",
        "## 1. 同相位重复帧与换相位同形状",
        "| 类别 | 形状 | 帧对 | dx(px) | dy(px) | 增益 | 背景 | 残差比 | 有效 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in group("same_phase") + group("phase_switch"):
        lines.append(
            f"| {r['category']} | {r['shape']} | {r['pair']} | {r['dx']:.3f} | {r['dy']:.3f} | "
            f"{r['gain']:.3f} | {r['background']:.2f} | {r['mismatch']:.3f} | "
            f"{'是' if r['valid'] else '否'} |"
        )

    lines += [
        "",
        "## 2. 换形状（同相位）",
        "| 形状对 | 帧对 | dx(px) | dy(px) | 增益 | 残差比 | 有效 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in group("shape_switch"):
        lines.append(
            f"| {r['shape']} | {r['pair']} | {r['dx']:.3f} | {r['dy']:.3f} | "
            f"{r['gain']:.3f} | {r['mismatch']:.3f} | {'是' if r['valid'] else '否'} |"
        )

    lines += [
        "",
        "## 3. 人为缺损",
        "| 形状 | 缺损 | dx(px) | dy(px) | 增益 | 残差比 | 有效 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in group("damage"):
        lines.append(
            f"| {r['shape']} | {r['pair']} | {r['dx']:.3f} | {r['dy']:.3f} | "
            f"{r['gain']:.3f} | {r['mismatch']:.3f} | {'是' if r['valid'] else '否'} |"
        )

    lines += [
        "",
        "## 4. 已知位移注入（参考 A1，注入 A2）",
        "| 形状 | 注入幅值(px) | 注入dx | 注入dy | 估计dx | 估计dy | 估计误差(px) | 有效 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in group("shift_injection"):
        err = float(
            np.hypot(r["dx"] - r["injected_dx"], r["dy"] - r["injected_dy"])
        )
        lines.append(
            f"| {r['shape']} | {r['injected_magnitude']:g} | {r['injected_dx']:.2f} | "
            f"{r['injected_dy']:.2f} | {r['dx']:.3f} | {r['dy']:.3f} | {err:.3f} | "
            f"{'是' if r['valid'] else '否'} |"
        )

    lines += [
        "",
        "## 5. 已知增益/背景注入（参考 A1，注入 A2）",
        "| 形状 | 注入增益 | 注入背景 | 估计增益 | 估计背景 | 增益误差 | 背景误差 | 有效 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in group("photometric_injection"):
        lines.append(
            f"| {r['shape']} | {r['injected_gain']:g} | {r['injected_background']:g} | "
            f"{r['gain']:.3f} | {r['background']:.2f} | "
            f"{abs(r['gain'] - r['injected_gain']):.4f} | "
            f"{abs(r['background'] - r['injected_background']):.2f} | "
            f"{'是' if r['valid'] else '否'} |"
        )

    # 汇总边界
    same = group("same_phase")
    phase = group("phase_switch")
    shift_rows = group("shift_injection")
    lines += [
        "",
        "## 6. 汇总",
        f"- 同相位重复帧 {len(same)} 对：有效 {sum(r['valid'] for r in same)}/{len(same)}，"
        f"最大位移 {max(np.hypot(r['dx'], r['dy']) for r in same):.3f} px，"
        f"最大残差比 {max(r['mismatch'] for r in same):.3f}。",
        f"- 换相位同形状 {len(phase)} 对：有效 {sum(r['valid'] for r in phase)}/{len(phase)}，"
        f"残差比范围 {min(r['mismatch'] for r in phase):.3f}–"
        f"{max(r['mismatch'] for r in phase):.3f}。",
        f"- 换形状 {len(group('shape_switch'))} 对：有效 "
        f"{sum(r['valid'] for r in group('shape_switch'))}/{len(group('shape_switch'))}，"
        f"残差比范围 {min(r['mismatch'] for r in group('shape_switch')):.3f}–"
        f"{max(r['mismatch'] for r in group('shape_switch')):.3f}。",
        f"- 位移注入 0–8 px：有效 "
        f"{sum(r['valid'] for r in shift_rows)}/{len(shift_rows)}；"
        "有效门限为估计位移模长不超过 5 px，故 6/8 px 超界被拒。",
    ]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
