# -*- coding: utf-8 -*-
"""B-1 ABBA 判读的注册对齐扩展：把模型差分图先对齐到实测基图质心。

B-1 的原始 ``abba_analysis.json`` 使用「实测盒按实测质心、预测图按模型
``origin`` 裁剪」的口径。当模型光斑与实测光斑在盒内整体偏移时，方向相关
会同时混入光斑平移，导致负结论可能来自注册失配，而不是模型方向本身。

本脚本不改原判读，而是追加一套可直接比较的注册口径：

* 实测裁剪盒仍用 manifest 的实测光斑质心中位数；
* 模型预测图按各自基图（``+``/``-`` 均值）的质心，平移到实测基图质心；
* 平移只用一阶样条，不改幅度、不改形状，因此仍检验「差分图案方向」；
* 同时输出未对齐相关，作为对照。

输出写入 ``abba_registered_analysis.json``，不修改 ``abba_analysis.json``。

用法::

    python scripts/slm/single_mode_abba_registered_20261130.py \
        --in data/debug/slm_transfer/b1_single_mode_20261130 \
        --out-dir report/shape_trials/single_mode_abba_20261130
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import shift as ndimage_shift

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

import single_mode_response_ratio_20261130 as rr

SCHEMA = "single_mode_abba_registered_analysis/1"
LABEL_RE = re.compile(r"^p(\d+)_Z(\d+)_([+-])(\d+(?:\.\d+)?)$")
CORR_MIN = 0.5


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """两幅图的 Pearson 相关系数。"""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    den = float(np.sqrt((x @ x) * (y @ y)))
    return float(x @ y / den) if den > 0.0 else float("nan")


def centroid(image: np.ndarray) -> tuple[float, float]:
    """按超过 50% 90 分位阈值的正部加权求质心（r, c）。"""
    img = np.asarray(image, dtype=np.float64)
    threshold = float(np.percentile(img, 90.0)) * 0.5
    mass = np.clip(img - threshold, 0.0, None)
    total = float(mass.sum())
    if total <= 0.0:
        return float(img.shape[0] / 2.0), float(img.shape[1] / 2.0)
    rows, cols = np.indices(img.shape)
    return float((rows * mass).sum() / total), float((cols * mass).sum() / total)


def load_manifest(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def measured_box(rows: list[dict[str, Any]]) -> tuple[int, int]:
    xs = np.asarray([float(row["spot_xy"][0]) for row in rows], dtype=np.float64)
    ys = np.asarray([float(row["spot_xy"][1]) for row in rows], dtype=np.float64)
    size = int(rr.CROP)
    return int(round(float(np.median(xs))) - size // 2), int(round(float(np.median(ys))) - size // 2)


def load_probe(
    row: dict[str, Any], out_dir: Path, x0: int, y0: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回（单位曝光均值、帧间方差、模型相位）。"""
    with np.load(out_dir / str(row["file"])) as state:
        raw = np.asarray(state["raw_frames"], dtype=np.float64)
        phase = np.asarray(state["model_phase"], dtype=np.float32)
    box = raw[:, y0 : y0 + int(rr.CROP), x0 : x0 + int(rr.CROP)] / float(row["exposure_ms"])
    return box.mean(axis=0), box.var(axis=0, ddof=1) / box.shape[0], phase


def predict(forward: rr.FrozenDefocusForward, phase: np.ndarray) -> np.ndarray:
    image = np.asarray(forward.predict(phase), dtype=np.float64)
    return image[0] if image.ndim == 3 else image


def pair_rows(rows: list[dict[str, Any]], mode: int, repeat: int) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]]
]:
    """选出同一 ``(repeat, mode)`` 内的 ABBA 四个探针。"""
    plus: list[dict[str, Any]] = []
    minus: list[dict[str, Any]] = []
    for row in rows:
        match = LABEL_RE.match(str(row["label"]))
        if match is None:
            continue
        probe_repeat, probe_mode, sign = int(match.group(1)), int(match.group(2)), match.group(3)
        if probe_repeat == repeat and probe_mode == mode:
            (plus if sign == "+" else minus).append(row)
    return plus, minus


def median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64))) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="in_dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fit", type=Path, default=rr.DEFAULT_FIT)
    parser.add_argument("--out", type=Path, default=None, help="JSON 输出；默认为 out-dir/abba_registered_analysis.json")
    args = parser.parse_args()

    rows = [row for row in load_manifest(args.in_dir / "manifest.json") if str(row["label"]).startswith("p")]
    if not rows:
        raise SystemExit("manifest.json 中没有 p** ABBA 探针")
    x0, y0 = measured_box(rows)
    fit = json.loads(args.fit.read_text(encoding="utf-8"))
    forward, origin = rr.build_forward(fit)

    # 实测基图质心取所有 (mode, repeat) 的 +/- 均值质心中位数，避免单块噪声控制平移。
    measured_base_centroids: list[tuple[float, float]] = []
    for mode in range(5, 12):
        for repeat in range(1, 7):
            plus, minus = pair_rows(rows, mode, repeat)
            if len(plus) != 2 or len(minus) != 2:
                continue
            images = [load_probe(row, args.in_dir, x0, y0)[0] for row in (*plus, *minus)]
            measured_base_centroids.append(centroid(np.mean(images, axis=0)))
    rows_median = np.median([v[0] for v in measured_base_centroids])
    cols_median = np.median([v[1] for v in measured_base_centroids])
    ref_r, ref_c = float(rows_median), float(cols_median)

    entries: list[dict[str, Any]] = []
    for mode in range(5, 12):
        for repeat in range(1, 7):
            plus, minus = pair_rows(rows, mode, repeat)
            if len(plus) != 2 or len(minus) != 2:
                continue
            m_plus = np.mean([load_probe(row, args.in_dir, x0, y0)[0] for row in plus], axis=0)
            m_minus = np.mean([load_probe(row, args.in_dir, x0, y0)[0] for row in minus], axis=0)
            m_base = 0.5 * (m_plus + m_minus)
            m_diff = m_plus - m_minus

            model_plus = predict(forward, load_probe(plus[0], args.in_dir, x0, y0)[2])
            model_minus = predict(forward, load_probe(minus[0], args.in_dir, x0, y0)[2])
            model_base = 0.5 * (model_plus + model_minus)
            model_diff = model_plus - model_minus

            mr, mc = centroid(m_base)
            pr, pc = centroid(model_base)
            offset_r, offset_c = ref_r - pr, ref_c - pc
            model_diff_registered = ndimage_shift(model_diff, (offset_r, offset_c), order=1)

            raw_corr = corr(m_diff, model_diff)
            registered_corr = corr(m_diff, model_diff_registered)
            diff_rms = float(np.sqrt((m_diff * m_diff).mean()))
            entries.append(
                {
                    "mode": mode,
                    "repeat": repeat,
                    "base_centroid_measured": [mr, mc],
                    "base_centroid_model": [pr, pc],
                    "model_offset_to_reference_px": [offset_r, offset_c],
                    "diff_rms": diff_rms,
                    "direction_correlation_raw": raw_corr,
                    "direction_correlation_registered": registered_corr,
                    "direction_verdict_raw": "pass" if raw_corr >= CORR_MIN else "fail",
                    "direction_verdict_registered": "pass" if registered_corr >= CORR_MIN else "fail",
                }
            )

    summary = {
        "n_entries": len(entries),
        "measured_box_origin_xy": [x0, y0],
        "measured_base_centroid_reference": [ref_r, ref_c],
        "correlation_min": CORR_MIN,
        "raw_correlation_median": median([row["direction_correlation_raw"] for row in entries]),
        "registered_correlation_median": median(
            [row["direction_correlation_registered"] for row in entries]
        ),
        "raw_pass_count": sum(row["direction_verdict_raw"] == "pass" for row in entries),
        "registered_pass_count": sum(row["direction_verdict_registered"] == "pass" for row in entries),
        "per_mode": {
            f"Z{mode}": {
                "raw_correlation_median": median(
                    [row["direction_correlation_raw"] for row in entries if row["mode"] == mode]
                ),
                "registered_correlation_median": median(
                    [row["direction_correlation_registered"] for row in entries if row["mode"] == mode]
                ),
            }
            for mode in range(5, 12)
        },
    }
    doc = {
        "schema": SCHEMA,
        "source_dir": str(args.in_dir),
        "fit_path": str(args.fit),
        "crop": int(rr.CROP),
        "summary": summary,
        "entries": entries,
    }
    out_path = args.out or (args.out_dir / "abba_registered_analysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"registered analysis -> {out_path}")


if __name__ == "__main__":
    main()
