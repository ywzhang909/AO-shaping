# -*- coding: utf-8 -*-
"""B-1 新采集（ABBA 单模）的离线判读：β、方向一致性与可复现性。

输入是 ``scripts/slm/single_mode_abba_capture_20261130.py --execute`` 的目录：
``manifest.json`` + ``sample_%04d.npz``，探针 label 形如 ``p02_Z9_+0.10``，
每个 (mode, repeat) 内 ``+ - - +`` 紧邻，因此同一 sign 的两次探针可先合并，
再用 ``m ≈ α·c + β·p`` 把照度/曝光这类公共模分离出去。

两类判据分开报告，避免把「器件无响应」和「模型方向不对」混为一谈：

* **可测性**（与模型无关）：同号两次探针的相关系数、同 mode 相邻 repeat 的
  差分图相关系数、差分信噪比 ``|diff|rms / noise_rms``；
* **模型方向**：``direction_agreement`` 的 Pearson 相关（B-1 先验 ``≥ 0.5``）。

注册口径（2026-11-30 修正）：实测裁剪盒以**实测光斑质心**为心，物理预测模型的
预测图以模型自身 ``origin`` 为心 —— 冻结模型的 ``origin`` 与本轮光路相差约
（+92, −158) px，旧口径把实测盒放在暗区里，判读结果无效。

用法::

    python scripts/slm/single_mode_abba_analysis_20261130.py \
        --out data/debug/slm_transfer/b1_single_mode_20261130 \
        --out-dir report/shape_trials/single_mode_abba_20261130
"""

from __future__ import annotations

import argparse
import itertools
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
from ao_shaping.tools.slm.transfer.jacobian_guard import direction_agreement

SCHEMA = "single_mode_abba_analysis/2"
LABEL_RE = re.compile(r"^p(\d+)_Z(\d+)_([+-])(\d+(?:\.\d+)?)$")
#: B-1 的先验方向判据。
CORR_MIN = 0.5
#: 可测性判据：repeat 之间差分图相关与信噪比。
REPEAT_CORR_MIN = 0.5
SNR_MIN = 3.0


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """两幅图的 Pearson 相关系数（对增益不敏感）。"""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y / den) if den > 0.0 else float("nan")


def load_manifest(out: Path) -> list[dict[str, Any]]:
    """读 manifest，只留下能解析成 ABBA 探针且 npz 存在的行。"""
    rows = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    keep: list[dict[str, Any]] = []
    for row in rows:
        if LABEL_RE.match(str(row.get("label", ""))) is None:
            continue
        if (out / str(row["file"])).is_file():
            keep.append(row)
    return keep


class Reader:
    """按探针文件缓存逐帧 counts/ms 裁剪块，避免重复解压 18 MB 的 npz。"""

    def __init__(self, out: Path, x0: int, y0: int, size: int) -> None:
        self.out = out
        self.x0 = x0
        self.y0 = y0
        self.size = size
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """返回 ``(rate_frames, phase)``；``rate_frames`` 形状 ``(n, size, size)``。"""
        name = str(row["file"])
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        with np.load(self.out / name) as store:
            raw = np.asarray(store["raw_frames"])
            phase = np.asarray(store["model_phase"], dtype=np.float32)
        block = raw[:, self.y0 : self.y0 + self.size, self.x0 : self.x0 + self.size].astype(np.float64)
        exposure = float(row["exposure_ms"])
        if not math.isfinite(exposure) or exposure <= 0.0:
            raise ValueError(f"{name}: bad exposure_ms {row['exposure_ms']!r}")
        value = (block / exposure, phase)
        self._cache[name] = value
        return value


def group_probes(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, list[dict[str, Any]]]]:
    """把探针按 (mode, repeat) 分组，再按 sign 分开。"""
    grouped: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        match = LABEL_RE.match(str(row["label"]))
        mode, repeat, sign = int(match.group(2)), int(match.group(1)), match.group(3)
        bucket = grouped.setdefault((mode, repeat), {"+": [], "-": []})
        bucket[sign].append(row)
    return grouped


def sign_mean(reader: Reader, sel: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一个 sign 内所有探针的 ``(均值图, 均值方差, 相位)``。"""
    blocks = [reader.get(row)[0] for row in sel]
    stacked = np.concatenate(blocks, axis=0)
    mean = stacked.mean(axis=0)
    var = stacked.var(axis=0, ddof=1) / stacked.shape[0] if stacked.shape[0] > 1 else np.zeros_like(mean)
    return mean, var, reader.get(sel[0])[1]


def predict_image(forward: Any, phase: np.ndarray) -> np.ndarray:
    """物理预测模型预测图，压掉可能的批次维。"""
    image = np.asarray(forward.predict(phase), dtype=np.float64)
    return image[0] if image.ndim == 3 else image


def run(out: Path, fit_path: Path = rr.DEFAULT_FIT) -> dict[str, Any]:
    """执行整段判读并返回可落盘的 summary。"""
    rows = load_manifest(out)
    if not rows:
        raise SystemExit(f"{out} 里没有可解析的 ABBA 探针")

    fit = json.loads(Path(fit_path).read_text(encoding="utf-8"))
    forward, origin = rr.build_forward(fit)

    # 实测盒：以实测光斑质心为心（清单里的 spot_xy 是逐探针质心）。
    spot_x = float(np.median([float(r["spot_xy"][0]) for r in rows if r.get("spot_xy")]))
    spot_y = float(np.median([float(r["spot_xy"][1]) for r in rows if r.get("spot_xy")]))
    size = rr.CROP
    x0 = int(round(spot_x)) - size // 2
    y0 = int(round(spot_y)) - size // 2
    model_x0, model_y0 = rr.crop_origin(origin)
    reader = Reader(out, x0, y0, size)

    grouped = group_probes(rows)
    entries: list[dict[str, Any]] = []
    measured_maps: dict[int, list[np.ndarray]] = {}
    same_sign_corrs: list[float] = []

    for (mode, repeat), bucket in sorted(grouped.items()):
        if len(bucket["+"]) < 2 or len(bucket["-"]) < 2:
            continue
        mean_p, var_p, phase_p = sign_mean(reader, bucket["+"])
        mean_m, var_m, phase_m = sign_mean(reader, bucket["-"])
        amp = abs(float(LABEL_RE.match(str(bucket["+"][0]["label"])).group(4)))

        measured_diff = mean_p - mean_m
        predicted_diff = predict_image(forward, phase_p) - predict_image(forward, phase_m)
        common = 0.5 * (mean_p + mean_m)
        fitres = rr.two_term_fit(measured_diff, predicted_diff, common, var_p + var_m)
        agreement = direction_agreement(
            predict_image(forward, phase_p), predict_image(forward, phase_m), mean_p, mean_m
        )

        measured_rms = float(np.sqrt(np.mean(measured_diff**2)))
        noise_rms = float(np.sqrt(np.mean(var_p + var_m)))
        entry = {
            "mode": mode,
            "repeat": repeat,
            "amp_rad": amp,
            "n_probes": len(bucket["+"]) + len(bucket["-"]),
            "n_frames": int(sum(len(r["frames"]) for r in bucket["+"] + bucket["-"])),
            **fitres,
            "direction_correlation": float(agreement.correlation),
            "direction_verdict": str(agreement.verdict),
            "predicted_diff_rms": float(np.sqrt(np.mean(predicted_diff**2))),
            "measured_diff_rms": measured_rms,
            "noise_rms": noise_rms,
            "diff_snr": measured_rms / noise_rms if noise_rms > 0.0 else float("inf"),
            "amplitude_ratio": measured_rms / max(float(np.sqrt(np.mean(predicted_diff**2))), 1e-30),
        }
        entries.append(entry)
        measured_maps.setdefault(mode, []).append(measured_diff)

        # 同号两次探针（同一相位）之间的相关：测量可复现性的下限噪声。
        for sign, sel in (("+", bucket["+"]), ("-", bucket["-"])):
            del sign
            a = reader.get(sel[0])[0].mean(axis=0)
            b = reader.get(sel[1])[0].mean(axis=0)
            same_sign_corrs.append(corr(a, b))

    if not entries:
        raise SystemExit("没有完整的 (mode, repeat) 四探针块")

    # per-mode 汇总 + repeat 之间差分图的可复现性
    per_mode: dict[str, Any] = {}
    for mode in sorted({e["mode"] for e in entries}):
        subset = [e for e in entries if e["mode"] == mode]
        maps = measured_maps[mode]
        repeat_corrs = [corr(maps[i], maps[i + 1]) for i in range(len(maps) - 1)]
        betas = [e["beta"] for e in subset]
        corrs = [e["direction_correlation"] for e in subset if math.isfinite(e["direction_correlation"])]
        per_mode[f"Z{mode}"] = {
            "n_repeats": len(subset),
            "beta_median": float(np.median(betas)),
            "beta_min": float(np.min(betas)),
            "beta_max": float(np.max(betas)),
            "beta_rel_spread": float((np.max(betas) - np.min(betas)) / max(abs(float(np.median(betas))), 1e-12)),
            "direction_corr_median": float(np.median(corrs)) if corrs else None,
            "measured_rms_median": float(np.median([e["measured_diff_rms"] for e in subset])),
            "predicted_rms_median": float(np.median([e["predicted_diff_rms"] for e in subset])),
            "diff_snr_median": float(np.median([e["diff_snr"] for e in subset])),
            "repeat_corr_median": float(np.median(repeat_corrs)) if repeat_corrs else None,
            "repeat_corr_min": float(np.min(repeat_corrs)) if repeat_corrs else None,
        }

    modes = sorted(measured_maps)
    mean_maps = {mode: np.mean(measured_maps[mode], axis=0) for mode in modes}
    self_corr = {
        f"Z{a}_Z{b}": corr(mean_maps[a], mean_maps[b]) for a, b in itertools.combinations(modes, 2)
    }
    offdiag = [abs(v) for k, v in self_corr.items() if not k.startswith(tuple(f"Z{m}_Z{m}" for m in modes))]
    most_similar = sorted(self_corr.items(), key=lambda kv: -abs(kv[1]))[:6]

    corr_values = [e["direction_correlation"] for e in entries if math.isfinite(e["direction_correlation"])]
    repeat_med = [per_mode[f"Z{m}"]["repeat_corr_median"] for m in modes
                  if per_mode[f"Z{m}"]["repeat_corr_median"] is not None]
    snr_med = [per_mode[f"Z{m}"]["diff_snr_median"] for m in modes]

    summary = {
        "schema": SCHEMA,
        "source_dir": str(out),
        "fit_path": str(fit_path),
        "crop": size,
        "registration": {
            "measured_spot_xy": [spot_x, spot_y],
            "measured_box_origin_xy": [x0, y0],
            "model_origin_xy": [float(origin[0]), float(origin[1])],
            "model_box_origin_xy": [int(model_x0), int(model_y0)],
            "offset_px": [float(origin[0]) - spot_x, float(origin[1]) - spot_y],
            "note": "实测盒用实测质心，预测盒用模型 origin；两者不重合时必须分别裁剪。",
        },
        "n_probes": len(rows),
        "n_entries": len(entries),
        "modes": modes,
        "entries": entries,
        "per_mode": per_mode,
        "measurement_quality": {
            "same_sign_replicate_corr_median": float(np.median(same_sign_corrs)) if same_sign_corrs else None,
            "same_sign_replicate_corr_min": float(np.min(same_sign_corrs)) if same_sign_corrs else None,
            "repeat_corr_median": float(np.median(repeat_med)) if repeat_med else None,
            "diff_snr_median": float(np.median(snr_med)) if snr_med else None,
        },
        "measured_self_corr": self_corr,
        "measured_self_corr_abs_median_offdiag": float(np.median(offdiag)) if offdiag else None,
        "measured_self_corr_most_similar": [{"pair": k, "corr": v} for k, v in most_similar],
        "direction_corr_median": float(np.median(corr_values)) if corr_values else None,
        "direction_corr_min": float(np.min(corr_values)) if corr_values else None,
        "direction_corr_max": float(np.max(corr_values)) if corr_values else None,
        "verdict": {
            "corr_min_criterion": CORR_MIN,
            "repeat_corr_min_criterion": REPEAT_CORR_MIN,
            "snr_min_criterion": SNR_MIN,
            "measurable": bool(
                (np.median(repeat_med) if repeat_med else 0.0) >= REPEAT_CORR_MIN
                and (np.median(snr_med) if snr_med else 0.0) >= SNR_MIN
            ),
            "model_direction_pass": bool(corr_values and float(np.median(corr_values)) >= CORR_MIN),
            "n_agree": int(sum(1 for e in entries if e["direction_verdict"] == "agree")),
            "n_contradict": int(sum(1 for e in entries if e["direction_verdict"] == "contradict")),
            "n_insufficient": int(sum(1 for e in entries if e["direction_verdict"] == "insufficient_signal")),
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="ABBA 采集目录")
    parser.add_argument("--out-dir", type=Path, required=True, help="判读输出目录")
    parser.add_argument("--fit", type=Path, default=rr.DEFAULT_FIT, help="冻结前向 fit.json")
    args = parser.parse_args()

    summary = run(args.out, args.fit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / "abba_analysis.json"
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(
        {
            "n_entries": summary["n_entries"],
            "registration": summary["registration"],
            "measurement_quality": summary["measurement_quality"],
            "direction_corr_median": summary["direction_corr_median"],
            "verdict": summary["verdict"],
            "per_mode": {
                f"Z{m}": {k: v for k, v in summary["per_mode"][f"Z{m}"].items()
                          if k in ("beta_median", "direction_corr_median",
                                   "repeat_corr_median", "diff_snr_median")}
                for m in summary["modes"]
            },
        },
        indent=2,
        ensure_ascii=False,
    ))
    print(f"summary -> {target}")


if __name__ == "__main__":
    main()
