"""离线对比零相位判据 1 的多种光强归一协议（只读，不改判据脚本）。

输出 data/debug/model_refit_20261127/normalization_protocol_comparison_20261128.json
不占用 SLM / CCD / 激光。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = REPO_ROOT / "data" / "debug" / "model_refit_20261127"
OUT = BASE / "normalization_protocol_comparison_20261128.json"


def _load_retry() -> dict[str, Any]:
    return json.loads(
        (BASE / "zero_phase_judgement_retry_20261127.json").read_text(encoding="utf-8")
    )


def _verify_light(directory: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(directory.glob("light_check*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "file": path.name,
                "t_utc": item.get("timestamp_utc"),
                "counts_per_ms": float(item["counts_per_ms"]),
                "exposure_ms": float(item["exposure_ms"]),
                "peak_counts": float(item["peak_counts"]),
            }
        )
    return rows


def main() -> int:
    judgement = _load_retry()
    retry_dir = BASE / "zero_phase_recapture_retry_1"
    fit_dir = BASE / "short_chain_1"
    series = _verify_light(retry_dir)
    stable = [row["counts_per_ms"] for row in series[1:]]
    stable_median = float(np.median(stable))
    fit_series = _verify_light(fit_dir)
    fit_counts = float(fit_series[0]["counts_per_ms"])

    # burst 边界用相邻 verify_light 读数：burst 1 取 post(1)，burst 2 取 pre(3)/post(4) 中位，
    # burst 3 取 pre(5)/post(6) 中位。light_check_1 是预热高点，按 judge 规则排除。
    burst_light = {
        1: float(series[1]["counts_per_ms"]),
        2: float(np.median([series[2]["counts_per_ms"], series[3]["counts_per_ms"]])),
        3: float(np.median([series[4]["counts_per_ms"], series[5]["counts_per_ms"]])),
    }
    burst_first = float(series[1]["counts_per_ms"])

    raw: dict[str, Any] = {}
    for name, factors in (
        ("no_normalization", {b: 1.0 for b in (1, 2, 3)}),
        (
            "anchor_xy_geometric_mean",
            {
                b: float(
                    np.sqrt(
                        item["light_factor_by_axis"]["x"]
                        * item["light_factor_by_axis"]["y"]
                    )
                )
                for b, item in ((item["burst"], item) for item in judgement["bursts"])
            },
        ),
        (
            "anchor_x_only",
            {
                item["burst"]: float(item["light_factor_by_axis"]["x"])
                for item in judgement["bursts"]
            },
        ),
        (
            "verify_light_within_session_vs_first",
            {b: value / burst_first for b, value in burst_light.items()},
        ),
        (
            "verify_light_within_session_vs_stable_median",
            {b: value / stable_median for b, value in burst_light.items()},
        ),
        (
            "verify_light_cross_session_vs_fit",
            {b: value / fit_counts for b, value in burst_light.items()},
        ),
    ):
        residuals: list[float] = []
        rows: list[dict[str, Any]] = []
        for item in judgement["bursts"]:
            burst = int(item["burst"])
            factor = factors[burst]
            residual = (
                float(item["model_zero_rate_counts_per_ms"]) * factor
                / float(item["zero_frames"]["median"])
                - 1.0
            )
            residuals.append(residual)
            rows.append(
                {
                    "burst": burst,
                    "light_factor": factor,
                    "model_rate": float(item["model_zero_rate_counts_per_ms"]),
                    "measured_rate": float(item["zero_frames"]["median"]),
                    "residual": residual,
                    "pass_20pct": bool(abs(residual) <= 0.2),
                }
            )
        raw[name] = {
            "factors": factors,
            "rows": rows,
            "max_abs_residual": float(max(abs(value) for value in residuals)),
            "residual_spread": float(max(residuals) - min(residuals)),
            "all_pass_20pct": bool(all(abs(value) <= 0.2 for value in residuals)),
            "spread_pass_10pp": bool(max(residuals) - min(residuals) <= 0.1),
        }

    result = {
        "schema": "ao_shaping.model_refit.normalization_protocol_comparison/1",
        "inputs": {
            "judgement": str(BASE / "zero_phase_judgement_retry_20261127.json"),
            "retry_dir": str(retry_dir),
            "fit_dir": str(fit_dir),
        },
        "verify_light": {
            "fit_counts_per_ms": fit_counts,
            "retry_stable_median_counts_per_ms": stable_median,
            "retry_series": series,
            "burst_light_counts_per_ms": burst_light,
            "burst_first_counts_per_ms": burst_first,
        },
        "protocols": raw,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"JSON: {OUT.relative_to(REPO_ROOT)}")
    for name, item in raw.items():
        print(
            f"{name}: max|res|={item['max_abs_residual']*100:.2f}% "
            f"spread={item['residual_spread']*100:.2f}pp "
            f"all_pass={item['all_pass_20pct']} spread_pass={item['spread_pass_10pp']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
