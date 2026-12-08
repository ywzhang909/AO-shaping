# -*- coding: utf-8 -*-
"""离线统一复算受照光瞳：同一判边算法 + 同一坐标/半径定义。

本脚本**不占用任何硬件**，只读已落盘的三次半平面扫描原始剖面，分别用两套
判边规则复算，产出可复核的 JSON 证据：

1. **当前规则** ``beam_extent.decide_profile``：全局 argmin 定位远边 +
   3% onset 定位近边，``radius = (fall_hi - fall_lo) / 2``（中心无关，
   对光束居中与否不敏感）。
2. **历史规则** ratio band：以剖面最低点为地板，取首次跌破
   ``floor * 1.10`` 的位置为远边，``radius = (edge - onset) / 2``。

为什么要两套：历史记录里 12-02 落盘的 ``verdict.radius_source`` 是
``scan_fall_width``（历史 ratio-band），而报告引用的 262 来自当前
``decide_profile``（argmin）。两套规则对同一份剖面给出不同值，必须并排
复算、明确标注，不得混用或把某一套的输出冒充另一套。

输入（全部为已落盘的原始扫描，只读不改）：

* ``data/debug/pupil_size_20261202/illumination_pupil_20261202_225047.json``
  （12-02，0.15 ms，32 步）
* ``data/debug/bench_forward_calib_20261208/pupil/illumination_pupil_20261208_191904.json``
  （12-08，0.15 ms，32 步；扩展名为 ``.brnh`` 但内容为 JSON）
* ``data/debug/bench_forward_calib_20261208/pupil/illumination_pupil_20261208_193341.json``
  （12-08，0.05 ms，64 步）

输出：``data/debug/bench_forward_calib_20261208/pupil_recompute_benchcalib_20261208.json``

口径约定（冻结，复算与现场复核共用）：

* 坐标：``positions_px`` 为面板像素坐标，原点为面板左上角。
* 半径：统一用中心无关的 ``radius = (远边 - 近边) / 2``，取 x/y 较小者。
* 曝光：复算不重选曝光，仅沿用落盘扫描的曝光，并在证据里记录
  ``flat_peak`` / ``floor`` 以供判断有效动态范围是否足够。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

LOG = logging.getLogger("ao_shaping.slm.pupil_recompute_benchcalib_20261208")

REPO_ROOT = Path(__file__).resolve().parents[2]
LANE_DATA = REPO_ROOT / "data" / "debug" / "bench_forward_calib_20261208"

SCAN_FILES = [
    (
        "12-02_0.15ms",
        REPO_ROOT / "data" / "debug" / "pupil_size_20261202"
        / "illumination_pupil_20261202_225047.json",
    ),
    (
        "12-08_0.15ms",
        LANE_DATA / "pupil"
        / "illumination_pupil_benchcalib_20261208.json"
        / "illumination_pupil_20261208_191904.json",
    ),
    (
        "12-08_0.05ms",
        LANE_DATA / "pupil"
        / "illumination_pupil_benchcalib_20261208_005ms.json"
        / "illumination_pupil_20261208_193341.json",
    ),
]

OUT_JSON = LANE_DATA / "pupil_recompute_benchcalib_20261208.json"

_ONSET_DROP = 0.03  # 与 beam_extent._ONSET_DROP 一致
_RATIO_BAND = 1.10  # 历史 ratio-band 阈值


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _rule_argmin(positions: list[int], rel: list[float]) -> dict[str, Any]:
    """当前 ``decide_profile`` 规则：全局 argmin 远边 + 3% onset 近边。

    若有效动态范围（flat - floor）不足 3% onset 阈值，剖面无法定位近边，
    该规则对本次扫描不可用——标记 ``radius_px=None`` 并注明，不伪造 0。
    """
    pos = np.asarray(positions, dtype=float)
    resp = np.asarray(rel, dtype=float)
    floor = float(resp.min())
    flat_ref = float(resp.max())
    dyn = flat_ref - floor
    edge_idx = int(np.argmin(resp))
    edge = int(pos[edge_idx])
    onset = 0
    for i, v in enumerate(resp):
        if v < 1.0 - _ONSET_DROP:
            onset = i
            break
    fall_lo = int(pos[onset])
    fall_hi = edge
    radius = (fall_hi - fall_lo) / 2.0
    if radius <= 0.0:
        return {
            "rule": "decide_profile_argmin",
            "floor_rel": floor,
            "flat_ref": flat_ref,
            "effective_dynamic_range": dyn,
            "onset_px": fall_lo,
            "edge_px": fall_hi,
            "fall_width_px": fall_hi - fall_lo,
            "radius_px": None,
            "note": (
                "onset >= edge (radius=%.1f <= 0): profile has no clear "
                "flat-top-then-fall structure; rule inapplicable" % radius
            ),
        }
    return {
        "rule": "decide_profile_argmin",
        "floor_rel": floor,
        "flat_ref": flat_ref,
        "onset_px": fall_lo,
        "edge_px": fall_hi,
        "fall_width_px": fall_hi - fall_lo,
        "radius_px": radius,
        "effective_dynamic_range": dyn,
    }


def _rule_ratio_band(positions: list[int], rel: list[float]) -> dict[str, Any]:
    """历史 ratio-band 规则：首次跌破 ``floor * 1.10`` 为远边。

    若 ``floor * 1.10 >= flat_ref``，band 阈值高于平顶响应，整个剖面都落入
    band，规则无法定位远边——标记 ``radius_px=None`` 并注明，不输出负半径。
    """
    pos = np.asarray(positions, dtype=float)
    resp = np.asarray(rel, dtype=float)
    floor = float(resp.min())
    flat_ref = float(resp.max())
    dyn = flat_ref - floor
    onset = 0
    for i, v in enumerate(resp):
        if v < 1.0 - _ONSET_DROP:
            onset = i
            break
    fall_lo = int(pos[onset])
    if floor * _RATIO_BAND >= flat_ref:
        return {
            "rule": "ratio_band",
            "floor_rel": floor,
            "flat_ref": flat_ref,
            "effective_dynamic_range": dyn,
            "onset_px": fall_lo,
            "edge_px": None,
            "fall_width_px": None,
            "radius_px": None,
            "note": (
                "band threshold floor*1.10=%.4f >= flat_ref=%.4f; "
                "entire profile in band; rule inapplicable"
                % (floor * _RATIO_BAND, flat_ref)
            ),
        }
    band = np.where(resp < floor * _RATIO_BAND)[0]
    edge = int(pos[int(band[0])])
    fall_lo = int(pos[onset])
    radius = (edge - fall_lo) / 2.0
    if radius <= 0.0:
        return {
            "rule": "ratio_band",
            "floor_rel": floor,
            "flat_ref": flat_ref,
            "effective_dynamic_range": dyn,
            "onset_px": fall_lo,
            "edge_px": edge,
            "fall_width_px": edge - fall_lo,
            "radius_px": None,
            "note": (
                "band edge %d <= onset %d (radius=%.1f <= 0): ratio band "
                "fires before the 3%% onset; rule inapplicable" % (edge, fall_lo, radius)
            ),
        }
    return {
        "rule": "ratio_band",
        "floor_rel": floor,
        "flat_ref": flat_ref,
        "onset_px": fall_lo,
        "edge_px": edge,
        "fall_width_px": edge - fall_lo,
        "radius_px": radius,
        "effective_dynamic_range": dyn,
    }


def _axis_summary(scan: dict[str, Any], axis: str) -> dict[str, Any]:
    ax = scan["axes"][axis]
    positions = ax["positions_px"]
    profile = ax["profile_rel"]
    return {
        "axis": axis,
        "stored_radius_px": ax["radius_px"],
        "stored_fall_lo_px": ax["fall_lo_px"],
        "stored_fall_hi_px": ax["fall_hi_px"],
        "stored_floor_rel": ax["floor_rel"],
        "flat_centroid_px": ax["flat_centroid"],
        "flat_peak": ax["flat_peak"],
        "argmin_rule": _rule_argmin(positions, profile),
        "ratio_band_rule": _rule_ratio_band(positions, profile),
    }


def _scan_summary(tag: str, scan: dict[str, Any]) -> dict[str, Any]:
    a = _axis_summary(scan, "x")
    b = _axis_summary(scan, "y")

    def _min_radius(rule_key: str) -> float | None:
        vals = [s[rule_key]["radius_px"] for s in (a, b)]
        vals = [v for v in vals if v is not None]
        return min(vals) if vals else None

    return {
        "tag": tag,
        "created": scan.get("created"),
        "exposure_ms": scan["exposure_ms"],
        "steps": scan["steps"],
        "core_radius_px": scan["core_radius_px"],
        "axes": {"x": a, "y": b},
        "argmin_rule_min_radius_px": _min_radius("argmin_rule"),
        "ratio_band_rule_min_radius_px": _min_radius("ratio_band_rule"),
        "stored_verdict_radius_px": scan["verdict"]["radius_px"],
        "stored_verdict_radius_source": scan["verdict"]["radius_source"],
        "stored_verdict_radius_uncertainty_px": scan["verdict"][
            "radius_uncertainty_px"
        ],
        "stored_verdict_centre_px": scan["verdict"]["scan_centre_panel_px"],
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summaries: list[dict[str, Any]] = []
    for tag, path in SCAN_FILES:
        if not path.exists():
            LOG.error("scan file missing: %s", path)
            summaries.append({"tag": tag, "error": "missing", "path": str(path)})
            continue
        scan = _load(path)
        summaries.append(_scan_summary(tag, scan))
        r_arg = summaries[-1].get("argmin_rule_min_radius_px")
        r_band = summaries[-1].get("ratio_band_rule_min_radius_px")
        LOG.info(
            "%s: argmin min_radius=%s ratio_band min_radius=%s stored=%.0f(%s)",
            tag,
            ("None" if r_arg is None else "%.1f" % r_arg),
            ("None" if r_band is None else "%.1f" % r_band),
            scan["verdict"]["radius_px"],
            scan["verdict"]["radius_source"],
        )

    evidence = {
        "script": "scripts/slm/pupil_recompute_benchcalib_20261208.py",
        "created_utc_note": "local run; created timestamp taken from each scan",
        "rules": {
            "argmin_rule": (
                "beam_extent.decide_profile: global argmin = far edge; "
                "3% onset = near edge; radius=(edge-onset)/2, centre-free"
            ),
            "ratio_band_rule": (
                "legacy: floor=min(profile_rel); edge=first pos where "
                "rel < floor*1.10; radius=(edge-onset)/2"
            ),
        },
        "coordinate_convention": "panel px, origin at panel top-left",
        "radius_convention": "centre-free (edge-onset)/2; take min over x,y",
        "scans": summaries,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(evidence, fh, ensure_ascii=False, indent=2)
    LOG.info("wrote %s", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
