"""旋转后调制预检（两遍 F0/F2/F3，判据 P1–P5，中心窗方案 1）。

预注册：docs/dev/plans/modulation_precheck_postrotation_prereg_20261214.md（9b2e22ca 冻结）。
本文件当前只实现离线分析（--offline），不打开 SLM/CCD/激光；上机模式待用户放行后另加。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# ---- 冻结常量（与预注册 §1、§3 一致，勿改）----
PANEL_CENTRE = (1320.0, 824.5)
PRECHECK_RADIUS = 360.0
EXPOSURE_CAP_MS = 0.1
FULL_SCALE = 4095.0
GATE_LO, GATE_HI = 0.05, 0.95  # P1
REPEAT_TOL = 0.05  # P2
ENERGY_TOL = 0.10  # P3，参考 1.0
BACK_LO, BACK_HI = 0.90, 1.10  # P4
R0_PAIR_TOL_PX = 2.0
CENTROID_HALF = 200
CENTROID_THR = 0.25
CURVE_RADII = (1, 2, 3, 5, 8, 12, 20)  # 方案 3 附录


def _f(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


def centroid_near(f: np.ndarray, cx: float, cy: float, half: int, thr_frac: float) -> tuple[float, float]:
    """与 hwverify_s1b_discriminators_20261209._centroid_near 同口径。"""
    h, w = f.shape
    thr = thr_frac * f.max()
    y0, y1 = max(0, round(cy) - half), min(h, round(cy) + half + 1)
    x0, x1 = max(0, round(cx) - half), min(w, round(cx) + half + 1)
    sub = f[y0:y1, x0:x1]
    mask = sub >= thr
    if not mask.any():
        return math.nan, math.nan
    yy, xx = np.nonzero(mask)
    wgt = sub[mask]
    return x0 + float((xx * wgt).sum() / wgt.sum()), y0 + float((yy * wgt).sum() / wgt.sum())


def radial_hwhm(f: np.ndarray, x0: float, y0: float, rmax: int = 200) -> float:
    """F0 方位平均径向剖面（去中位数背景）首次降到峰值 50% 的半径。"""
    bg = float(np.median(f))
    h, w = f.shape
    ys, ye = max(0, int(y0) - rmax), min(h, int(y0) + rmax + 1)
    xs, xe = max(0, int(x0) - rmax), min(w, int(x0) + rmax + 1)
    sub = f[ys:ye, xs:xe] - bg
    yy, xx = np.mgrid[ys:ye, xs:xe]
    r = np.hypot(xx - x0, yy - y0)
    rb = np.floor(r).astype(int)
    sel = rb <= rmax
    prof = np.bincount(rb[sel], weights=sub[sel]) / np.maximum(np.bincount(rb[sel]), 1)
    half_level = 0.5 * prof[0]
    for i in range(1, prof.size):
        if prof[i] <= half_level:
            p0, p1 = prof[i - 1], prof[i]
            return float(i - 1 + (p0 - half_level) / (p0 - p1)) if p0 != p1 else float(i)
    return math.nan


def disk_ratio(num: np.ndarray, den: np.ndarray, x0: float, y0: float, r0: float) -> dict[str, float]:
    h, w = den.shape
    yy, xx = np.ogrid[0:h, 0:w]
    m = (xx - x0) ** 2 + (yy - y0) ** 2 <= r0**2
    raw = float(num[m].sum() / max(den[m].sum(), 1e-9))
    nb, db = num - np.median(num), den - np.median(den)
    bgsub = float(nb[m].sum() / max(db[m].sum(), 1e-9))
    return {"raw": raw, "bgsub": bgsub, "n_px": int(m.sum())}


def box_ratio(num: np.ndarray, den: np.ndarray, cx: int, cy: int, r: int) -> float:
    s = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
    return float(num[s].mean() / max(den[s].mean(), 1e-9))


def analyze_pass(f0: np.ndarray, f2: np.ndarray, f3: np.ndarray | None, exposure_ms: float | None) -> dict[str, Any]:
    f0, f2 = _f(f0), _f(f2)
    iy, ix = np.unravel_index(int(np.argmax(f0)), f0.shape)
    x0, y0 = centroid_near(f0, ix, iy, CENTROID_HALF, CENTROID_THR)
    r0 = radial_hwhm(f0, x0, y0)
    out: dict[str, Any] = {
        "f0_argmax": [int(ix), int(iy)],
        "centroid": [x0, y0],
        "R0_px": r0,
        "R": disk_ratio(f2, f0, x0, y0, r0),
        "E": float(f2.sum() / f0.sum()),
        "saturated_px": {"f0": int((f0 >= FULL_SCALE - 0.5).sum()), "f2": int((f2 >= FULL_SCALE - 0.5).sum())},
        "exposure_ms": exposure_ms,
        # 方案 2 / 3：只记录，不判定
        "appendix": {
            "scheme2_box_r2_at_argmax": box_ratio(f2, f0, int(ix), int(iy), 2),
            "scheme3_curve": {str(r): box_ratio(f2, f0, int(ix), int(iy), r) for r in CURVE_RADII},
        },
    }
    if f3 is not None:
        f3 = _f(f3)
        out["B"] = disk_ratio(f3, f0, x0, y0, r0)
        out["saturated_px"]["f3"] = int((f3 >= FULL_SCALE - 0.5).sum())
    else:
        out["B"] = None
    return out


def judge(passes: list[dict[str, Any]]) -> dict[str, Any]:
    chk: dict[str, Any] = {}
    rs = [p["R"]["raw"] for p in passes]
    chk["P1"] = all(GATE_LO < r < GATE_HI for r in rs)
    chk["P2"] = abs(rs[0] - rs[1]) <= REPEAT_TOL if len(rs) == 2 else None
    chk["P3"] = all(abs(p["E"] - 1.0) <= ENERGY_TOL for p in passes)
    bs = [p["B"]["raw"] if p["B"] else None for p in passes]
    chk["P4"] = None if None in bs else all(BACK_LO <= b <= BACK_HI for b in bs)
    exp_ok = all(p["exposure_ms"] is not None and p["exposure_ms"] <= EXPOSURE_CAP_MS for p in passes)
    chk["P5"] = exp_ok and all(v == 0 for p in passes for v in p["saturated_px"].values())
    r0s = [p["R0_px"] for p in passes]
    chk["R0_pair"] = abs(r0s[0] - r0s[1]) <= R0_PAIR_TOL_PX if len(r0s) == 2 else None

    if any(r >= GATE_HI for r in rs):
        verdict = "modulation_unconfirmed"
    elif any(v is None for v in chk.values()):
        verdict = "incomplete"  # 离线干跑缺 F3 / 第二遍时
    elif all(chk.values()):
        verdict = "PASS"
    else:
        verdict = "needs_decision"
    res = {"checks": chk, "verdict": verdict}
    if verdict == "PASS":
        res["R_post"] = float(np.mean(rs))
    return res


def offline(refdir: Path, exposure_ms: float | None) -> dict[str, Any]:
    f0 = np.load(refdir / "precheck_f0.npy")
    f2 = np.load(refdir / "precheck_f2.npy")
    f3p = refdir / "precheck_f3.npy"
    f3 = np.load(f3p) if f3p.exists() else None
    p = analyze_pass(f0, f2, f3, exposure_ms)
    return {
        "mode": "offline_dry_run",
        "note": "历史数据只作干跑校验，不作预注册 PASS/FAIL 依据（预注册 §4）",
        "refdir": str(refdir).replace("\\", "/"),
        "passes": [p],
        "judge": judge([p]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", type=Path, required=True, help="含 precheck_f0/f2(/f3).npy 的目录")
    ap.add_argument("--exposure-ms", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = offline(a.offline, a.exposure_ms)
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
