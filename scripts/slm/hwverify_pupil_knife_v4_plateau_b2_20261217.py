"""光瞳中心刀口标定 v4 子任务 B2：平台 dome 的离线物理归因与最小平台分量模型（2026-12-17）。

性质：**纯离线诊断脚本**。不修改冻结 v2/v3 脚本、冻结采集数据与既有门禁阈值；
只读取 ``data/capture/pupil_knife_v3_20261216_retry/`` 的剖面与帧，汇总离线结论到
``data/debug/pupil_knife_v4_b2_20261217.json``。

内容分四段（``--sections`` 选择，默认全部）：
  1. ``attribution``    平台 dome 的物理归因证据链（剖面 dome、mod-32 采样别名、
                        帧特征协变、帧差定位、噪声底）；
  2. ``models``         平台分量模型族拟合（base/gain2/gain3/bg2/halo）与可辨识性审计；
  3. ``synthesis``      合成恢复与「扫描起点内移」可行性（真实经验 dome + 实测噪声）；
  4. ``g1``             模型化 G1 判据的原始/模型化统计对照。

判定口径：平台 dome 的模型化只用于 G1 与拟合诊断，**不得**用来放宽或推翻 v3 冻结门禁
（G6 阈值：``|corr_Rs|<0.95``、``se_R<=300``、``s∈[5,70]``、``rms_frac<=0.05``）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_module(name: str, rel: str) -> Any:
    """按文件路径加载冻结脚本模块（只读复用纯函数与常数，不复制实现）。"""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "slm" / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KV2 = _load_module("ke_v2", "hwverify_pupil_knife_v2_20261214.py")
KV3 = _load_module("ke_v3", "hwverify_pupil_knife_v3_20261215.py")

RUN_DIR = REPO_ROOT / "data" / "capture" / "pupil_knife_v3_20261216_retry"
OUT_DEFAULT = REPO_ROOT / "data" / "debug" / "pupil_knife_v4_b2_20261217.json"

HALVES: tuple[int, ...] = (32, 64, 96)
PLATEAU_LIMIT = {"x": 700.0, "y": 390.0}
PLATEAU_CUT = {"x": 694.0, "y": 388.5}
ZERO_LEAK_X, ZERO_LEAK_Y = float(KV3.ZERO_LEAK_X), float(KV3.ZERO_LEAK_Y)
ZERO_BOX = (1265.0, 1150.0)
# 合成前向的中心（v3 simulate 默认扰动中心）与冻结先验中心
CENTRE_SYNTH = (1055.0, 709.5)
CENTRE_PRIOR = (1050.0, 712.5)
TRUTHS: tuple[tuple[float, float], ...] = (
    (262.0, 40.0),
    (234.0, 40.0),
    (234.0, 60.0),
    (200.0, 60.0),
    (234.0, 132.0),
)
G6_CORR, G6_SE_R, G6_S_RANGE = 0.95, 300.0, (5.0, 70.0)

# 平台门（模型化 G1 建议，见 note §5）
MODELIZED_G1 = {
    "geom_min_W": 3.0,
    "plateau_res_rms_max": 0.05,
    "cov3_elev_ptp_max": 0.10,
}


# --------------------------------------------------------------------------- #
# 冻结数据读取
# --------------------------------------------------------------------------- #
def load_profiles(run_dir: Path = RUN_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    prof = json.loads((run_dir / "pupil_knife_v3_profiles.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / "pupil_knife_v3_manifest.json").read_text(encoding="utf-8"))
    return prof, man


def get_windows(prof: dict[str, Any]) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], list[tuple[str, np.ndarray, np.ndarray]]]:
    """按 (h=32,64,96) × (x,y) 取出六个剖面窗口（E_sub，已扣零级泄漏）。"""
    win_x: list[tuple[str, np.ndarray, np.ndarray]] = []
    win_y: list[tuple[str, np.ndarray, np.ndarray]] = []
    for h in ("32", "64", "96"):
        for axis, dst in (("x", win_x), ("y", win_y)):
            xs = np.asarray(prof[f"{axis}_xs"], dtype=np.float64)
            E = np.asarray(prof["halves"][h][f"{axis}_E_sub"], dtype=np.float64)
            dst.append((axis, xs, E))
    return win_x, win_y


# --------------------------------------------------------------------------- #
# 平台分量模型族
# --------------------------------------------------------------------------- #
def fit_model(
    segs: list[tuple[str, np.ndarray, np.ndarray]],
    kind: str = "base",
    *,
    nstart: bool = True,
    start_grid: list[tuple[float, float]] | None = None,
    centre0: tuple[float, float] | None = None,
) -> tuple[dict[str, Any], Any, list[float]]:
    """多窗联合拟合。

    ``pred = A·blurred_seg·(1+g_ax(u)) + a0 + a1·(xs−mean) + [b2·u²]``，
    其中 ``u=(xs−m_axis)/halfspan_axis``（按轴归一），``g_ax(u)=Σ_{k=1..ng} g_k u^k``。
    参数布局 ``[R, s, cx, cy, gx(ng), gy(ng), 每窗 (A, a0, a1[, b2])]``。
    """
    means = [float(x.mean()) for _, x, _ in segs]
    ranges = [float(np.ptp(E)) for _, _, E in segs]
    lo_x = min(float(x.min()) for _, x, _ in segs)
    hi_x = max(float(x.max()) for _, x, _ in segs)
    ax_u: dict[str, tuple[float, float]] = {}
    for ax in ("x", "y"):
        xs_all = np.concatenate([x for a, x, _ in segs if a == ax])
        m = 0.5 * (xs_all.min() + xs_all.max())
        hs = 0.5 * (xs_all.max() - xs_all.min())
        ax_u[ax] = (float(m), float(hs))

    def init_center(ax: str) -> float:
        for a, x, E in segs:
            if a == ax:
                return float(x[int(np.argmax(np.abs(np.gradient(E))))])
        return float(np.mean(means))

    cx0, cy0 = init_center("x"), init_center("y")
    if centre0 is not None:
        cx0, cy0 = float(centre0[0]), float(centre0[1])
    if kind == "base":
        ng, gw = 0, 0
    elif kind == "gain2":
        ng, gw = 2, 0
    elif kind == "gain3":
        ng, gw = 3, 0
    elif kind == "bg2":
        ng, gw = 0, 1
    else:
        raise ValueError(kind)

    def model(p: np.ndarray) -> np.ndarray:
        R, s, cxx, cxy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        idx = 4
        gx_p = p[idx:idx + ng]
        idx += ng
        gy_p = p[idx:idx + ng]
        idx += ng
        out = []
        for i, (ax, xs, E) in enumerate(segs):
            A, a0, a1 = float(p[idx]), float(p[idx + 1]), float(p[idx + 2])
            idx += 3
            b2 = 0.0
            if gw:
                b2 = float(p[idx])
                idx += 1
            seg = KV2.blurred_seg(xs, cxx if ax == "x" else cxy, R, s)
            if ng > 0:
                m, hs = ax_u[ax]
                u = (xs - m) / hs
                g = np.zeros_like(u)
                for k in range(ng):
                    g = g + (gx_p[k] if ax == "x" else gy_p[k]) * (u ** (k + 1))
                pred = A * seg * (1.0 + g) + a0 + a1 * (xs - means[i])
            else:
                pred = A * seg + a0 + a1 * (xs - means[i])
                if gw:
                    pred = pred + b2 * ((xs - means[i]) / ax_u[ax][1]) ** 2
            out.append((pred - E) / ranges[i])
        return np.concatenate(out)

    lo_l: list[float] = [KV3.R_MIN, KV3.S_MIN, lo_x, lo_x]
    hi_l: list[float] = [KV3.R_MAX, KV3.S_MAX, hi_x, hi_x]
    if ng > 0:
        lo_l += [-0.5] * (2 * ng)
        hi_l += [0.5] * (2 * ng)
    for r in ranges:
        lo_l += [0.2 * r, -np.inf, -np.inf]
        hi_l += [5.0 * r, np.inf, np.inf]
        if gw:
            lo_l += [-20.0 * r]
            hi_l += [20.0 * r]
    lo = np.array(lo_l)
    hi = np.array(hi_l)

    if start_grid is not None:
        pairs = list(start_grid)
    else:
        s0s = (10.0, 40.0, 80.0) if nstart else (40.0,)
        r0s = (200.0, 260.0, 320.0) if nstart else (260.0,)
        pairs = [(s0, r0) for s0 in s0s for r0 in r0s]
    starts: list[np.ndarray] = []
    for s0, r0 in pairs:
        p0: list[float] = [r0, s0, cx0, cy0]
        if ng > 0:
            p0 += [0.0] * (2 * ng)
        for i, (ax, xs, E) in enumerate(segs):
            p0 += [ranges[i], float(E.min()), 0.0]
            if gw:
                p0 += [0.0]
        starts.append(np.clip(np.array(p0, dtype=float), lo + 1e-9, hi - 1e-9))

    t0 = time.time()
    best = None
    for p0 in starts:
        sol = least_squares(model, p0, bounds=(lo, hi), diff_step=1e-3)
        if best is None or sol.cost < best.cost:
            best = sol
    J = best.jac
    dof = max(int(J.shape[0] - J.shape[1]), 1)
    try:
        cov = np.linalg.pinv(J.T @ J) * (2.0 * best.cost / dof)
        se = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        se = np.full(J.shape[1], np.nan)
        cov = None
    corr = (
        float(cov[0, 1] / (se[0] * se[1]))
        if cov is not None and se[0] > 0 and se[1] > 0 and np.isfinite(se[0] * se[1])
        else float("nan")
    )

    gi = 4
    gx = best.x[gi:gi + ng].tolist()
    gi += ng
    gy = best.x[gi:gi + ng].tolist()
    gi += ng
    wpar: list[list[float]] = []
    for _ in range(len(segs)):
        wpar.append(best.x[gi:gi + 3 + gw].tolist())
        gi += 3 + gw

    res_norm = model(best.x)
    out: dict[str, Any] = {
        "kind": kind,
        "converged": bool(best.success),
        "cost": float(best.cost),
        "R": float(best.x[0]),
        "s": float(best.x[1]),
        "cx_x": float(best.x[2]),
        "cx_y": float(best.x[3]),
        "gx": gx,
        "gy": gy,
        "corr_Rs": corr,
        "se_R": float(se[0]),
        "se_s": float(se[1]),
        "se_cx_x": float(se[2]),
        "se_cy": float(se[3]),
        "rms_frac": float(np.sqrt(2.0 * best.cost / J.shape[0])),
        "time": time.time() - t0,
        "cond": float(np.linalg.cond(J)) if J.shape[0] >= J.shape[1] else float("nan"),
        "n_par": int(J.shape[1]),
        "n_res": int(J.shape[0]),
        "wpar": wpar,
    }
    # 平台段（x<700 / y<390）残差 rms，按各窗 ptp 归一
    off = 0
    pl: list[float] = []
    for i, (ax, xs, E) in enumerate(segs):
        r = res_norm[off:off + xs.size]
        off += xs.size
        sel = xs < PLATEAU_LIMIT[ax]
        pl.append(float(np.sqrt(np.mean(r[sel] ** 2))))
    out["plateau_rms_norm"] = pl
    return out, best, ranges


def fit_halo(
    segs: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    nstart: int = 9,
) -> tuple[dict[str, Any], Any, list[float]]:
    """双半径混合诊断模型：内部半径 R 与光晕半径 R_w 的分段线性混合。"""
    means = [float(x.mean()) for _, x, _ in segs]
    ranges = [float(np.ptp(E)) for _, _, E in segs]
    lo_x = min(float(x.min()) for _, x, _ in segs)
    hi_x = max(float(x.max()) for _, x, _ in segs)

    def init_center(ax: str) -> float:
        for a, x, E in segs:
            if a == ax:
                return float(x[int(np.argmax(np.abs(np.gradient(E))))])
        return float(np.mean(means))

    cx0, cy0 = init_center("x"), init_center("y")

    def model(p: np.ndarray) -> np.ndarray:
        R, s, cxx, cxy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        fx, Rwx, fy, Rwy = p[4:8]
        idx = 8
        out = []
        for i, (ax, xs, E) in enumerate(segs):
            A, a0, a1 = p[idx:idx + 3]
            idx += 3
            c = cxx if ax == "x" else cxy
            f, Rw = (fx, Rwx) if ax == "x" else (fy, Rwy)
            seg = (1.0 - f) * KV2.blurred_seg(xs, c, R, s) + f * KV2.blurred_seg(xs, c, Rw, s)
            pred = A * seg + a0 + a1 * (xs - means[i])
            out.append((pred - E) / ranges[i])
        return np.concatenate(out)

    lo = np.array(
        [KV3.R_MIN, KV3.S_MIN, lo_x, lo_x, 0.0, 260.0, 0.0, 260.0]
        + [v for r in ranges for v in (0.2 * r, -np.inf, -np.inf)],
        dtype=float,
    )
    hi = np.array(
        [KV3.R_MAX, KV3.S_MAX, hi_x, hi_x, 0.6, 2500.0, 0.6, 2500.0]
        + [v for r in ranges for v in (5.0 * r, np.inf, np.inf)],
        dtype=float,
    )
    best = None
    t0 = time.time()
    for s0, r0 in [(s0, r0) for s0 in (10.0, 40.0, 80.0) for r0 in (200.0, 260.0, 320.0)][:nstart]:
        p0: list[float] = [r0, s0, cx0, cy0, 0.1, 600.0, 0.1, 600.0]
        for i, (_, _, E) in enumerate(segs):
            p0 += [ranges[i], float(E.min()), 0.0]
        p0a = np.clip(np.array(p0, dtype=float), lo + 1e-9, hi - 1e-9)
        sol = least_squares(model, p0a, bounds=(lo, hi), diff_step=1e-3)
        if best is None or sol.cost < best.cost:
            best = sol
    J = best.jac
    dof = max(int(J.shape[0] - J.shape[1]), 1)
    cov = np.linalg.pinv(J.T @ J) * (2.0 * best.cost / dof)
    se = np.sqrt(np.abs(np.diag(cov)))
    corr = float(cov[0, 1] / (se[0] * se[1]))
    res_norm = model(best.x)
    off = 0
    pl: list[float] = []
    for ax, xs, E in segs:
        r = res_norm[off:off + xs.size]
        off += xs.size
        sel = xs < PLATEAU_LIMIT[ax]
        pl.append(float(np.sqrt(np.mean(r[sel] ** 2))))
    out = {
        "kind": "halo",
        "R": float(best.x[0]),
        "s": float(best.x[1]),
        "cx_x": float(best.x[2]),
        "cx_y": float(best.x[3]),
        "halo": best.x[4:8].tolist(),
        "corr_Rs": corr,
        "se_R": float(se[0]),
        "se_s": float(se[1]),
        "rms_frac": float(np.sqrt(2.0 * best.cost / J.shape[0])),
        "cond": float(np.linalg.cond(J)),
        "n_par": int(J.shape[1]),
        "n_res": int(J.shape[0]),
        "n_windows": len(segs),
        "time": time.time() - t0,
        "plateau_rms_norm": pl,
    }
    return out, best, ranges


def cov_analysis(
    segs: list[tuple[str, np.ndarray, np.ndarray]], kind: str
) -> tuple[dict[str, Any], Any]:
    """拟合 + 形状参数块相关矩阵 + 列归一化 Jacobian 条件数。"""
    res, best, _ = fit_model(segs, kind)
    J = best.jac
    dof = max(int(J.shape[0] - J.shape[1]), 1)
    cov = np.linalg.pinv(J.T @ J) * (2.0 * best.cost / dof)
    sd = np.sqrt(np.abs(np.diag(cov)))
    ng = {"base": 0, "gain2": 2, "gain3": 3, "bg2": 0}[kind]
    k = 4 + 2 * ng
    cc = cov[:k, :k] / np.outer(sd[:k], sd[:k])
    cn = np.linalg.norm(J, axis=0)
    cn[cn == 0] = 1.0
    cond_scaled = float(np.linalg.cond(J / cn))
    out = {
        **{key: res[key] for key in ("R", "s", "cx_x", "cx_y", "corr_Rs", "se_R", "se_s",
                                     "rms_frac", "cond", "n_par", "n_res", "plateau_rms_norm")},
        "kind": kind,
        "n_windows": len(segs),
        "cond_scaled": cond_scaled,
        "names": ["R", "s", "cx", "cy"]
        + ([f"gx{i}" for i in range(1, ng + 1)] + [f"gy{i}" for i in range(1, ng + 1)] if ng else []),
        "corr_matrix": np.round(cc, 3).tolist(),
        "corr_gain_Rs": cc[4:k, 0:2].tolist() if ng else [],
    }
    return out, res


def g6_pass(res: dict[str, Any]) -> bool:
    """冻结 G6 门（不得因模型化而放宽）。"""
    return bool(
        abs(res["corr_Rs"]) < G6_CORR
        and res["se_R"] <= G6_SE_R
        and G6_S_RANGE[0] <= res["s"] <= G6_S_RANGE[1]
        and res["rms_frac"] <= 0.05
    )


# --------------------------------------------------------------------------- #
# 1. 物理归因（帧特征 / 帧差 / 平台 dome / mod-32 别名 / 噪声底）
# --------------------------------------------------------------------------- #
def _win_sum(f: np.ndarray, cx: float, cy: float, half: int, bg: float) -> float:
    h, w = f.shape
    x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half)
    y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half)
    return float((f[y0:y1, x0:x1].astype(np.float64) - bg).sum())


def _spot_local(f: np.ndarray, cx: float, cy: float, half: int, bg: float) -> dict[str, float]:
    h, w = f.shape
    x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half)
    y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half)
    s = f[y0:y1, x0:x1].astype(np.float64) - bg
    sc = np.clip(s, 0.0, None)
    tot = float(sc.sum())
    if tot <= 0:
        return {"cx": np.nan, "cy": np.nan, "sx": np.nan, "sy": np.nan, "peak": float(s.max())}
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mx = float((xx * sc).sum() / tot)
    my = float((yy * sc).sum() / tot)
    vx = float(((xx - mx) ** 2 * sc).sum() / tot)
    vy = float(((yy - my) ** 2 * sc).sum() / tot)
    return {"cx": mx, "cy": my, "sx": float(np.sqrt(vx)), "sy": float(np.sqrt(vy)),
            "peak": float(s.max())}


def extract_frame_features(
    run_dir: Path, prof: dict[str, Any], man: dict[str, Any]
) -> dict[str, np.ndarray]:
    """逐帧（h=64 扫描）提取一级窗能量、零级窗能量与光斑质心/宽度/峰值。"""
    out: dict[str, np.ndarray] = {}
    refs = man["references"]
    for axis in ("x", "y"):
        xs = np.asarray(prof[f"{axis}_xs"], dtype=np.float64)
        fo = refs[f"tilt_reference_{axis}"]["first_order_peak_cam"]
        n = xs.size
        cols = {k: np.zeros(n) for k in (
            "tot", "peak", "E32", "E64", "E96", "E160", "E240",
            "z32", "z64", "z96", "z160", "cx", "cy", "sx", "sy", "fopk",
        )}
        for i in range(n):
            f = np.load(run_dir / "frames" / f"sweep_{axis}_h64_{i:04d}.npy")
            bg = float(np.median(f))
            cols["tot"][i] = float(np.clip(f.astype(np.float64) - bg, 0.0, None).sum())
            cols["peak"][i] = float(f.max())
            for hh in (32, 64, 96, 160, 240):
                cols[f"E{hh}"][i] = _win_sum(f, fo[0], fo[1], hh, bg)
            for hh in (32, 64, 96, 160):
                cols[f"z{hh}"][i] = _win_sum(f, ZERO_BOX[0], ZERO_BOX[1], hh, bg)
            loc = _spot_local(f, fo[0], fo[1], 120, bg)
            cols["cx"][i] = loc["cx"]
            cols["cy"][i] = loc["cy"]
            cols["sx"][i] = loc["sx"]
            cols["sy"][i] = loc["sy"]
            cols["fopk"][i] = loc["peak"]
        for k, v in cols.items():
            out[f"{axis}_{k}"] = v
        out[f"{axis}_xs"] = xs
    return out


def _frame_pair_metrics(run_dir: Path, axis: str, ia: int, ib: int, fo: tuple[float, float]) -> dict[str, Any]:
    fa = np.load(run_dir / "frames" / f"sweep_{axis}_h64_{ia:04d}.npy").astype(np.float64)
    fb = np.load(run_dir / "frames" / f"sweep_{axis}_h64_{ib:04d}.npy").astype(np.float64)
    bg = float(np.median(fa))
    fa = fa - bg
    fb = fb - bg
    diff = fa - fb
    h, w = diff.shape

    def box(cx: float, cy: float, half: int) -> tuple[int, int, int, int]:
        return (max(0, int(cy) - half), min(h, int(cy) + half),
                max(0, int(cx) - half), min(w, int(cx) + half))

    y0, y1, x0, x1 = box(fo[0], fo[1], 64)
    w64 = float(diff[y0:y1, x0:x1].sum())
    y0, y1, x0, x1 = box(fo[0], fo[1], 128)
    w128 = float(diff[y0:y1, x0:x1].sum())
    y0, y1, x0, x1 = box(ZERO_BOX[0], ZERO_BOX[1], 64)
    wz = float(diff[y0:y1, x0:x1].sum())
    tot = float(diff.sum())
    y0, y1, x0, x1 = box(fo[0], fo[1], 64)
    mask = np.zeros_like(diff, dtype=bool)
    mask[y0:y1, x0:x1] = True
    ss = float((diff ** 2).sum())
    res = {
        "total": tot, "w64": w64, "w128": w128, "zero64": wz, "rest": tot - w128,
        "var_outside_fo": float((diff[~mask] ** 2).sum() / ss) if ss > 0 else float("nan"),
    }
    return res


def _diff_localize(run_dir: Path, axis: str, ia: int, ib: int, fo: tuple[float, float]) -> dict[str, Any]:
    fa = np.load(run_dir / "frames" / f"sweep_{axis}_h64_{ia:04d}.npy").astype(np.float64)
    fb = np.load(run_dir / "frames" / f"sweep_{axis}_h64_{ib:04d}.npy").astype(np.float64)
    diff = fa - fb
    h, w = diff.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rfo = np.hypot(xx - fo[0], yy - fo[1])
    rzero = np.hypot(xx - ZERO_BOX[0], yy - ZERO_BOX[1])
    mfo = rfo <= 96
    mzero = rzero <= 96
    mrest = ~mfo & ~mzero
    patch = diff[50:250, 50:450]
    sig = float(patch.std())
    ss_tot = float((diff ** 2).sum())
    ss_fo = float((diff[mfo] ** 2).sum())
    ss_rest = float((diff[mrest] ** 2).sum())
    var_f = 0.5 * (fa[50:250, 50:450].var() + fb[50:250, 50:450].var())
    exp_noise_rest = float(2.0 * var_f * mrest.sum())
    bg = float(np.median((fa + fb) / 2))
    spot = ((fa + fb) / 2 - bg)[mfo]
    d = diff[mfo]
    cos = float((d * spot).sum() / np.sqrt((d * d).sum() * (spot * spot).sum()))
    return {
        "diff_sum_FO96": float(diff[mfo].sum()),
        "diff_sum_rest": float(diff[mrest].sum()),
        "diff_sum_zero96": float(diff[mzero].sum()),
        "var_share_FO": float(ss_fo / ss_tot),
        "var_share_rest": float(ss_rest / ss_tot),
        "rest_over_noise2var": float(ss_rest / exp_noise_rest),
        "bg_std": sig,
        "FO_cos_diff_mean_spot": cos,
        "FO_diff_pos": float(d[d > 0].sum()),
        "FO_diff_neg": float(d[d < 0].sum()),
    }


def attribution_stage(run_dir: Path, prof: dict[str, Any], man: dict[str, Any]) -> dict[str, Any]:
    """平台 dome 的物理归因证据链。"""
    out: dict[str, Any] = {}
    # 噪声底（二阶差分稳健估计，MAD/span）
    noise: dict[str, Any] = {}
    for axis in ("x", "y"):
        xs = np.asarray(prof[f"{axis}_xs"], dtype=np.float64)
        for h in ("32", "64", "96"):
            E = np.asarray(prof["halves"][h][f"{axis}_E_sub"], dtype=np.float64)
            span = float(np.ptp(E))
            d2 = E[2:] - 2.0 * E[1:-1] + E[:-2]
            mad = float(np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6.0))
            sel = xs < PLATEAU_LIMIT[axis]
            d2p = E[sel][2:] - 2.0 * E[sel][1:-1] + E[sel][:-2]
            sigp = float(np.std(d2p) / np.sqrt(6.0))
            noise[f"{axis}_h{h}"] = {
                "mad_over_span": mad / span,
                "sigma_over_span": float(np.std(d2) / np.sqrt(6.0)) / span,
                "plateau_sigma_over_span": sigp / span,
            }
    out["noise_floor"] = noise

    feats = extract_frame_features(run_dir, prof, man)
    plateau_summary: dict[str, Any] = {}
    mod32: dict[str, Any] = {}
    frame_diff: dict[str, Any] = {}
    localize: dict[str, Any] = {}

    for axis in ("x", "y"):
        xs = np.asarray(prof[f"{axis}_xs"], dtype=np.float64)
        lim = PLATEAU_LIMIT[axis]
        idx = np.where(xs < lim)[0]
        E_sub = np.asarray(prof["halves"]["64"][f"{axis}_E_sub"], dtype=np.float64)
        E32 = np.asarray(prof["halves"]["32"][f"{axis}_E_sub"], dtype=np.float64)
        E96 = np.asarray(prof["halves"]["96"][f"{axis}_E_sub"], dtype=np.float64)
        E_norm = np.asarray(prof["halves"]["64"][f"{axis}_E_norm"], dtype=np.float64)

        # 平台 dome 的形状（窗口和与剖面能量两种口径）
        frac_e = feats[f"{axis}_E64"]
        frac = (frac_e - frac_e.min()) / (frac_e.max() - frac_e.min())
        p4 = np.polyfit(xs[idx], frac[idx], 4)
        fit = np.polyval(p4, xs[idx])
        ripple = frac[idx] - fit
        w32 = 2.0 * np.pi / 32.0
        X = xs[idx]
        A = np.stack([np.cos(w32 * X), np.sin(w32 * X), np.cos(2 * w32 * X), np.sin(2 * w32 * X)], axis=1)
        coef, *_ = np.linalg.lstsq(A, ripple, rcond=None)
        ipk = int(idx[np.argmax(frac[idx])])
        plate = {
            "plateau_idx": [int(idx[0]), int(idx[-1])],
            "plateau_edge": [float(xs[idx[0]]), float(xs[idx[-1]])],
            "frac_start": float(frac[0]),
            "frac_peak": float(frac[ipk]),
            "peak_edge": float(xs[ipk]),
            "frac_end": float(frac[idx[-1]]),
            "poly4_range": [float(fit.min()), float(fit.max())],
            "ripple_rms": float(ripple.std()),
            "ripple_ptp": float(np.ptp(ripple)),
            "sine_amp_p32": float(np.hypot(coef[0], coef[1])),
            "sine_amp_p16": float(np.hypot(coef[2], coef[3])),
            "corr_tot_frac": float(np.corrcoef(feats[f"{axis}_tot"][idx], frac[idx])[0, 1]),
            "corr_z64_frac": float(np.corrcoef(feats[f"{axis}_z64"][idx], frac[idx])[0, 1]),
            "relstd": {
                "tot": float(np.std(feats[f"{axis}_tot"][idx]) / np.mean(feats[f"{axis}_tot"][idx])),
                "E32": float(np.std(E32[idx]) / np.mean(E32[idx])),
                "E64": float(np.std(E_sub[idx]) / np.mean(E_sub[idx])),
                "E96": float(np.std(E96[idx]) / np.mean(E96[idx])),
                "E240": float(np.std(feats[f"{axis}_E240"][idx]) / np.mean(feats[f"{axis}_E240"][idx])),
            },
            "ratio_mean": {
                "E32_over_E64": float(np.mean((E32 / E_sub)[idx])),
                "E96_over_E64": float(np.mean((E96 / E_sub)[idx])),
                "E240_over_E64": float(np.mean((feats[f"{axis}_E240"] / E_sub)[idx])),
            },
            "ratio_relstd": {
                "E32_over_E64": float(np.std((E32 / E_sub)[idx]) / np.mean((E32 / E_sub)[idx])),
                "E96_over_E64": float(np.std((E96 / E_sub)[idx]) / np.mean((E96 / E_sub)[idx])),
            },
        }
        totp = feats[f"{axis}_tot"][idx]
        enp = E_norm[idx]
        areg = np.stack([np.ones_like(totp), totp - totp.mean()], axis=1)
        coef, *_ = np.linalg.lstsq(areg, enp, rcond=None)
        res2 = enp - areg @ coef
        plate["En_tot"] = {
            "slope": float(coef[1]),
            "r2": float(1.0 - res2.var() / enp.var()),
            "en_relstd": float(enp.std() / enp.mean()),
            "resid_relstd": float(res2.std() / enp.mean()),
            "tot_relstd": float(totp.std() / totp.mean()),
        }
        for nm, key in (("cx", "cx"), ("cy", "cy"), ("sx", "sx"), ("sy", "sy"), ("fopk", "fopk")):
            v = feats[f"{axis}_{key}"][idx]
            plate[f"{nm}"] = {
                "mean": float(np.mean(v)), "std": float(np.std(v)),
                "min": float(np.min(v)), "max": float(np.max(v)),
                "corr_frac": float(np.corrcoef(v, frac[idx])[0, 1]),
            }
        plateau_summary[axis] = plate

        # mod-32 采样别名：平台残差按 edge mod 32 分组
        En_fit = np.polyval(np.polyfit(xs[idx], E_norm[idx], 4), xs[idx])
        res_e = E_norm[idx] - En_fit
        cls = np.round(xs[idx]).astype(int) % 32
        uniq = np.unique(cls)
        means = [float(res_e[cls == u].mean()) for u in uniq]
        amp32 = (max(means) - min(means)) / float(E_norm[idx].mean())
        # 周期谐波拟合（按帧序号，周期 2/4/8 帧；另含 poly5 去趋势）
        n = int(idx[-1] + 1)
        v = E_norm[:n] / float(E_norm[:n].mean())
        t = np.arange(n, dtype=float)
        cols = [t ** k for k in range(6)]
        for per in (2.0, 4.0, 8.0, 16.0):
            cols.append(np.cos(2.0 * np.pi * t / per))
            cols.append(np.sin(2.0 * np.pi * t / per))
        X = np.stack(cols, axis=1)
        coef_h, *_ = np.linalg.lstsq(X, v, rcond=None)
        r_h = v - X @ coef_h
        dof = n - X.shape[1]
        s2 = float(r_h @ r_h) / dof
        se_h = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        harm: dict[str, Any] = {}
        j = 6
        for per in (2.0, 4.0, 8.0, 16.0):
            a, b = coef_h[j], coef_h[j + 1]
            sa, sb = se_h[j], se_h[j + 1]
            amp = float(np.hypot(a, b))
            amp_se = float(np.sqrt((a * a * sa * sa + b * b * sb * sb) / (a * a + b * b)))
            harm[f"per{int(per)}"] = {
                "amp_frac_of_mean_pct": amp * 100.0,
                "se_pct": amp_se * 100.0,
                "t": amp / amp_se,
            }
            j += 2
        mod32[axis] = {
            "classes": [int(u) for u in uniq],
            "class_resmean": means,
            "relptp": float(amp32),
            "residual_std": float(res_e.std()),
            "harmonics": harm,
        }

        # 帧差定位（平台 peak/start/end 三帧）
        fo = tuple(float(x) for x in man["references"][f"tilt_reference_{axis}"]["first_order_peak_cam"])
        ist, iend = int(idx[0]), int(idx[-1])
        ipk64 = int(idx[np.argmax(E_sub[idx])])
        frame_diff[axis] = {
            "peak_idx": ipk64,
            "pairs": {
                "peak-start": _frame_pair_metrics(run_dir, axis, ipk64, ist, fo),
                "peak-end": _frame_pair_metrics(run_dir, axis, ipk64, iend, fo),
                "end-start": _frame_pair_metrics(run_dir, axis, iend, ist, fo),
            },
        }
        localize[axis] = {
            "peak-end": _diff_localize(run_dir, axis, ipk64, iend, fo),
            "peak-start": _diff_localize(run_dir, axis, ipk64, ist, fo),
        }

    out["plateau_dome"] = plateau_summary
    out["mod32_alias"] = mod32
    out["frame_diff"] = frame_diff
    out["diff_localize"] = localize
    return out


# --------------------------------------------------------------------------- #
# 2. 模型族拟合与可辨识性审计
# --------------------------------------------------------------------------- #
def models_stage(segs: list[tuple[str, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in ("base", "gain2", "gain3", "bg2"):
        res, _ = cov_analysis(segs, kind)
        res["G6_pass"] = g6_pass(res)
        out[kind] = res
    halo, _best, _ = fit_halo(segs)
    halo["G6_pass"] = g6_pass(halo)
    out["halo"] = halo

    def cut(sel_lo: float, sel_y: float, hi_x: float | None = None, hi_y: float | None = None):
        res = []
        for ax, xs, E in segs:
            sel = xs >= (sel_lo if ax == "x" else sel_y)
            if hi_x is not None and ax == "x":
                sel &= xs <= hi_x
            if hi_y is not None and ax == "y":
                sel &= xs <= hi_y
            res.append((ax, xs[sel].copy(), E[sel].copy()))
        return res

    ctrl: dict[str, Any] = {}
    for name, cs in (("no_hi_plateau", cut(PLATEAU_CUT["x"], PLATEAU_CUT["y"])),
                     ("transition_band", cut(PLATEAU_CUT["x"], PLATEAU_CUT["y"], 1338.0, 1048.0))):
        r, _ = cov_analysis(cs, "base")
        ctrl[name] = {**r, "n_per_win": [len(x) for _, x, _ in cs]}
    out["controls"] = ctrl
    return out


# --------------------------------------------------------------------------- #
# 3. 合成前向（经验 dome + 实测噪声）与合成恢复 / 起点内移
# --------------------------------------------------------------------------- #
class FastForward:
    """与 v3 ``_diffraction_raw`` 位相同的快版前向（已逐点验证：relmax=absmax=0）。"""

    def __init__(self, run_dir: Path = RUN_DIR):
        self.run_dir = run_dir
        self.h = int(KV3.PANEL_H)
        self.w = int(KV3.PANEL_W)
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        self.yy = yy.astype(np.float32)
        self.xx = xx.astype(np.float32)
        fy = np.fft.fftshift(np.fft.fftfreq(self.h))[:, None]
        fx = np.fft.fftshift(np.fft.fftfreq(self.w))[None, :]
        recip = KV3.EXPECTED_SHIFT_CAM * KV3.PERIOD
        self.wins = {
            hh: (np.abs(fx * recip) <= hh) & (np.abs(fy * recip) <= hh)
            for hh in KV3.HALVES
        }
        self.ex = KV3.sweep_edges(CENTRE_SYNTH[0])
        self.ey = KV3.sweep_edges(CENTRE_SYNTH[1])
        prof = json.loads((run_dir / "pupil_knife_v3_profiles.json").read_text(encoding="utf-8"))
        self.prof = prof
        self.noise = self._measured_noise(prof)
        self.dome = self._empirical_dome(prof)
        self._raw_cache: dict[float, dict[tuple[str, int], np.ndarray]] = {}

    def diffraction_raw(self, axis: str, edges: np.ndarray, *, R: float,
                        centre: tuple[float, float], half: int) -> np.ndarray:
        r2 = ((self.xx - centre[0]) ** 2 + (self.yy - centre[1]) ** 2) / (R * R)
        illum = (r2 <= 1.0).astype(np.float32)
        coord = self.xx if axis == "x" else self.yy
        cmin = float(coord[illum > 0].min())
        cmax = float(coord[illum > 0].max())
        win = self.wins[half]
        F = np.fft.fftshift(np.fft.fft2(illum))
        full = float((np.abs(F[win]) ** 2).sum())
        out = np.empty(edges.size, dtype=np.float64)
        for i, e in enumerate(edges):
            if e <= cmin:
                out[i] = full
            elif e > cmax:
                out[i] = 0.0
            else:
                F = np.fft.fftshift(np.fft.fft2(illum * (coord >= e).astype(np.float32)))
                out[i] = float((np.abs(F[win]) ** 2).sum())
        return out

    def diffraction_raw_multi(
        self,
        axis: str,
        edges: np.ndarray,
        *,
        R: float,
        centre: tuple[float, float],
        halves: tuple[int, ...],
    ) -> dict[int, np.ndarray]:
        """一次逐点 FFT 同时给出多个一级窗口的能量（与 ``diffraction_raw`` 同式）。"""
        r2 = ((self.xx - centre[0]) ** 2 + (self.yy - centre[1]) ** 2) / (R * R)
        illum = (r2 <= 1.0).astype(np.float32)
        coord = self.xx if axis == "x" else self.yy
        cmin = float(coord[illum > 0].min())
        cmax = float(coord[illum > 0].max())
        wins = {int(h): self.wins[int(h)] for h in halves}
        Ffull = np.fft.fftshift(np.fft.fft2(illum))
        Pfull = np.abs(Ffull) ** 2
        full = {h: float(Pfull[wins[h]].sum()) for h in wins}
        out = {int(h): np.empty(edges.size, dtype=np.float64) for h in halves}
        for i, e in enumerate(edges):
            if e <= cmin:
                for h in halves:
                    out[int(h)][i] = full[int(h)]
            elif e > cmax:
                for h in halves:
                    out[int(h)][i] = 0.0
            else:
                F = np.fft.fftshift(
                    np.fft.fft2(illum * (coord >= e).astype(np.float32))
                )
                P = np.abs(F) ** 2
                for h in halves:
                    out[int(h)][i] = float(P[wins[int(h)]].sum())
        return out

    def verify_fast(self) -> dict[str, float]:
        """与冻结 v3 原版逐点比较（R=262，x 轴，h=64）。"""
        centre = CENTRE_SYNTH
        a = self.diffraction_raw("x", self.ex, R=262.0, centre=centre, half=64)
        b = KV3._diffraction_raw("x", self.ex, R=262.0, centre=centre, half=64)
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-30)
        return {
            "relmax": float(np.max(rel)),
            "absmax": float(np.max(np.abs(a - b))),
            "argmax": int(np.argmax(np.abs(a - b))),
        }

    @staticmethod
    def _measured_noise(prof: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        wx, wy = get_windows(prof)
        for axis, ws in (("x", wx), ("y", wy)):
            vals = []
            for _ax, xs, E in ws:
                fr = E / np.mean(E)
                sel = xs < PLATEAU_LIMIT[axis]
                v = fr[sel]
                d2 = v[2:] - 2.0 * v[1:-1] + v[:-2]
                mad = float(np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6.0))
                span = float(np.ptp(E))
                vals.append(mad * float(np.mean(E)) / span)
            out[axis] = float(np.median(vals))
        return out

    @staticmethod
    def _empirical_dome(prof: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """由冻结 h=64 剖面平台段拟合三次多项式，按平台均值归一，域外冻结。"""
        dom: dict[str, dict[str, Any]] = {}
        for axis in ("x", "y"):
            xs = np.asarray(prof[f"{axis}_xs"], dtype=np.float64)
            E = np.asarray(prof["halves"]["64"][f"{axis}_E_sub"], dtype=np.float64)
            sel = xs < PLATEAU_LIMIT[axis]
            u_pl = (xs - 0.5 * (xs.min() + xs.max())) / (0.5 * (xs.max() - xs.min()))
            coef = np.polyfit(u_pl[sel], E[sel] / float(np.mean(E[sel])), 3)
            u0, u1 = float(u_pl[sel].min()), float(u_pl[sel].max())
            dom[axis] = {"coef": coef, "u_range": (u0, u1)}
        return dom

    def dome_gain(self, axis: str, edges: np.ndarray) -> np.ndarray:
        d = self.dome[axis]
        xs_ref = np.asarray(self.prof[f"{axis}_xs"], dtype=np.float64)
        u = (edges - 0.5 * (xs_ref.min() + xs_ref.max())) / (0.5 * (xs_ref.max() - xs_ref.min()))
        u = np.clip(u, d["u_range"][0], d["u_range"][1])
        return np.polyval(d["coef"], u) - 1.0

    def get_raw(self, R: float) -> dict[tuple[str, int], np.ndarray]:
        if R in self._raw_cache:
            return self._raw_cache[R]
        d: dict[tuple[str, int], np.ndarray] = {}
        for axis, edges in (("x", self.ex), ("y", self.ey)):
            for h in HALVES:
                d[(axis, h)] = self.diffraction_raw(axis, edges, R=R, centre=CENTRE_SYNTH, half=h)
        self._raw_cache[R] = d
        return d

    def build_windows(
        self, R: float, s: float, dome: bool, rng: np.random.Generator, trim: int = 0
    ) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], list[tuple[str, np.ndarray, np.ndarray]]]:
        raw = self.get_raw(R)
        wx: list[tuple[str, np.ndarray, np.ndarray]] = []
        wy: list[tuple[str, np.ndarray, np.ndarray]] = []
        for h in HALVES:
            for axis, edges, dst, zl in (
                ("x", self.ex, wx, ZERO_LEAK_X),
                ("y", self.ey, wy, ZERO_LEAK_Y),
            ):
                E = KV3._blur1d(edges, raw[(axis, h)], s)
                if dome:
                    g = self.dome_gain(axis, edges)
                    E = E * (1.0 + g)
                span = float(np.ptp(E))
                E = E + rng.normal(0.0, self.noise[axis] * span, E.size)
                E = E - zl * float(np.median(E[-max(1, E.size // 8):]))
                if trim > 0:
                    e2, E2 = edges[trim:], E[trim:]
                else:
                    e2, E2 = edges, E
                dst.append((axis, np.asarray(e2, dtype=np.float64).copy(),
                            np.asarray(E2, dtype=np.float64).copy()))
        return wx, wy


def g1_raw_stats(wx: list[tuple[str, np.ndarray, np.ndarray]],
                 wy: list[tuple[str, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for axis, ws in (("x", wx), ("y", wy)):
        _a, xs, E = ws[1]
        d = KV3.window_profile_design(xs, E)
        lw = KV2.levels_and_widths(xs, E)
        lo, hi = float(lw["lo"]), float(lw["hi"])
        span = hi - lo
        out[axis] = {
            "E0_over_span": float((E[0] - lo) / span) if np.isfinite(span) and span != 0 else None,
            "lead_hi": int(d["lead_hi"]),
            "start_is_plateau": bool(d["start_is_plateau"]),
            "end_is_plateau": bool(d["end_is_plateau"]),
        }
    return out


def summarize_fit(tag: str, res: dict[str, Any]) -> dict[str, Any]:
    return {
        "tag": tag,
        "R": res["R"], "s": res["s"], "cx_x": res["cx_x"], "cx_y": res["cx_y"],
        "corr_Rs": res["corr_Rs"], "se_R": res["se_R"], "se_s": res["se_s"],
        "rms_frac": res["rms_frac"], "cond": res["cond"],
        "gx": res.get("gx"), "gy": res.get("gy"),
        "G6_pass": g6_pass(res),
    }


def synthesis_stage(prof: dict[str, Any]) -> dict[str, Any]:
    fwd = FastForward()
    out: dict[str, Any] = {
        "noise_rel": fwd.noise,
        "centre": [CENTRE_SYNTH[0], CENTRE_SYNTH[1]],
        "fast_forward_check": fwd.verify_fast(),
        "empirical_dome": {},
        "truths": [],
        "b3_synthetic": [],
    }
    for axis in ("x", "y"):
        xs_ref = np.asarray(prof[f"{axis}_xs"], dtype=np.float64)
        edges = fwd.ex if axis == "x" else fwd.ey
        g = fwd.dome_gain(axis, edges)
        sel = edges < PLATEAU_LIMIT[axis]
        out["empirical_dome"][axis] = {
            "ptp": float(np.ptp(g[sel])),
            "start": float(g[0]),
            "end": float(g[-1]),
        }
    t_all = time.time()
    for idx, (Rt, st) in enumerate(TRUTHS):
        rec: dict[str, Any] = {"R_true": Rt, "s_true": st, "conditions": {}}
        for dome in (False, True):
            cname = "dome" if dome else "nodome"
            rng = np.random.default_rng(20261217 + 100 * idx + (7 if dome else 0))
            wx, wy = fwd.build_windows(Rt, st, dome, rng)
            segs = wx + wy
            crec: dict[str, Any] = {"G1_raw": g1_raw_stats(wx, wy)}
            for kind in ("base", "gain2"):
                res, _best, _ = fit_model(
                    segs, kind,
                    start_grid=[(40.0, 260.0), (st, Rt)],
                    centre0=CENTRE_SYNTH,
                )
                crec[kind] = summarize_fit(kind, res)
                logger.info(
                    "truth R={:.0f} s={:.0f} {} {}: fit R={:.1f} s={:.1f} corr={:.3f} se_R={:.1f} "
                    "rms={:.4f} G6={}", Rt, st, cname, kind, res["R"], res["s"],
                    res["corr_Rs"], res["se_R"], res["rms_frac"], crec[kind]["G6_pass"],
                )
            rec["conditions"][cname] = crec
        rec["G1_raw"] = rec["conditions"]["dome"]["G1_raw"]
        out["truths"].append(rec)

    for Rt, st, overshoot in ((262.0, 40.0, 500.0), (234.0, 60.0, 500.0), (234.0, 60.0, 250.0)):
        trim = int(round(((1172.0 - Rt) - overshoot) / 8.0))
        trim = max(trim, 0)
        rng = np.random.default_rng(777 + int(overshoot) + int(Rt))
        wx, wy = fwd.build_windows(Rt, st, True, rng, trim=trim)
        rec_b3: dict[str, Any] = {
            "R_true": Rt, "s_true": st,
            "overshoot_from_pupil_edge_px": overshoot,
            "overshoot_orig_px": 1172.0 - Rt,
            "trim_idx": trim,
            "n_samples": [int(wx[1][1].size), int(wy[1][1].size)],
            "G1_raw": g1_raw_stats(wx, wy),
        }
        segs = wx + wy
        for kind in ("base", "gain2"):
            res, _best, _ = fit_model(
                segs, kind,
                start_grid=[(st, Rt), (40.0, 260.0)],
                centre0=CENTRE_SYNTH,
            )
            rec_b3[kind] = summarize_fit(kind, res)
            logger.info(
                "B3 R={:.0f} s={:.0f} overshoot={:.0f} trim={} {}: R={:.1f} s={:.1f} "
                "corr={:.3f} se_R={:.1f} rms={:.4f} G6={}", Rt, st, overshoot, trim, kind,
                res["R"], res["s"], res["corr_Rs"], res["se_R"], res["rms_frac"],
                rec_b3[kind]["G6_pass"],
            )
        out["b3_synthetic"].append(rec_b3)
    out["elapsed_s"] = round(time.time() - t_all, 1)
    return out


# --------------------------------------------------------------------------- #
# 4. 模型化 G1 判据统计（原始 vs 去平台分量）
# --------------------------------------------------------------------------- #
def g1_modelized_stage(segs: list[tuple[str, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """在冻结 v3 剖面上用规范 gain2 拟合，给出 G1 原始/模型化逐窗统计与门判定。

    模型化 G1 的两条判据（仅作用于 G1 的「两端平台可达」前提，不动 G2–G6）：
      (a) 几何覆盖：扫描起点、终点到瞳孔边缘的距离均 >= 3·W_raw（W_raw 为原始
          剖面 ``levels_and_widths`` 的 ``W_25_75``，落在的 25%–75% 边沿宽度）；
      (b) 平台残差：去掉平台增益项 ``A·g_ax(u)·seg`` 与线性背景 ``a1·(xs−mean)``
          后，瞳孔外平台段（``xs <= cx−R`` 与 ``xs >= cx+R``）的拟合残差 rms
          <= 0.05·span，平台分段四次拟合起伏 ptp <= 0.10·span。
    原判据 ``E[0]/span >= 0.9`` 保留为诊断输出，不再单独作门。
    """
    res, best, _ranges = fit_model(segs, "gain2", nstart=True)
    p = best.x
    R, s, cxx, cxy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    gx = np.asarray(p[4:6], dtype=np.float64)
    gy = np.asarray(p[6:8], dtype=np.float64)
    ax_u: dict[str, tuple[float, float]] = {}
    for ax in ("x", "y"):
        xs_all = np.concatenate([x for a, x, _ in segs if a == ax])
        ax_u[ax] = (float(0.5 * (xs_all.min() + xs_all.max())),
                    float(0.5 * (xs_all.max() - xs_all.min())))
    out: dict[str, Any] = {
        "fit": {
            "R": R, "s": s, "cx_x": cxx, "cx_y": cxy,
            "gx": gx.tolist(), "gy": gy.tolist(),
            "corr_Rs": res["corr_Rs"], "se_R": res["se_R"], "se_s": res["se_s"],
            "rms_frac": res["rms_frac"], "G6_pass": g6_pass(res),
        },
        "criteria": MODELIZED_G1,
        "windows": {},
    }
    halves = (32, 64, 96)
    all_geom = True
    all_res = True
    raw_x_pass = True
    raw_y_pass = True
    for i, (ax, xs, E) in enumerate(segs):
        A, a0, a1 = (float(v) for v in p[8 + 3 * i:8 + 3 * i + 3])
        m, hs = ax_u[ax]
        u = (xs - m) / hs
        gv = gx[0] * u + gx[1] * u * u if ax == "x" else gy[0] * u + gy[1] * u * u
        cx = cxx if ax == "x" else cxy
        seg = KV2.blurred_seg(xs, cx, R, s)
        span = float(np.ptp(E))
        Ecorr = E - A * gv * seg - a1 * (xs - xs.mean())
        pred = A * (1.0 + gv) * seg + a0 + a1 * (xs - xs.mean())
        raw_lw = KV2.levels_and_widths(xs, E)
        des_raw = KV3.window_profile_design(xs, E)
        cor_lw = KV2.levels_and_widths(xs, Ecorr)
        Wraw = float(raw_lw["W_25_75"])
        Wcor = float(cor_lw["W_25_75"])
        r = (E - pred) / span

        # 几何覆盖：扫描起/止点距瞳孔边缘的像素距离，以原始 W_25_75 为单位
        lead_px = float((cx - R) - xs.min())
        trail_px = float(xs.max() - (cx + R))
        lead_W = lead_px / Wraw if Wraw > 0 else None
        trail_W = trail_px / Wraw if Wraw > 0 else None
        geom_ok = bool(lead_W is not None and trail_W is not None
                       and lead_W >= MODELIZED_G1["geom_min_W"]
                       and trail_W >= MODELIZED_G1["geom_min_W"])

        # 平台段残差：瞳孔外两侧平台（xs<=cx-R 与 xs>=cx+R）的拟合残差 rms
        rms_sides: list[float] = []
        sides: dict[str, float | None] = {}
        for sname, msk in (("hi", xs <= (cx - R)), ("lo", xs >= (cx + R))):
            n_side = int(msk.sum())
            if n_side < 2:
                sides[sname] = None
                continue
            rms_side = float(np.sqrt(np.mean(r[msk] ** 2)))
            rms_sides.append(rms_side)
            sides[sname] = rms_side
        rms_plateau = max(rms_sides) if rms_sides else float("nan")

        # 平台起伏：扫描前 3·W_raw 覆盖段上原始 / 去增益校正剖面四次拟合的峰峰值
        cov3 = np.where(xs <= xs.min() + 3.0 * Wraw)[0]
        u_fit = np.linspace(-1.0, 1.0, cov3.size)
        elev_raw = float(np.ptp(np.polyval(np.polyfit(u_fit, E[cov3], 4), u_fit)) / span)
        elev_corr = float(np.ptp(np.polyval(np.polyfit(u_fit, Ecorr[cov3], 4), u_fit)) / span)
        res_ok = bool(rms_plateau <= MODELIZED_G1["plateau_res_rms_max"]
                      and elev_corr <= MODELIZED_G1["cov3_elev_ptp_max"])
        all_geom &= geom_ok
        all_res &= res_ok

        raw_plateau = bool(des_raw["start_is_plateau"] and des_raw["end_is_plateau"])
        if ax == "x":
            raw_x_pass &= raw_plateau
        else:
            raw_y_pass &= raw_plateau
        row = {
            "axis": ax,
            "half": halves[i % 3],
            "raw": {
                k: des_raw[k] for k in ("lead_hi", "trail_lo", "samples_per_W",
                                        "start_is_plateau", "end_is_plateau")
            },
            "raw_E0_rel": float((E[0] - raw_lw["lo"]) / (raw_lw["hi"] - raw_lw["lo"])),
            "raw_end_rel": float((E[-1] - raw_lw["lo"]) / (raw_lw["hi"] - raw_lw["lo"])),
            "geometry": {
                "W_raw": Wraw, "W_corr": Wcor,
                "lead_px": lead_px, "trail_px": trail_px,
                "lead_W": lead_W, "trail_W": trail_W,
                "geom_ok": geom_ok,
            },
            "modelized": {
                "span_corr": float(cor_lw["hi"] - cor_lw["lo"]),
                "E0_rel_corr": float((Ecorr[0] - cor_lw["lo"]) / (cor_lw["hi"] - cor_lw["lo"])),
                "med_hi_rel": float((float(np.median(Ecorr[xs <= (cx - R)])) - cor_lw["lo"])
                                    / (cor_lw["hi"] - cor_lw["lo"])),
                "med_lo_rel": float((float(np.median(Ecorr[xs >= (cx + R)])) - cor_lw["lo"])
                                    / (cor_lw["hi"] - cor_lw["lo"])),
                "plateau_res_rms_span": rms_plateau,
                "plateau_res_rms_sides": sides,
                "cov3_elev_ptp_raw_span": elev_raw,
                "cov3_elev_ptp_corr_span": elev_corr,
                "resid_rms_all_span": float(np.sqrt(np.mean(r ** 2))),
                "gain_amp_ptp_span": float(
                    A * (np.max(gv * seg) - np.min(gv * seg)) / span),
                "res_ok": res_ok,
            },
        }
        out["windows"][f"{ax}_h{halves[i % 3]}"] = row

    out["raw_pass"] = {"x": bool(raw_x_pass), "y": bool(raw_y_pass),
                       "all": bool(raw_x_pass and raw_y_pass)}
    out["modelized_pass"] = {"geom": bool(all_geom), "plateau_res": bool(all_res),
                             "all": bool(all_geom and all_res)}
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="光瞳刀口 v4 B2 平台模型离线归因")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR, help="冻结 v3 采集目录")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT, help="输出 JSON 路径")
    parser.add_argument(
        "--sections", type=str, default="attribution,models,synthesis,g1",
        help="逗号分隔：attribution,models,synthesis,g1",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sections = {s.strip() for s in args.sections.split(",") if s.strip()}
    prof, man = load_profiles(args.run_dir)
    wx, wy = get_windows(prof)
    segs = wx + wy
    t0 = time.time()
    out: dict[str, Any] = {
        "meta": {
            "script": Path(__file__).name,
            "run_dir": str(args.run_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sections": sorted(sections),
        }
    }
    if "attribution" in sections:
        logger.info("stage attribution ...")
        out["attribution"] = attribution_stage(args.run_dir, prof, man)
    if "models" in sections:
        logger.info("stage models ...")
        out["models"] = models_stage(segs)
    if "g1" in sections:
        logger.info("stage g1 ...")
        out["g1_modelized"] = g1_modelized_stage(segs)
    if "synthesis" in sections:
        logger.info("stage synthesis ...")
        out["synthesis"] = synthesis_stage(prof)
    out["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote {} ({} bytes) in {:.1f}s", args.out, args.out.stat().st_size, out["elapsed_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
