"""旋转后光瞳中心刀口复测 v4 的设备就绪脚本（2026-12-17）。

默认安全模式 ``--dry-run``：纯离线，读取冻结 v3 采集剖面并按 **v4 判据**
（G1′ 模型化平台门、G2–G5、G6′ 中心可辨识门，随后 V1–V8）重放，绝不导入或
打开 SLM、CCD、激光；输出写 ``data/debug/pupil_knife_v4_20261217/dry_run.json``。

``--design-check``：纯离线合成检查。在 v4 新扫描起点（近侧外留 500 px）下，
以 B2 的位相同步快版前向生成含经验平台起伏与 64 帧平均等效噪声的剖面，
检查 G1′–G6′ 的设计可达性，写 ``design_check.json``。合成通过不构成机上证据。
可达性以名义场景 ``R262_s40_dome`` 全部设计门通过为准；偏设计场景
（如 ``R234_s60_dome``，`W_raw≈192–202 px < 25×8 px`）若失败，仅在采样密度门
G2 上按设计预期检出，记录为诊断，不表示门定义不可达。

``--device``：显式设备采集（须预注册经人工批准并手动放行设备后执行）。纪律：
  * 采前门禁（任一不满足即退出码 2，不导入设备依赖）：预注册标题/状态行须已标
    「已冻结 / 用户批准」；§8 的原始单帧留存行不得仍为「未决定」；须给出
    ``--optical-path-record`` 且其 ``optical_path.probe_status == "ok"``；
  * 一级峰位移须 ``≥ 150 cam px``（两侧），低于冻结下限即中止（§3.1 第 2 条）；
  * 采前写 ``config.json`` 冻结 v4 全部常数、扫描、半宽、每点帧数 K=64、
    继承自 v3 的曝光 ``0.031 ms``、几何、门限与来源 SHA；
  * ``DeviceLock`` + ``wait_until_idle`` + 持锁空等；唯一一次 ``Santec.open``；
  * 曝光冻结为 ``0.031 ms``，不调曝光、不 retake；平场或任一帧饱和即中止；
  * 每点连续 K=64 帧，在进程内累积为均值帧（uint16 标度 16）与方差统计量落盘；
  * 输出目录须为新目录/空目录，位于 ``data/debug/`` 下，不覆盖 v3/r1；
  * 先判 G1′–G6′，任一失败即判 ``DESIGN_GATE_FAILED_V4`` 且不判 V1–V8；
  * ``finally`` 关闭 SLM/CCD、释放锁并写 ``device_release.json``。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

WRAPPER_PATH = Path(__file__).resolve()
PREREG_REL = Path("docs") / "dev" / "plans" / "pupil_centre_knife_recheck_prereg_v4_20261217.md"
PREREG_PATH = REPO_ROOT / PREREG_REL
V3_RUN_DIR = REPO_ROOT / "data" / "capture" / "pupil_knife_v3_20261216_retry"
V4_DEBUG_DIR = REPO_ROOT / "data" / "debug" / "pupil_knife_v4_20261217"
DESIGN_JSON = V4_DEBUG_DIR / "design_check.json"
DRYRUN_JSON = V4_DEBUG_DIR / "dry_run.json"
DEFAULT_DEVICE_OUT = "data/debug/pupil_knife_v4_20261217/device"

V4_HALVES: tuple[int, ...] = (32, 96, 160)
FRAMES_PER_POINT = 64
SWEEP_STEP = 8.0
N_PER_AXIS = 243
NEAR_EDGE_MARGIN = 500.0
FAR_EDGE_MARGIN = 912.0
R_PRIOR = 262.0
S_PRIOR = 40.0
W_DESIGN = 250.0
CENTRE_PRIOR = (1050.0, 712.5)
EXPOSURE_MS = 0.031
FLAT_PEAK_RANGE = (2050.0, 3450.0)
NEAR_COVER_W = 2.0
FAR_COVER_W = 3.0
PLATEAU_RMS_FRAC = 0.05
COVER_PTP_FRAC = 0.10
G6_SE_CX = 5.0
G6_X50 = 5.0
# G6′ 的 |x50−cx_fit|≤5 px 只对 h96/h160 窗判定；h32 受有限窗衍射系统偏移
# （设计检查无噪前向约 −10 px）影响，x50 仍输出作诊断，不改阈值。
G6_X50_HALVES: tuple[int, ...] = (96, 160)
G6_W_REL = 0.05
SAMPLES_PER_W_MIN = 25.0
# §3.1 第 2 条：一级峰位移冻结下限，取 v3 同口径值（显示包装脚本不另行放宽）。
MIN_SHIFT_CAM = 150.0
VERDICT_GATE_FAILED = "DESIGN_GATE_FAILED_V4"
G1_TO_G6 = [
    "G1_modelized_plateau",
    "G2_samples_per_W",
    "G3_multi_half",
    "G4_zero_leak_subtracted",
    "G5_same_window_exposure_frames",
    "G6_centre_identifiable",
]
V1_TO_V8 = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"]


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KV2 = _load_module("ke_v2_v4", REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v2_20261214.py")
KV3 = _load_module("ke_v3_v4", REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v3_20261215.py")
B2 = _load_module(
    "ke_v4_b2",
    REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v4_plateau_b2_20261217.py",
)
V3W = _load_module(
    "ke_v3_device_ready",
    REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v3_device_ready_20261215.py",
)


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


FROZEN_MARKERS: tuple[str, ...] = ("已冻结", "用户批准")
RETENTION_UNDECIDED_MARKER = "原始单帧是否逐帧留存"
DEVICE_RELEASE_MARKER = "设备放行"


def check_prereg_frozen() -> dict[str, Any]:
    """冻结前置检查：预注册标题/状态行必须已标冻结，且留存决策不得处于未决定态。

    任一不满足即返回 ``ok=False``；设备模式据此硬中止，不进入设备依赖导入。
    """
    out: dict[str, Any] = {
        "path": PREREG_REL.as_posix(),
        "exists": PREREG_PATH.is_file(),
        "sha256": None,
        "frozen_annotated": False,
        "retention_undecided": False,
        "device_release_line": None,
        "ok": False,
        "reason": None,
    }
    if not out["exists"]:
        out["reason"] = "预注册文件不存在"
        return out
    text = PREREG_PATH.read_text(encoding="utf-8")
    out["sha256"] = _sha256_file(PREREG_PATH)
    lines = text.splitlines()
    head = "\n".join(lines[:6])
    out["frozen_annotated"] = any(m in head for m in FROZEN_MARKERS)
    for line in lines:
        if line.startswith("|") and RETENTION_UNDECIDED_MARKER in line:
            out["retention_undecided"] = "未决定" in line
        if line.startswith("|") and DEVICE_RELEASE_MARKER in line:
            out["device_release_line"] = line.strip()
    if not out["frozen_annotated"]:
        out["reason"] = "预注册标题/状态行未标注已冻结与用户批准"
        return out
    if out["retention_undecided"]:
        out["reason"] = "原始单帧留存决策仍为「未决定」，不得启动设备模式"
        return out
    out["ok"] = True
    return out


def sweep_coords(axis: str) -> np.ndarray:
    """v4 冻结扫描坐标：起点位于瞳孔近侧边缘外 500 px，保留等步长 8 px。"""
    idx = 0 if axis == "x" else 1
    start = float(CENTRE_PRIOR[idx]) - R_PRIOR - NEAR_EDGE_MARGIN
    return start + SWEEP_STEP * np.arange(N_PER_AXIS, dtype=np.float64)


def design_snapshot() -> dict[str, Any]:
    xs = sweep_coords("x")
    ys = sweep_coords("y")
    return {
        "half_widths": list(V4_HALVES),
        "frames_per_point": FRAMES_PER_POINT,
        "sweep_step_px": SWEEP_STEP,
        "n_per_axis": N_PER_AXIS,
        "sweep_x": [float(xs[0]), float(xs[-1]), SWEEP_STEP],
        "sweep_y": [float(ys[0]), float(ys[-1]), SWEEP_STEP],
        "centre_prior": list(CENTRE_PRIOR),
        "R_prior": R_PRIOR,
        "s_prior": S_PRIOR,
        "W_design": W_DESIGN,
        "exposure_ms": EXPOSURE_MS,
        "exposure_locked": True,
        "retake_policy": "forbidden_single_read_hard_stop_on_saturation",
        "near_edge_margin_px": NEAR_EDGE_MARGIN,
        "far_edge_margin_px": FAR_EDGE_MARGIN,
        "gates": {
            "near_cover_W": NEAR_COVER_W,
            "far_cover_W": FAR_COVER_W,
            "plateau_rms_frac": PLATEAU_RMS_FRAC,
            "cover_ptp_frac": COVER_PTP_FRAC,
            "se_cx_px": G6_SE_CX,
            "x50_px": G6_X50,
            "x50_halves": list(G6_X50_HALVES),
            "g1_cover_segment": "near_plateau",
            "W_rel": G6_W_REL,
            "samples_per_W_min": SAMPLES_PER_W_MIN,
        },
        "verdict_gate_failed": VERDICT_GATE_FAILED,
        "gates_order": list(G1_TO_G6),
        "then": list(V1_TO_V8),
        "files": {
            "prereg": {
                "path": PREREG_REL.as_posix(),
                "sha256": _sha256_file(PREREG_PATH) if PREREG_PATH.is_file() else None,
            },
            "b2_script": {
                "path": "scripts/slm/hwverify_pupil_knife_v4_plateau_b2_20261217.py",
                "sha256": _sha256_file(
                    REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v4_plateau_b2_20261217.py"
                ),
            },
        },
    }


def _model_curve(
    res: dict[str, Any], idx: int, axis: str, xs: np.ndarray, mean: float, halfspan: float
) -> np.ndarray:
    """按 ``B2.fit_model`` 的参数布局重建单个窗口的模型曲线。

    ``mean`` 为轴中点 ``0.5*(min+max)``（平台增益归一用）；线性背景以该窗均值为中心
    （与 ``fit_model`` 的 ``xs−xs.mean()`` 一致）。
    """
    xs = np.asarray(xs, dtype=np.float64)
    R = float(res["R"])
    s = float(res["s"])
    cx = float(res["cx_x"] if axis == "x" else res["cx_y"])
    A, a0, a1 = [float(v) for v in res["wpar"][idx][:3]]
    g = res.get("gx" if axis == "x" else "gy") or []
    u = (xs - mean) / halfspan
    gain = np.ones_like(u)
    for k, gk in enumerate(g, start=1):
        gain = gain + float(gk) * (u ** k)
    seg = B2.KV2.blurred_seg(xs, cx, R, s)
    return A * seg * gain + a0 + a1 * (xs - float(xs.mean()))


def _axis_geometry(segs: list[tuple[str, np.ndarray, np.ndarray]]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for axis in ("x", "y"):
        xs_all = np.concatenate([x for a, x, _ in segs if a == axis])
        out[axis] = (
            float(0.5 * (xs_all.min() + xs_all.max())),
            float(0.5 * (xs_all.max() - xs_all.min())),
        )
    return out


def _g1_and_g6(
    wx: list[tuple[str, np.ndarray, np.ndarray]],
    wy: list[tuple[str, np.ndarray, np.ndarray]],
    halves_x: tuple[int, ...],
    halves_y: tuple[int, ...],
) -> dict[str, Any]:
    """计算 v4 设计门 G1′、G2、G3、G6′（G6′ 使用 base 联合拟合，不用平台模型）。"""
    all_segs = list(wx) + list(wy)
    # G6′：base（无平台增益）三窗联合拟合
    base_res, base_best, _ranges = B2.fit_model(all_segs, kind="base", nstart=True)
    # G1′ 平台残差：规范 gain2 联合拟合
    gain2_res, gain2_best, _gr = B2.fit_model(all_segs, kind="gain2", nstart=True)
    geom = _axis_geometry(all_segs)

    window_rows: list[dict[str, Any]] = []
    g2_ok = True
    g1_geo_ok = True
    g1_res_ok = True
    g6_ok = True
    for idx, (axis, xs, E) in enumerate(all_segs):
        xs = np.asarray(xs, dtype=np.float64)
        E = np.asarray(E, dtype=np.float64)
        half_i = int(halves_x[idx]) if idx < len(wx) else int(halves_y[idx - len(wx)])
        lw = KV2.levels_and_widths(xs, E)
        W_raw = lw.get("W_25_75")
        span = lw.get("span")
        if not lw.get("valid") or W_raw is None or not span or span <= 0:
            row = {"axis": axis, "half": half_i, "ok": False, "reason": "invalid_profile"}
            window_rows.append(row)
            g2_ok = g1_geo_ok = g1_res_ok = g6_ok = False
            continue
        W_raw = float(W_raw)
        step = float(np.median(np.diff(xs)))
        spw = W_raw / step if step > 0 else 0.0
        g2_ok = g2_ok and spw >= SAMPLES_PER_W_MIN

        # --- G1′(a) 几何覆盖：用 gain2 拟合的 R 与中心 ---
        R_g = float(gain2_res["R"])
        cx_g = float(gain2_res["cx_x"] if axis == "x" else gain2_res["cx_y"])
        near = (cx_g - R_g) - float(xs[0])
        far = float(xs[-1]) - (cx_g + R_g)
        geo_near_ok = near >= NEAR_COVER_W * W_raw
        geo_far_ok = far >= FAR_COVER_W * W_raw
        g1_geo_ok = g1_geo_ok and geo_near_ok and geo_far_ok

        # --- G1′(b) 平台残差：gain2 拟合残差 rms 与覆盖段起伏 ptp ---
        mean, hs = geom[axis]
        pred = _model_curve(gain2_res, idx, axis, xs, mean, hs)
        resid = E - pred
        side_lo = xs <= cx_g - R_g
        side_hi = xs >= cx_g + R_g
        side_rms = [
            float(np.sqrt(np.mean(resid[mask] ** 2)) / span)
            for mask in (side_lo, side_hi)
            if int(np.count_nonzero(mask)) >= 1
        ]
        plat_rms = max(side_rms) if side_rms else float("nan")
        # 近侧平台段（v4 冻结定义）：xs ≤ cx_g − R_g，与 G1′(a) 近侧覆盖同一几何边界；
        # 校正剖面（去平台增益与线性背景）四次拟合起伏 ptp。
        u = (xs - mean) / hs
        g = gain2_res.get("gx" if axis == "x" else "gy") or []
        gain = np.ones_like(u)
        for k, gk in enumerate(g, start=1):
            gain = gain + float(gk) * (u ** k)
        Rg2 = float(gain2_res["R"])
        sg2 = float(gain2_res["s"])
        cxg2 = float(gain2_res["cx_x"] if axis == "x" else gain2_res["cx_y"])
        A_i, a0_i, a1_i = [float(v) for v in gain2_res["wpar"][idx][:3]]
        seg_corr = B2.KV2.blurred_seg(xs, cxg2, Rg2, sg2)
        corr = E - A_i * seg_corr * (gain - 1.0) - a1_i * (xs - float(xs.mean())) - a0_i
        cov = xs <= cx_g - R_g
        if int(np.count_nonzero(cov)) >= 5:
            coeff = np.polyfit(xs[cov] - float(xs[cov].mean()), corr[cov], 4)
            fit_cov = np.polyval(coeff, xs[cov] - float(xs[cov].mean()))
            cov_ptp = float(np.ptp(fit_cov) / span)
        else:
            cov_ptp = float("nan")
        res_ok = bool(np.isfinite(plat_rms) and plat_rms <= PLATEAU_RMS_FRAC
                      and np.isfinite(cov_ptp) and cov_ptp <= COVER_PTP_FRAC)
        g1_res_ok = g1_res_ok and res_ok

        # --- G6′：base 拟合中心、se、半降点、模型与实测宽度 ---
        cx_b = float(base_res["cx_x"] if axis == "x" else base_res["cx_y"])
        se_c = float(base_res["se_cx_x"] if axis == "x" else base_res["se_cy"])
        pred_b = _model_curve(base_res, idx, axis, xs, mean, hs)
        lw_m = KV2.levels_and_widths(xs, pred_b)
        W_m = lw_m.get("W_25_75")
        x50 = lw.get("x_50")
        se_ok = bool(np.isfinite(se_c) and se_c <= G6_SE_CX)
        x50_checked = half_i in G6_X50_HALVES
        x50_ok = bool(
            (x50 is not None and np.isfinite(x50) and abs(float(x50) - cx_b) <= G6_X50)
            if x50_checked
            else True
        )
        w_ok = bool(
            W_m is not None and np.isfinite(W_m) and abs(float(W_m) - W_raw) / W_raw <= G6_W_REL
        )
        g6_ok = g6_ok and se_ok and x50_ok and w_ok
        window_rows.append(
            {
                "axis": axis,
                "half": half_i,
                "W_raw": W_raw,
                "span": float(span),
                "samples_per_W": spw,
                "near_edge_px": float(near),
                "far_edge_px": float(far),
                "geo_near_ok": bool(geo_near_ok),
                "geo_far_ok": bool(geo_far_ok),
                "plateau_rms_frac": plat_rms,
                "cover_ptp_frac": cov_ptp,
                "cover_points": int(np.count_nonzero(cov)),
                "platform_res_ok": res_ok,
                "cx_fit": cx_b,
                "se_cx": se_c,
                "x50": None if x50 is None else float(x50),
                "x50_checked": bool(x50_checked),
                "W_model": None if W_m is None else float(W_m),
                "W_rel": None if W_m is None else float((float(W_m) - W_raw) / W_raw),
                "se_ok": se_ok,
                "x50_ok": x50_ok,
                "w_ok": w_ok,
                "g6_ok": bool(se_ok and x50_ok and w_ok),
            }
        )

    g3_ok = bool(set(V4_HALVES).issubset(set(halves_x)) and set(V4_HALVES).issubset(set(halves_y)))
    gates = {
        "G1_modelized_plateau": bool(g1_geo_ok and g1_res_ok),
        "G2_samples_per_W": bool(g2_ok),
        "G3_multi_half": g3_ok,
        "G6_centre_identifiable": bool(g6_ok),
    }
    fit_diag = {
        "base": {
            k: base_res[k]
            for k in (
                "R", "s", "cx_x", "cx_y", "corr_Rs", "se_R", "se_s",
                "se_cx_x", "se_cy", "rms_frac",
            )
        },
        "gain2": {
            k: gain2_res[k]
            for k in (
                "R", "s", "cx_x", "cx_y", "corr_Rs", "se_R", "se_s",
                "se_cx_x", "se_cy", "rms_frac",
            )
        },
        "base_gx": base_res.get("gx"),
        "base_gy": base_res.get("gy"),
        "gain2_gx": gain2_res.get("gx"),
        "gain2_gy": gain2_res.get("gy"),
    }
    return {
        "gates_partial": {
            "G1_geo": bool(g1_geo_ok),
            "G1_res": bool(g1_res_ok),
            **gates,
        },
        "windows": window_rows,
        "fit_diag": fit_diag,
    }


def evaluate_v4(
    wx: list[tuple[str, np.ndarray, np.ndarray]],
    wy: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    stats_x: list[dict[str, Any]],
    stats_y: list[dict[str, Any]],
    fo_x: dict[str, Any],
    fo_y: dict[str, Any],
    ref_x: dict[str, Any],
    ref_y: dict[str, Any],
    exposure_us_x: float,
    exposure_us_y: float,
    frame_count_x: int,
    frame_count_y: int,
    half_widths_x: tuple[int, ...],
    half_widths_y: tuple[int, ...],
    zero_leak_subtracted: bool,
) -> dict[str, Any]:
    """v4 判定：先 G1′–G6′，全过才判 v2 的 V1–V8。"""
    d = _g1_and_g6(wx, wy, tuple(half_widths_x), tuple(half_widths_y))
    gates = {
        "G1_modelized_plateau": d["gates_partial"]["G1_modelized_plateau"],
        "G2_samples_per_W": d["gates_partial"]["G2_samples_per_W"],
        "G3_multi_half": d["gates_partial"]["G3_multi_half"],
        "G4_zero_leak_subtracted": bool(zero_leak_subtracted),
        "G5_same_window_exposure_frames": bool(
            abs(float(exposure_us_x) - float(exposure_us_y)) <= 1e-9
            and int(frame_count_x) == int(frame_count_y)
        ),
        "G6_centre_identifiable": d["gates_partial"]["G6_centre_identifiable"],
    }
    design_pass = all(gates.values())
    out: dict[str, Any] = {
        "criteria_version": "pupil-centre-knife-recheck-v4-prereg-20261217",
        "gate_order": list(gates.keys()),
        "gates": gates,
        "design_pass": bool(design_pass),
        "criteria_judged": False,
        "verdict": VERDICT_GATE_FAILED,
        "passed": False,
        "windows": d["windows"],
        "fit_diag": d["fit_diag"],
    }
    if not design_pass:
        return out

    # 设计门全过：再判 V1–V8（复用 v2 冻结实现）
    fit_v2 = {
        "converged": True,
        "R_shared": float(d["fit_diag"]["base"]["R"]),
        "Ra": float(d["fit_diag"]["base"]["R"]),
        "Rb": float(d["fit_diag"]["base"]["R"]),
        "s": float(d["fit_diag"]["base"]["s"]),
        "cx_x": float(d["fit_diag"]["base"]["cx_x"]),
        "cx_y": float(d["fit_diag"]["base"]["cx_y"]),
        "corr_Rs": float(d["fit_diag"]["base"]["corr_Rs"]),
        "se_R": float(d["fit_diag"]["base"]["se_R"]),
        "se_s": float(d["fit_diag"]["base"]["se_s"]),
        "rms_frac": float(d["fit_diag"]["base"]["rms_frac"]),
    }
    # 主窗取可用最大半宽（v4 为 h160；v3 冻结剖面重放时为 h96）
    ipx = int(np.argmax(np.asarray(half_widths_x, dtype=int)))
    ipy = int(np.argmax(np.asarray(half_widths_y, dtype=int)))
    ipx = min(ipx, len(wx) - 1)
    ipy = min(ipy, len(wy) - 1)
    _, xa, Ea = wx[ipx]
    _, xb, Eb = wy[ipy]
    v2 = KV2.evaluate_v2(
        xa, Ea, stats_x, fo_x, ref_x,
        xb, Eb, stats_y, fo_y, ref_y,
        fit=fit_v2, fit_aniso=dict(fit_v2, aniso=True),
    )
    out["v2"] = v2
    out["criteria_judged"] = True
    out["verdict"] = v2.get("verdict")
    out["passed"] = bool(v2.get("passed", False))
    return out


# --------------------------------------------------------------------------- #
# 离线：--dry-run（冻结 v3 剖面按 v4 判据重放）
# --------------------------------------------------------------------------- #
def run_dry_run(args: argparse.Namespace) -> int:
    run_dir = Path(args.v3_run_dir).resolve()
    prof, man = B2.load_profiles(run_dir)
    wx, wy = B2.get_windows(prof)
    halves = tuple(int(h) for h in man["method"].get("half_widths", []))
    res = evaluate_v4(
        wx,
        wy,
        stats_x=KV3._ok_stats(len(wx[0][1])),
        stats_y=KV3._ok_stats(len(wy[0][1])),
        fo_x=KV3._fo_ok(),
        fo_y=KV3._fo_ok(),
        ref_x=KV3._ref_ok(),
        ref_y=KV3._ref_ok(),
        exposure_us_x=float(man["method"].get("exposure_us", 0.0)),
        exposure_us_y=float(man["method"].get("exposure_us", 0.0)),
        frame_count_x=1,
        frame_count_y=1,
        half_widths_x=halves,
        half_widths_y=halves,
        zero_leak_subtracted=True,
    )
    payload = {
        "schema": "hwverify-pupil-knife-v4/dry-run-1",
        "generated": _iso(),
        "mode": "dry_run_frozen_v3_profiles_under_v4_gates",
        "v3_run_dir": run_dir.as_posix(),
        "v3_halves": list(halves),
        "expected": (
            "G1' fail on y (platform cover ptp 0.13 > 0.10), G3 fail (h160 absent in v3), "
            "G6' fail on y W_rel; x axis G1'/G6' pass"
        ),
        "result": res,
    }
    out_path = Path(args.dry_run_out)
    _write_json(out_path, payload)
    failed = [k for k, v in res["gates"].items() if not v]
    print(f"dry-run: verdict={res['verdict']} criteria_judged={res['criteria_judged']} failed={failed}")
    for row in res["windows"]:
        print(
            f"  {row['axis']} h{row.get('half', '?')} W={row['W_raw']:.1f} near={row.get('near_edge_px', float('nan')):.1f} "
            f"far={row.get('far_edge_px', float('nan')):.1f} "
            f"W_rel={row.get('W_rel', float('nan')):+.4f} "
            f"cx={row.get('cx_fit', float('nan')):.1f} x50={row.get('x50')} "
            f"se={row.get('se_cx', float('nan')):.2f} ok={row.get('g6_ok')}"
        )
    print(f"wrote {out_path}")
    return 0 if res["design_pass"] else 1


# --------------------------------------------------------------------------- #
# 离线：--design-check（合成可达性；非机上证据）
# --------------------------------------------------------------------------- #
def _build_synthetic(
    ff: Any,
    raw_map: dict[tuple[str, int], np.ndarray],
    *,
    s: float,
    dome: bool,
    seed: int,
    centre: tuple[float, float],
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], list[tuple[str, np.ndarray, np.ndarray]]]:
    """按 ``B2.FastForward.build_windows`` 同口径生成 v4 扫描网格的合成剖面。

    含 ``KV3._blur1d``、经验平台 dome、实测噪声按 ``1/sqrt(K)`` 平均衰减、零级泄漏扣减。
    """
    rng = np.random.default_rng(seed)
    coords = {"x": sweep_coords("x"), "y": sweep_coords("y")}
    zero_leak = {"x": B2.ZERO_LEAK_X, "y": B2.ZERO_LEAK_Y}
    wx: list[tuple[str, np.ndarray, np.ndarray]] = []
    wy: list[tuple[str, np.ndarray, np.ndarray]] = []
    for axis in ("x", "y"):
        edges = coords[axis]
        for h in V4_HALVES:
            E = KV3._blur1d(edges, raw_map[(axis, int(h))], s)
            if dome:
                E = E * (1.0 + ff.dome_gain(axis, edges))
            span = float(np.ptp(E))
            noise_sigma = float(ff.noise[axis]) * span / np.sqrt(float(FRAMES_PER_POINT))
            E = E + rng.normal(0.0, noise_sigma, E.size)
            E = E - zero_leak[axis] * float(np.median(E[-max(1, E.size // 8):]))
            dst = wx if axis == "x" else wy
            dst.append((axis, edges.copy(), np.asarray(E, dtype=np.float64).copy()))
    return wx, wy


def run_design_check(args: argparse.Namespace) -> int:
    ff = B2.FastForward(V3_RUN_DIR)
    # 用 v4 半宽与新扫描坐标覆盖 FastForward 的窗口定义（中心真值同 B2 合成）
    h, w = int(KV3.PANEL_H), int(KV3.PANEL_W)
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    recip = KV3.EXPECTED_SHIFT_CAM * KV3.PERIOD
    ff.wins = {hh: (np.abs(fx * recip) <= hh) & (np.abs(fy * recip) <= hh) for hh in V4_HALVES}
    coords = {"x": sweep_coords("x"), "y": sweep_coords("y")}
    centre = (float(CENTRE_PRIOR[0]) + 5.0, float(CENTRE_PRIOR[1]) - 3.0)

    scenarios = [
        {"name": "R262_s40_dome", "R": 262.0, "s": 40.0, "dome": True},
        {"name": "R234_s60_dome", "R": 234.0, "s": 60.0, "dome": True},
        {"name": "R262_s40_nodome", "R": 262.0, "s": 40.0, "dome": False},
    ]
    raw_cache: dict[tuple[float, str], dict[int, np.ndarray]] = {}

    def raw_for(R: float, axis: str) -> dict[int, np.ndarray]:
        key = (float(R), axis)
        if key not in raw_cache:
            raw_cache[key] = ff.diffraction_raw_multi(
                axis, coords[axis], R=float(R), centre=centre, halves=V4_HALVES
            )
        return raw_cache[key]

    results = []
    for i, sc in enumerate(scenarios):
        R = float(sc["R"])
        raw_map = {
            (axis, int(hh)): raw_for(R, axis)[int(hh)]
            for axis in ("x", "y")
            for hh in V4_HALVES
        }
        wx, wy = _build_synthetic(
            ff,
            raw_map,
            s=float(sc["s"]),
            dome=bool(sc["dome"]),
            seed=20261217 + i,
            centre=centre,
        )
        res = evaluate_v4(
            wx,
            wy,
            stats_x=KV3._ok_stats(N_PER_AXIS),
            stats_y=KV3._ok_stats(N_PER_AXIS),
            fo_x=KV3._fo_ok(),
            fo_y=KV3._fo_ok(),
            ref_x=KV3._ref_ok(),
            ref_y=KV3._ref_ok(),
            exposure_us_x=EXPOSURE_MS * 1000.0,
            exposure_us_y=EXPOSURE_MS * 1000.0,
            frame_count_x=FRAMES_PER_POINT,
            frame_count_y=FRAMES_PER_POINT,
            half_widths_x=V4_HALVES,
            half_widths_y=V4_HALVES,
            zero_leak_subtracted=True,
        )
        results.append(
            {
                "scenario": sc,
                "design_gates": res["gates"],
                "pass": bool(all(res["gates"].values())),
                "windows": res["windows"],
                "fit_diag": res["fit_diag"],
            }
        )
    nominal_name = "R262_s40_dome"
    nominal_pass = bool(
        next((r["pass"] for r in results if r["scenario"]["name"] == nominal_name), False)
    )
    payload = {
        "schema": "hwverify-pupil-knife-v4/design-check-1",
        "generated": _iso(),
        "mode": "synthetic_reachability_only_not_bench_evidence",
        "design": design_snapshot(),
        "scenarios": results,
        "nominal_scenario": nominal_name,
        "nominal_pass": bool(nominal_pass),
        "all_pass": bool(all(r["pass"] for r in results)),
    }
    out_path = Path(args.design_check_out)
    _write_json(out_path, payload)
    for r in results:
        print(f"design-check {r['scenario']['name']}: pass={r['pass']} gates={r['design_gates']}")
        for row in r["windows"]:
            print(
                f"  {row['axis']} h{row.get('half', '?')} W={row['W_raw']:.1f} near={row.get('near_edge_px', float('nan')):.1f} "
                f"far={row.get('far_edge_px', float('nan')):.1f} "
                f"rms={row.get('plateau_rms_frac', float('nan')):.4f} "
                f"ptp={row.get('cover_ptp_frac', float('nan')):.4f} "
                f"W_rel={row.get('W_rel', float('nan')):+.4f} "
                f"dx50={abs((row.get('x50') or 0.0) - row.get('cx_fit', 0.0)):.2f} "
                f"se={row.get('se_cx', float('nan')):.2f} ok={row.get('g6_ok')}"
            )
    print(f"wrote {out_path}")
    print(f"nominal={nominal_name}: pass={nominal_pass}; all_scenarios_pass={payload['all_pass']}")
    return 0 if nominal_pass else 1


# --------------------------------------------------------------------------- #
# 设备模式
# --------------------------------------------------------------------------- #
def _capture_axis_sweep_v4(
    *,
    axis: str,
    axis_i: int,
    xs: np.ndarray,
    cam: Any,
    slm: Any,
    exp_ms: float,
    fo_pos: tuple[float, float],
    frames_dir: Path,
) -> dict[str, Any]:
    halves = V4_HALVES
    e_raw_by_h: dict[int, list[float]] = {h: [] for h in halves}
    tot_list: list[float] = []
    stats_list: list[dict[str, Any]] = []
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i, edge in enumerate(xs):
        phase = KV3.KE.build_halfplane_ramp(
            edge=float(edge),
            period=int(KV3.PERIOD),
            axis=int(axis_i),
            panel_shape=(int(KV3.PANEL_H), int(KV3.PANEL_W)),
        )
        sum_frame = None
        sumsq = None
        for _k in range(FRAMES_PER_POINT):
            frame = V3W.grab_locked_exposure_frame(cam, slm, phase, V3W.ENC_SCALE, exp_ms)
            f = np.asarray(frame, dtype=np.float64)
            sum_frame = f.copy() if sum_frame is None else sum_frame + f
            sumsq = f * f if sumsq is None else sumsq + f * f
        assert sum_frame is not None and sumsq is not None
        mean_frame = sum_frame / float(FRAMES_PER_POINT)
        var_frame = np.clip(sumsq / float(FRAMES_PER_POINT) - mean_frame ** 2, 0.0, None)
        st = KV3.S1B._frame_stats(np.rint(mean_frame), KV3.FULL_SCALE)
        # 保存均值帧（uint16 标度 16）与方差和
        mean_u16 = np.rint(mean_frame * 16.0).astype(np.uint16)
        base_path = frames_dir / f"sweep_{axis}_{i:04d}.npy"
        KV3.S1B._save_npy(base_path, mean_u16)
        for h in halves:
            V3W._link_or_copy(base_path, frames_dir / f"sweep_{axis}_h{h}_{i:04d}.npy")
        np.save(frames_dir / f"var_{axis}_{i:04d}.npy", var_frame.astype(np.float32))
        stats_list.append({"index": i, "mean_frame_scale": 16.0, **{k: v for k, v in st.items()}})
        tot_list.append(float(mean_frame.sum()))
        for h in halves:
            w = KV3.S2B1._window_energy(
                mean_frame, float(fo_pos[0]), float(fo_pos[1]), int(h)
            )
            e_raw_by_h[h].append(float(w["E"]))
    profiles: dict[int, np.ndarray] = {}
    for h in halves:
        profiles[h] = V3W._profile_from_window_energies(
            np.asarray(e_raw_by_h[h], dtype=np.float64), np.asarray(tot_list, dtype=np.float64)
        )
    return {
        "xs": [float(v) for v in xs],
        "profiles": {str(h): profiles[h].tolist() for h in halves},
        "stats": stats_list,
        "mean_total": float(np.mean(tot_list)),
    }


def _validate_out_root(out_root: Path) -> None:
    resolved = out_root.resolve()
    debug_root = (REPO_ROOT / "data" / "debug").resolve()
    if debug_root not in resolved.parents and resolved != debug_root:
        raise ValueError(f"v4 输出目录必须位于 data/debug/ 下：{resolved}")
    if resolved.exists() and any(resolved.iterdir()):
        raise ValueError(f"v4 输出目录必须为新目录或空目录：{resolved}")
    for forbidden in (
        REPO_ROOT / "data" / "capture" / "pupil_knife_v3_20261216_retry",
        REPO_ROOT / "data" / "capture" / "pupil_geom_rotation_20261214" / "knife_recheck_r1",
    ):
        if forbidden.resolve() in resolved.parents or resolved == forbidden.resolve():
            raise ValueError(f"v4 输出目录不得位于既有采集目录内：{resolved}")


def check_optical_path_gate(record_paths: list[Path]) -> dict[str, Any]:
    """§3.1 第 2 条：光路六步探测必须在本次会话内重做并通过。

    只接受 ``ao-optical-path-record/v1`` 且 ``optical_path.probe_status == "ok"``
    的记录；文件存在但 status 为空或非 ``ok`` 一律判失败（不拿旧记录顶替）。
    """
    out: dict[str, Any] = {"required": [], "passed": [], "failed": [], "ok": False}
    for path in record_paths:
        p = Path(path)
        item: dict[str, Any] = {"path": str(p), "exists": p.is_file()}
        if item["exists"]:
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                item["status"] = None
                item["error"] = f"{type(exc).__name__}: {exc}"
            else:
                item["schema"] = rec.get("schema")
                item["status"] = (rec.get("optical_path") or {}).get("probe_status")
                item["run_id"] = rec.get("run_id")
        else:
            item["status"] = None
        item["ok"] = bool(item["exists"] and item.get("status") == "ok")
        (out["passed"] if item["ok"] else out["failed"]).append(item)
        out["required"].append(str(p))
    out["ok"] = bool(out["required"]) and not out["failed"]
    return out


PREFLIGHT_CHECKLIST: tuple[tuple[str, str], ...] = (
    ("P1", "预注册已冻结、§8 全行已批准（脚本 check_prereg_frozen 通过）"),
    ("P2", "原始单帧留存决策已由用户给出（P1 行不再是「未决定」）"),
    ("P3", "用户书面放行设备，且本轮以 --device-released 执行"),
    ("P4", "光路六步探测当场重做并通过：optical_path_record.json 的 probe_status=ok"),
    ("P5", "设备锁空闲：--wait-until-idle 通过，无其他进程占用 SLM/CCD"),
    ("P6", "平场与两轴首点参考相位在 0.031 ms 下饱和像素为 0、峰值落在 [2050,3450]"),
    ("P7", "一级峰位移 ≥ 150 cam px（两侧都满足）"),
    ("P8", "输出目录为 data/debug/ 下的新空目录，不覆盖 v3/r1"),
    ("P9", "采集期间光路与光源不被他人改动；结束写 device_release.json"),
)


def print_preflight_checklist(states: dict[str, bool] | None = None) -> None:
    """打印采前检查清单；``states`` 给出已判定项的结果，其余标「待上机时确认」。"""
    states = states or {}
    print("v4 采前检查清单（--device 全部满足才可开始；任一不满足即中止，不补采）")
    for key, text in PREFLIGHT_CHECKLIST:
        mark = states.get(key)
        tag = "OK" if mark is True else ("FAIL" if mark is False else "待确认")
        print(f"  [{tag:^4}] {key} {text}")


def device_commands(cam_type: str, cam_id: int, slm_number: int) -> list[str]:
    """给出本轮设备命令序列（只打印，不执行）。"""
    common = (
        f"--cam-type {cam_type} --cam-id {cam_id} --slm-number {slm_number} "
        f"--wait-until-idle 60 --optical-path-record <本次 optical_path_record.json>"
    )
    return [
        f"python scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py --dry-run {common}",
        f"python scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py --design-check {common}",
        f"python scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py --device "
        f"--device-released --out data/debug/pupil_knife_v4_20261217/device_<UTC时间戳> {common}",
    ]


def run_device(args: argparse.Namespace) -> int:
    """--device：须预注册人工批准与用户手动释放设备后执行。"""
    if not getattr(args, "device_released", False):
        print(
            "拒绝采集：v4 尚未获人工放行；须先批准预注册并以 --device-released 明确确认设备已放行。",
            file=sys.stderr,
        )
        return 2
    out_root = Path(args.out)
    try:
        _validate_out_root(out_root)
    except ValueError as exc:
        print(f"拒绝采集：{exc}", file=sys.stderr)
        return 2
    if not PREREG_PATH.is_file():
        print(f"拒绝采集：预注册不存在：{PREREG_REL.as_posix()}", file=sys.stderr)
        return 2
    frozen = check_prereg_frozen()
    if not frozen["ok"]:
        print(f"拒绝采集：{frozen['reason']}", file=sys.stderr)
        return 2
    if abs(float(args.exposure_ms) - EXPOSURE_MS) > 1e-9:
        print(
            f"拒绝采集：v4 冻结曝光为 {EXPOSURE_MS} ms，不得改为 {args.exposure_ms} ms",
            file=sys.stderr,
        )
        return 2
    record_paths = [Path(p) for p in getattr(args, "optical_path_record", []) or []]
    if not record_paths:
        print(
            "拒绝采集：缺少 --optical-path-record（§3.1 第 2 条要求本次会话重做光路六步探测）",
            file=sys.stderr,
        )
        return 2
    optical_gate = check_optical_path_gate(record_paths)
    if not optical_gate["ok"]:
        print(f"拒绝采集：光路六步探测未通过：{optical_gate['failed']}", file=sys.stderr)
        return 2
    print_preflight_checklist({"P1": True, "P2": True, "P3": True, "P4": True})

    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "pupil_knife_v4_device_ready_run.log", level="INFO", enqueue=False)
    config = design_snapshot()
    config["schema"] = "hwverify-pupil-knife-v4/config-1"
    config["argv"] = sys.argv[1:]
    config["script_sha256"] = _sha256_file(WRAPPER_PATH)
    config["created"] = _iso()
    config_path = out_root / "config.json"
    _write_json(config_path, config)
    config_sha = _sha256_file(config_path)
    payload: dict[str, Any] = {
        "schema": "hwverify-pupil-knife-v4/device-ready-1",
        "started": _iso(),
        "argv": sys.argv[1:],
        "config": {"file": "config.json", "sha256": config_sha},
        "prereg": frozen,
        "optical_path_gate": optical_gate,
        "devices": {"single_santec_open": False},
        "method": {
            "pattern": "half_plane_tilt_kink_v4",
            "half_widths": list(V4_HALVES),
            "frames_per_point": FRAMES_PER_POINT,
            "sweep_x": None,
            "sweep_y": None,
            "exposure_us": None,
            "zero_leak_subtracted": False,
        },
        "bench_lock": {},
        "finished": None,
    }
    manifest_path = out_root / "manifest.json"

    def write_manifest() -> None:
        _write_json(manifest_path, payload)

    deps = V3W._device_deps()
    DeviceLock = deps["DeviceLock"]
    wait_until_idle = deps["wait_until_idle"]
    create_camera = deps["create_camera"]
    Santec = deps["Santec"]
    require_drive_board_entry = deps["require_drive_board_entry"]
    slm = None
    cam = None
    lock = None
    slm_opened = False
    camera_opened = False
    lock_acquired = False
    try:
        lock_obj = DeviceLock.default()
        verdict = wait_until_idle(
            float(args.wait_until_idle),
            lock=lock_obj,
            own_paths=[WRAPPER_PATH],
            slm_number=int(args.slm_number),
            cam_id=int(args.cam_id),
            cam_type=str(args.cam_type),
            exposure_ms=float(args.exposure_ms),
        )
        if not verdict.ok or verdict.lock is None:
            raise RuntimeError(f"设备未空闲/获取锁失败：{verdict}")
        lock = verdict.lock
        lock_acquired = True
        payload["bench_lock"] = {"acquired_utc": _iso(), "path": str(getattr(lock, "path", ""))}
        write_manifest()
        if float(args.post_acquire_delay_s) > 0:
            time.sleep(float(args.post_acquire_delay_s))
        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=float(EXPOSURE_MS),
            bit_depth=12,
            skip_sampling=False,
        )
        cam.open()
        camera_opened = True
        slm = Santec(
            slm_number=int(args.slm_number),
            wavelength=int(V3W.SLM_WAVELENGTH_NM),
            video_mode=0,
        )
        slm.open()
        slm_opened = True
        drive_board = require_drive_board_entry(slm)
        payload["devices"] = {
            "camera": {
                "type": str(args.cam_type),
                "cam_id": int(args.cam_id),
                "serial_number": str(getattr(cam, "serial_number", "")),
            },
            "slm": {
                "slm_number": int(args.slm_number),
                "wavelength_nm": int(V3W.SLM_WAVELENGTH_NM),
                "drive_board_serial": None if drive_board is None else str(drive_board),
                "serial_number": str(getattr(slm, "serial_number", "")),
            },
            "single_santec_open": True,
        }
        flat_phase = np.zeros((int(KV3.PANEL_H), int(KV3.PANEL_W)), dtype=np.float64)
        flat_frame = V3W.grab_locked_exposure_frame(
            cam, slm, flat_phase, V3W.ENC_SCALE, EXPOSURE_MS
        )
        flat_stats = KV3.S1B._frame_stats(flat_frame, KV3.FULL_SCALE)
        peak = float(flat_stats["peak"])
        sat = int(flat_stats["saturated_px"])
        if sat != 0 or not (FLAT_PEAK_RANGE[0] <= peak <= FLAT_PEAK_RANGE[1]):
            raise RuntimeError(
                f"平场曝光冻结检查失败：peak={peak} sat={sat} "
                f"required_peak={FLAT_PEAK_RANGE} sat=0"
            )
        KV3.S1B._save_npy(out_root / "references" / "flat_start.npy", flat_frame.astype(np.uint16))
        payload["references"] = {"flat_start": {"frame": "references/flat_start.npy", **flat_stats}}
        payload["exposure"] = {
            "requested_ms": EXPOSURE_MS,
            "final_ms": EXPOSURE_MS,
            "final_us": EXPOSURE_MS * 1000.0,
            "scan_exposure_locked": True,
            "retake_policy": "forbidden_single_read_hard_stop_on_saturation",
            "target_peak": float(KV3.S2B1.FLAT_TARGET_PEAK),
            "ok_range": [float(KV3.S2B1.FLAT_OK_LO), float(KV3.S2B1.FLAT_OK_HI)],
            "saturated_px_final": sat,
        }
        write_manifest()
        logger.info("平场检查通过：exposure={}ms peak={:.0f} sat=0", EXPOSURE_MS, peak)

        # v3 的 s2b1 模块未提供 _center_peak；零级核心位置用其 _peak_xy（全局最大像素）。
        zero_peak = KV3.S2B1._peak_xy(flat_frame)[:2]
        fo_positions: dict[str, tuple[float, float]] = {}
        fo_shifts: dict[str, float] = {}
        for axis_i, ax, refkey in ((1, "x", "tilt_reference_x"), (0, "y", "tilt_reference_y")):
            ref_frame = V3W.grab_locked_exposure_frame(
                cam, slm, V3W._tilt_reference_phase(axis_i), V3W.ENC_SCALE, EXPOSURE_MS
            )
            KV3.S1B._save_npy(
                out_root / "references" / f"{refkey}.npy", ref_frame.astype(np.uint16)
            )
            fo = KV3.S2B1._first_order_peak(
                ref_frame, (float(zero_peak[0]), float(zero_peak[1]))
            )
            fo_positions[ax] = (float(fo["peak_cam"][0]), float(fo["peak_cam"][1]))
            # 一级峰位移：只在半个周期内搜索，故取最短环绕距离；冻结下限取 v3 同口径 150 px。
            wrap = 0.5 * float(KV3.EXPECTED_SHIFT_CAM * KV3.PERIOD)
            raw_shift = float(
                np.hypot(
                    fo_positions[ax][0] - float(zero_peak[0]),
                    fo_positions[ax][1] - float(zero_peak[1]),
                )
            )
            shift = abs(((raw_shift + wrap * 0.5) % wrap) - wrap * 0.5)
            fo_shifts[ax] = shift
            payload["references"][refkey] = {
                "frame": f"references/{refkey}.npy",
                "first_order_peak_cam": [float(fo["peak_cam"][0]), float(fo["peak_cam"][1])],
                "shift_from_zero_cam_raw": raw_shift,
                "shift_from_zero_cam_wrapped": shift,
                "min_shift_cam": MIN_SHIFT_CAM,
                "shift_ok": bool(shift >= MIN_SHIFT_CAM),
            }
            write_manifest()
        if not all(v >= MIN_SHIFT_CAM for v in fo_shifts.values()):
            raise RuntimeError(
                "一级峰位移不足冻结下限（§3.1 第 2 条）："
                f"{dict(fo_shifts)} min_shift_cam={MIN_SHIFT_CAM}；SLM 可能未在调制或光路改变"
            )
        raw_leak = V3W.raw_zero_leak(flat_frame, fo_positions, V4_HALVES)

        xs_x = sweep_coords("x")
        xs_y = sweep_coords("y")
        payload["method"]["sweep_x"] = [float(xs_x[0]), float(xs_x[-1]), SWEEP_STEP]
        payload["method"]["sweep_y"] = [float(xs_y[0]), float(xs_y[-1]), SWEEP_STEP]
        payload["method"]["exposure_us"] = EXPOSURE_MS * 1000.0
        frames_dir = out_root / "frames"
        cap_x = _capture_axis_sweep_v4(
            axis="x", axis_i=1, xs=xs_x, cam=cam, slm=slm, exp_ms=EXPOSURE_MS,
            fo_pos=fo_positions["x"], frames_dir=frames_dir,
        )
        cap_y = _capture_axis_sweep_v4(
            axis="y", axis_i=0, xs=xs_y, cam=cam, slm=slm, exp_ms=EXPOSURE_MS,
            fo_pos=fo_positions["y"], frames_dir=frames_dir,
        )
        leak_norm = V3W.normalize_zero_leak(
            raw_leak, {"x": cap_x["mean_total"], "y": cap_y["mean_total"]}, V4_HALVES
        )
        prof_x = {}
        prof_y = {}
        for h in V4_HALVES:
            E_x = V3W.subtract_zero_leak(
                np.asarray(cap_x["profiles"][str(h)]), float(leak_norm["axes"]["x"][str(h)])
            )
            E_y = V3W.subtract_zero_leak(
                np.asarray(cap_y["profiles"][str(h)]), float(leak_norm["axes"]["y"][str(h)])
            )
            prof_x[str(h)] = E_x.tolist()
            prof_y[str(h)] = E_y.tolist()
        payload["zero_leak_subtracted"] = True
        payload["zero_leak"] = leak_norm
        payload["profiles_file"] = "pupil_knife_v4_profiles.json"
        _write_json(
            out_root / "pupil_knife_v4_profiles.json",
            {"halves": list(V4_HALVES), "x_xs": cap_x["xs"], "y_xs": cap_y["xs"],
             "x_profiles": prof_x, "y_profiles": prof_y, "zero_leak": leak_norm},
        )
        wx = [("x", np.asarray(cap_x["xs"]), np.asarray(prof_x[str(h)])) for h in V4_HALVES]
        wy = [("y", np.asarray(cap_y["xs"]), np.asarray(prof_y[str(h)])) for h in V4_HALVES]
        res = evaluate_v4(
            wx, wy,
            stats_x=cap_x["stats"], stats_y=cap_y["stats"],
            fo_x=payload["references"]["tilt_reference_x"],
            fo_y=payload["references"]["tilt_reference_y"],
            ref_x=payload["references"]["tilt_reference_x"],
            ref_y=payload["references"]["tilt_reference_y"],
            exposure_us_x=EXPOSURE_MS * 1000.0,
            exposure_us_y=EXPOSURE_MS * 1000.0,
            frame_count_x=FRAMES_PER_POINT,
            frame_count_y=FRAMES_PER_POINT,
            half_widths_x=V4_HALVES,
            half_widths_y=V4_HALVES,
            zero_leak_subtracted=True,
        )
        _write_json(out_root / "pupil_knife_v4_result.json", res)
        payload.update(
            {
                "finished": _iso(),
                "result_file": "pupil_knife_v4_result.json",
                "gates": res.get("gates"),
                "criteria_judged": bool(res.get("criteria_judged", False)),
                "verdict": res.get("verdict"),
                "passed": bool(res.get("passed", False)),
            }
        )
        write_manifest()
        return 0 if bool(res.get("passed", False)) else 1
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        try:
            write_manifest()
        except Exception:
            pass
        logger.error("v4 设备采集失败：{}", exc)
        return 2
    finally:
        slm_closed = True
        if slm is not None:
            try:
                slm.close()
                slm_closed = True
            except Exception as exc:
                slm_closed = False
                logger.error("SLM 关闭失败: {}", exc)
        cam_closed = True
        if cam is not None:
            try:
                cam.close()
                cam_closed = True
            except Exception as exc:
                cam_closed = False
                logger.error("CCD 关闭失败: {}", exc)
        lock_released = True
        if lock is not None:
            try:
                lock.release()
            except Exception as exc:
                lock_released = False
                logger.error("设备锁释放失败: {}", exc)
        _write_json(
            out_root / "device_release.json",
            {
                "finished": _iso(),
                "slm_opened": bool(slm_opened),
                "slm_closed": bool(slm_closed),
                "camera_opened": bool(camera_opened),
                "camera_closed": bool(cam_closed),
                "lock_acquired": bool(lock_acquired),
                "lock_released": bool(lock_released),
            },
        )

# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="默认安全模式：v3 冻结剖面按 v4 判据离线重放")
    mode.add_argument("--design-check", action="store_true", help="离线合成可达性检查（非机上证据）")
    mode.add_argument("--device", action="store_true", help="设备采集（须预注册批准并手动放行）")
    p.add_argument("--device-released", action="store_true", help="确认用户已手动放行设备")
    p.add_argument("--out", default=DEFAULT_DEVICE_OUT)
    p.add_argument("--dry-run-out", default=str(DRYRUN_JSON))
    p.add_argument("--design-check-out", default=str(DESIGN_JSON))
    p.add_argument("--v3-run-dir", default=str(V3_RUN_DIR))
    p.add_argument("--exposure-ms", type=float, default=EXPOSURE_MS)
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    p.add_argument(
        "--optical-path-record",
        action="append",
        default=[],
        help="本次会话的 optical_path_record.json 路径（--device 必需，须 probe_status=ok）",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device:
        return run_device(args)
    print_preflight_checklist()
    for cmd in device_commands(str(args.cam_type), int(args.cam_id), int(args.slm_number)):
        print(f"  $ {cmd}")
    frozen = check_prereg_frozen()
    print(
        f"冻结前置检查：ok={frozen['ok']} retention_undecided={frozen['retention_undecided']} "
        f"reason={frozen['reason']}"
    )
    if args.design_check:
        return run_design_check(args)
    return run_dry_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
