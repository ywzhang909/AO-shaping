"""v5 草案的纯离线校验：用 2026-12-19 新采数据重算剖面、合并判定与 v5 判定封装。

目的
----
在 v5 预注册草案冻结前，用已经落盘的新会话 294 点（X 192–242、Y 0–242）
与旧段 X 0–191 合并后的 486 点完整序列，离线检查：

1. 新会话剖面/统计/mean_total 能否由原始均值帧独立重建，并与已保存的
   ``pupil_knife_v4_profiles.json`` 完全一致；
2. 合并完整序列的 G1′–G6′、V1–V8、联合拟合与 X 191→192 台阶能否由原始帧独立复算，
   并与冻结报告 ``merged_full_sequence_analysis.json`` 一致；
3. 仅新会话干净 Y 轴 243 点的诊断拟合（复制成双轴占位以满足冻结拟合接口），
   验证「单会话去掉旧 X 异常与跨会话台阶，但 R–s 简并仍限制 V5」的归因；
4. v5 草案 §10.1 要求的判定封装：避开 ``evaluate_v4`` 的 ``passed`` 字段缺陷，
   用 ``design_pass and criteria_judged and v2['fails']==[]`` 作为成功判定；
   同时复算 X 前 40 点稳定性比与 S0 名义合成重放。

本脚本**不占设备、不重采、不改冻结文件/门限/判定、不删数据**；所有结果仅为诊断，
不构成机上证据，也不推翻 ``DESIGN_GATE_FAILED_V4``。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

V4_REL = Path("scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py")
GAP_DIR = Path("data/debug/pupil_knife_v4_resume_gap_20261219")
NEW_RUN = GAP_DIR / "device_20261219T074425Z"
OLD_RUN = Path("data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z")
OUT_DEFAULT = Path("data/debug/pupil_knife_v5_offline_test_20261220/offline_test_result.json")
SCALE = 16.0
GAP_X_START = 192
GAP_X_END = 243
HALVES = (32, 96, 160)
STABILITY_H = 96
STABILITY_A = (0, 39)
STABILITY_B = (40, 87)
STABILITY_THRESHOLD = 1.20


def _load(name: str, rel: Path) -> Any:
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


KV4 = _load("knife_v4_v5test", V4_REL)
KV3 = KV4.KV3
KV2 = KV4.KV2
V3W = KV4.V3W
B2 = KV4.B2


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _diff(actual: Any, expected: Any, *, atol: float = 1e-6, rtol: float = 1e-9) -> dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape:
        return {"max_abs": None, "max_rel": None, "all_close": False, "shape": [a.shape, e.shape]}
    both_zero = bool((a == 0).all() and (e == 0).all())
    abs_err = float(np.max(np.abs(a - e))) if a.size else 0.0
    den = np.maximum(np.abs(e), 1e-30)
    rel_err = float(np.max(np.abs(a - e) / den)) if a.size else 0.0
    return {
        "max_abs": abs_err,
        "max_rel": 0.0 if both_zero else rel_err,
        "all_close": bool(np.allclose(a, e, rtol=rtol, atol=atol)),
    }


def _fo_positions(man: dict[str, Any]) -> dict[str, tuple[float, float]]:
    refs = man.get("references", {})
    out: dict[str, tuple[float, float]] = {}
    for ax in ("x", "y"):
        p = refs[f"tilt_reference_{ax}"]["first_order_peak_cam"]
        out[ax] = (float(p[0]), float(p[1]))
    return out


def _reconstruct_axis(
    run_dir: Path,
    *,
    axis: str,
    start: int,
    end: int,
    fo_pos: tuple[float, float],
) -> dict[str, Any]:
    """从已保存的 uint16 均值帧（×16）重建单轴原始窗能量、统计和总能量。"""
    raw_e: dict[int, list[float]] = {h: [] for h in HALVES}
    tot_list: list[float] = []
    stats: list[dict[str, Any]] = []
    max_stored = 0
    for gi in range(start, end):
        path = run_dir / "frames" / f"sweep_{axis}_{gi:04d}.npy"
        stored = np.load(path)
        if stored.dtype != np.uint16 or stored.shape != (1944, 2592):
            raise RuntimeError(f"帧格式异常 {path}: dtype={stored.dtype} shape={stored.shape}")
        max_stored = max(max_stored, int(stored.max()))
        mean_frame = stored.astype(np.float64) / SCALE
        tot_list.append(float(mean_frame.sum()))
        st = KV3.S1B._frame_stats(np.rint(mean_frame), KV3.FULL_SCALE)
        stats.append({"index": int(gi), "mean_frame_scale": SCALE, **dict(st)})
        for h in HALVES:
            w = KV3.S2B1._window_energy(mean_frame, float(fo_pos[0]), float(fo_pos[1]), h)
            raw_e[h].append(float(w["E"]))
    return {
        "raw_e": raw_e,
        "tot_arr": np.asarray(tot_list, dtype=np.float64),
        "stats": stats,
        "mean_total": float(np.mean(tot_list)),
        "max_stored": int(max_stored),
        "saturated_px_total": int(sum(int(s["saturated_px"]) for s in stats)),
    }


def _session_profiles(
    caps: dict[str, dict[str, Any]],
    flat: np.ndarray,
    fo_positions: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """按会话自身平场/峰位/总光计算零级泄漏并给出归一、扣泄漏剖面。"""
    mean_total = {ax: caps[ax]["mean_total"] for ax in caps}
    raw_leak = V3W.raw_zero_leak(flat, fo_positions, HALVES)
    leak_norm = V3W.normalize_zero_leak(raw_leak, mean_total, HALVES)
    profiles: dict[str, Any] = {"sub": {}, "raw": {}}
    for ax, cap in caps.items():
        profiles["sub"][ax] = {}
        profiles["raw"][ax] = {}
        for h in HALVES:
            e_norm = V3W._profile_from_window_energies(
                np.asarray(cap["raw_e"][h], dtype=np.float64), cap["tot_arr"]
            )
            leak = float(leak_norm["axes"][ax][str(h)]["leak_norm"])
            profiles["raw"][ax][h] = e_norm
            profiles["sub"][ax][h] = V3W.subtract_zero_leak(e_norm, leak)
    return {
        "profiles": profiles,
        "raw_leak": raw_leak,
        "leak_norm": leak_norm,
        "mean_total": mean_total,
    }


def stability_ratio(profile: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> float:
    """v5 §3 第 3 项：h96 扣泄漏后能量中位数比（只比较完整可判区间）。"""
    pa = np.asarray(profile, dtype=np.float64)[a[0] : a[1] + 1]
    pb = np.asarray(profile, dtype=np.float64)[b[0] : b[1] + 1]
    return float(np.median(pa) / np.median(pb))


def evaluate_v5(
    wx: list[tuple[str, np.ndarray, np.ndarray]],
    wy: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    evaluator: Any = KV4.evaluate_v4,
    **kwargs: Any,
) -> dict[str, Any]:
    """v5 判定封装：不改 v4 文件，避开 ``evaluate_v4['passed']`` 缺陷。

    冻结实现中 ``evaluate_v2`` 不返回 ``passed`` 键，直接用 ``evaluate_v4['passed']``
    会把全过场景误报为失败。这里显式从 ``v2['fails']`` 取验证门结论。
    """
    res = dict(evaluator(wx, wy, **kwargs))
    v2 = res.get("v2")
    fails = list(v2.get("fails", [])) if isinstance(v2, dict) else None
    criteria_pass = bool(
        res.get("design_pass")
        and res.get("criteria_judged")
        and fails == []
    )
    res["v4_passed_raw"] = res.get("passed")
    res["v5_criteria_pass"] = criteria_pass
    res["v5_v2_fails"] = fails
    return res


def _fit_summary(fit: dict[str, Any]) -> dict[str, float | None]:
    keys = ("R", "s", "cx_x", "cx_y", "corr_Rs", "se_R", "se_s", "se_cx_x", "se_cy", "rms_frac")
    return {k: (float(fit[k]) if k in fit else None) for k in keys}


def _s0_nominal() -> dict[str, Any]:
    """S0 名义场景重放 R=262,s=40,dome（与 v4 design_check.json 同源）。"""
    ff = B2.FastForward(KV4.V3_RUN_DIR)
    h, w = int(KV3.PANEL_H), int(KV3.PANEL_W)
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    recip = KV3.EXPECTED_SHIFT_CAM * KV3.PERIOD
    ff.wins = {hh: (np.abs(fx * recip) <= hh) & (np.abs(fy * recip) <= hh) for hh in HALVES}
    coords = {"x": KV4.sweep_coords("x"), "y": KV4.sweep_coords("y")}
    centre = (float(KV4.CENTRE_PRIOR[0]) + 5.0, float(KV4.CENTRE_PRIOR[1]) - 3.0)
    raw = {
        (axis, int(hh)): np.asarray(
            ff.diffraction_raw_multi(axis, coords[axis], R=262.0, centre=centre, halves=HALVES)[int(hh)]
        )
        for axis in ("x", "y")
        for hh in HALVES
    }
    wx, wy = KV4._build_synthetic(ff, raw, s=40.0, dome=True, seed=20261217, centre=centre)
    kwargs = {
        "stats_x": KV3._ok_stats(KV4.N_PER_AXIS),
        "stats_y": KV3._ok_stats(KV4.N_PER_AXIS),
        "fo_x": KV3._fo_ok(),
        "fo_y": KV3._fo_ok(),
        "ref_x": KV3._ref_ok(),
        "ref_y": KV3._ref_ok(),
        "exposure_us_x": KV4.EXPOSURE_MS * 1000.0,
        "exposure_us_y": KV4.EXPOSURE_MS * 1000.0,
        "frame_count_x": KV4.FRAMES_PER_POINT,
        "frame_count_y": KV4.FRAMES_PER_POINT,
        "half_widths_x": HALVES,
        "half_widths_y": HALVES,
        "zero_leak_subtracted": True,
    }
    res = evaluate_v5(wx, wy, **kwargs)
    return {
        "scenario": "R=262,s=40,dome,seed=20261217",
        "gates": res["gates"],
        "design_pass": res["design_pass"],
        "criteria_judged": res["criteria_judged"],
        "v4_passed_raw": res["v4_passed_raw"],
        "v4_verdict": res.get("verdict"),
        "v2_fails": res.get("v2", {}).get("fails"),
        "v2_passes": res.get("v2", {}).get("passes"),
        "v2_verdict": res.get("v2", {}).get("verdict"),
        "v5_criteria_pass": res["v5_criteria_pass"],
        "fit_base": _fit_summary(res["fit_diag"]["base"]),
        "fit_gain2": _fit_summary(res["fit_diag"]["gain2"]),
    }


def _y_only_diagnostic(
    new: dict[str, Any], man: dict[str, Any], stats: list[dict[str, Any]]
) -> dict[str, Any]:
    """只有新会话干净 Y 的诊断拟合（复制成双轴占位，非真实 X 数据）。"""
    xs = np.asarray(KV4.sweep_coords("y"), dtype=np.float64)
    ys = [np.asarray(new["profiles"]["sub"]["y"][h], dtype=np.float64) for h in HALVES]
    wx = [("x", xs.copy(), y.copy()) for y in ys]
    wy = [("y", xs.copy(), y.copy()) for y in ys]
    g = KV4._g1_and_g6(wx, wy, HALVES, HALVES)
    fit = g["fit_diag"]["base"]
    fit_v2 = {
        "converged": True,
        "R_shared": float(fit["R"]),
        "Ra": float(fit["R"]),
        "Rb": float(fit["R"]),
        "s": float(fit["s"]),
        "cx_x": float(fit["cx_x"]),
        "cx_y": float(fit["cx_y"]),
        "corr_Rs": float(fit["corr_Rs"]),
        "se_R": float(fit["se_R"]),
        "se_s": float(fit["se_s"]),
        "rms_frac": float(fit["rms_frac"]),
    }
    fo = {"shift_from_zero_cam": float(man["references"]["tilt_reference_y"]["shift_from_zero_cam_wrapped"])}
    ref = {"zero_peak_counts": float(man["references"]["flat_start"]["peak"])}
    v2 = KV2.evaluate_v2(
        xs, ys[2], stats, fo, ref,
        xs, ys[2], stats, fo, ref,
        fit=fit_v2, fit_aniso=dict(fit_v2, aniso=True),
    )
    return {
        "scope": "new_session_Y_243_only; axes duplicated as placeholder, not real X data",
        "gates_partial": g["gates_partial"],
        "fit_base": _fit_summary(fit),
        "fit_gain2": _fit_summary(g["fit_diag"]["gain2"]),
        "window_rows": [
            {"axis": row["axis"], "half": row.get("half"), "W_raw": row.get("W_raw"),
             "platform_res_ok": row.get("platform_res_ok"),
             "cover_ptp_frac": row.get("cover_ptp_frac"), "x50_ok": row.get("x50_ok"),
             "g6_ok": row.get("g6_ok")}
            for row in g["windows"]
        ],
        "v2_passes": v2["passes"],
        "v2_fails": v2["fails"],
        "v2_verdict": v2["verdict"],
        "v6_cx_dx": v2.get("V6_cx_dx"),
        "v7_note": "V7 在复制轴占位下必然失败（cx_x 为 Y 坐标），不能作为真实双轴几何证据",
    }


def run(*, skip_synthetic: bool = False, out_json: Path = OUT_DEFAULT) -> dict[str, Any]:
    t0 = time.time()
    gap_dir = REPO_ROOT / GAP_DIR
    old_dir = REPO_ROOT / OLD_RUN
    new_dir = REPO_ROOT / NEW_RUN
    saved_new = _read_json(new_dir / "pupil_knife_v4_profiles.json")
    saved_merged = _read_json(gap_dir / "merged_full_sequence_profiles.json")
    saved_result = _read_json(gap_dir / "merged_full_sequence_analysis.json")

    new_man = _read_json(new_dir / "manifest.json")
    old_man = _read_json(old_dir / "manifest.json")
    new_fo = _fo_positions(new_man)
    old_fo = _fo_positions(old_man)

    print("[1/6] 重建新会话 X 51 + Y 243 点 ...", flush=True)
    new_caps = {
        "x": _reconstruct_axis(new_dir, axis="x", start=GAP_X_START, end=GAP_X_END, fo_pos=new_fo["x"]),
        "y": _reconstruct_axis(new_dir, axis="y", start=0, end=243, fo_pos=new_fo["y"]),
    }
    new = _session_profiles(new_caps, np.load(new_dir / "references/flat_start.npy"), new_fo)

    print("[2/6] 重建旧会话 X 0..191 点 ...", flush=True)
    old_caps = {"x": _reconstruct_axis(old_dir, axis="x", start=0, end=GAP_X_START, fo_pos=old_fo["x"])}
    old = _session_profiles(old_caps, np.load(old_dir / "references/flat_start.npy"), old_fo)

    new_recompute: dict[str, Any] = {}
    for h in HALVES:
        key = str(h)
        new_recompute[f"h{h}_x_sub_vs_saved"] = _diff(
            new["profiles"]["sub"]["x"][h], saved_new["x_profiles"][key]
        )
        new_recompute[f"h{h}_y_sub_vs_saved"] = _diff(
            new["profiles"]["sub"]["y"][h], saved_new["y_profiles"][key]
        )
        new_recompute[f"h{h}_y_raw_vs_saved"] = _diff(
            new["profiles"]["raw"]["y"][h], saved_new["y_profiles_raw"][key]
        )
        new_recompute[f"h{h}_x_sub_vs_merged_tail"] = _diff(
            new["profiles"]["sub"]["x"][h], saved_merged["x_profiles"][key][GAP_X_START:]
        )
        new_recompute[f"h{h}_y_sub_vs_merged"] = _diff(
            new["profiles"]["sub"]["y"][h], saved_merged["y_profiles"][key]
        )
    new_recompute["stats_x_vs_saved"] = _diff(
        [s["peak"] for s in new_caps["x"]["stats"]], [s["peak"] for s in saved_new["stats_x"]]
    )
    new_recompute["stats_y_vs_saved"] = _diff(
        [s["peak"] for s in new_caps["y"]["stats"]], [s["peak"] for s in saved_new["stats_y"]]
    )
    new_recompute["mean_total"] = new["mean_total"]
    new_recompute["mean_total_vs_saved"] = _diff(
        [new["mean_total"]["x"]], [saved_new["mean_total"]["x"]]
    )
    new_recompute["max_stored"] = {ax: new_caps[ax]["max_stored"] for ax in ("x", "y")}
    new_recompute["saturated_px_total"] = {
        ax: new_caps[ax]["saturated_px_total"] for ax in ("x", "y")
    }
    new_recompute["leak_norm_vs_saved"] = {
        h: _diff(
            [new["leak_norm"]["axes"]["x"][str(h)]["leak_norm"]],
            [saved_new["zero_leak"]["axes"]["x"][str(h)]["leak_norm"]],
        )
        for h in HALVES
    }

    print("[3/6] 独立复算合并完整序列的冻结判定 ...", flush=True)
    wx: list[tuple[str, np.ndarray, np.ndarray]] = []
    wy: list[tuple[str, np.ndarray, np.ndarray]] = []
    full_x = np.asarray(KV4.sweep_coords("x"), dtype=np.float64)
    full_y = np.asarray(KV4.sweep_coords("y"), dtype=np.float64)
    for h in HALVES:
        wx.append(("x", full_x, np.concatenate([old["profiles"]["sub"]["x"][h], new["profiles"]["sub"]["x"][h]])))
        wy.append(("y", full_y, new["profiles"]["sub"]["y"][h]))
    combined_stats_x = sorted(old_caps["x"]["stats"] + new_caps["x"]["stats"], key=lambda s: s["index"])
    combined_stats_y = new_caps["y"]["stats"]

    def _merged_kwargs() -> dict[str, Any]:
        if abs(float(old_man["exposure"]["final_us"]) - float(new_man["exposure"]["final_us"])) > 1e-9:
            raise RuntimeError("两会话曝光读回不一致，拒绝合并")
        return {
            "stats_x": combined_stats_x,
            "stats_y": combined_stats_y,
            "fo_x": {"shift_from_zero_cam": float(min(
                old_man["references"]["tilt_reference_x"]["shift_from_zero_cam_wrapped"],
                new_man["references"]["tilt_reference_x"]["shift_from_zero_cam_wrapped"],
            ))},
            "fo_y": {"shift_from_zero_cam": float(new_man["references"]["tilt_reference_y"]["shift_from_zero_cam_wrapped"])},
            "ref_x": {"zero_peak_counts": float(max(
                old_man["references"]["flat_start"]["peak"], new_man["references"]["flat_start"]["peak"]
            ))},
            "ref_y": {"zero_peak_counts": float(new_man["references"]["flat_start"]["peak"])},
            "exposure_us_x": float(new_man["exposure"]["final_us"]),
            "exposure_us_y": float(new_man["exposure"]["final_us"]),
            "frame_count_x": int(KV4.FRAMES_PER_POINT),
            "frame_count_y": int(KV4.FRAMES_PER_POINT),
            "half_widths_x": HALVES,
            "half_widths_y": HALVES,
            "zero_leak_subtracted": True,
        }

    kwargs_merged = _merged_kwargs()
    merged_res = KV4.evaluate_v4(wx, wy, **kwargs_merged)
    res_saved = saved_result["result"]
    merged_recompute: dict[str, Any] = {
        "gates": merged_res["gates"],
        "gates_match_saved": all(
            merged_res["gates"][k] == res_saved["gates"][k] for k in merged_res["gates"]
        ),
        "design_pass": merged_res["design_pass"],
        "criteria_judged": merged_res["criteria_judged"],
        "verdict": merged_res["verdict"],
        "verdict_match_saved": merged_res["verdict"] == res_saved["verdict"],
        "fit": {k: _fit_summary(merged_res["fit_diag"][k]) for k in ("base", "gain2")},
        "fit_match_saved": all(
            _diff(
                [merged_res["fit_diag"][kind][key]],
                [res_saved["fit_diag"][kind][key]],
            )["all_close"]
            for kind in ("base", "gain2")
            for key in ("R", "s", "cx_x", "cx_y", "corr_Rs", "se_R", "se_s", "rms_frac")
        ),
        "windows": [
            {"axis": row["axis"], "half": row.get("half"), "W_raw": row.get("W_raw"),
             "platform_res_ok": row.get("platform_res_ok"), "cover_ptp_frac": row.get("cover_ptp_frac"),
             "x50": row.get("x50"), "W_rel": row.get("W_rel"), "g6_ok": row.get("g6_ok")}
            for row in merged_res["windows"]
        ],
        "windows_match_saved": all(
            _diff(
                [row.get(key) if row.get(key) is not None else 0.0],
                [srow.get(key) if srow.get(key) is not None else 0.0],
            )["all_close"]
            for row, srow in zip(merged_res["windows"], res_saved["windows"])
            for key in ("W_raw", "span", "cover_ptp_frac", "W_rel")
        ),
        "boundary_x_191_192": {
            str(h): {
                "old_last": float(wx[i][2][GAP_X_START - 1]),
                "new_first": float(wx[i][2][GAP_X_START]),
            }
            for i, h in enumerate(HALVES)
        },
        "boundary_match_saved": all(
            _diff(
                [wx[i][2][GAP_X_START - 1], wx[i][2][GAP_X_START]],
                [saved_merged["merge"]["boundary_x_191_192"][str(h)]["old_last_idx191"],
                 saved_merged["merge"]["boundary_x_191_192"][str(h)]["new_first_idx192"]],
            )["all_close"]
            for i, h in enumerate(HALVES)
        ),
        "leak_norm_match_saved": {
            "old_x": all(
                _diff([old["leak_norm"]["axes"]["x"][str(h)]["leak_norm"]],
                      [saved_result["sessions"]["old"]["leak_norm_x"][str(h)]])["all_close"]
                for h in HALVES
            ),
            "new_x": all(
                _diff([new["leak_norm"]["axes"]["x"][str(h)]["leak_norm"]],
                      [saved_result["sessions"]["new"]["zero_leak"]["axes"]["x"][str(h)]["leak_norm"]])["all_close"]
                for h in HALVES
            ),
        },
        "mean_total_ratio_new_over_old_x": float(new["mean_total"]["x"] / old["mean_total"]["x"]),
        "mean_total_ratio_match_saved": _diff(
            [new["mean_total"]["x"] / old["mean_total"]["x"]],
            [saved_merged["merge"]["mean_total_ratio_new_over_old_x"]],
        )["all_close"],
        "max_stored_old": old_caps["x"]["max_stored"],
        "saturated_px_total_old": old_caps["x"]["saturated_px_total"],
    }

    print("[4/6] 新会话干净 Y 轴 243 点诊断拟合 ...", flush=True)
    y_only = _y_only_diagnostic(new, new_man, new_caps["y"]["stats"])

    print("[5/6] v5 判定封装与稳定性检查 ...", flush=True)
    v5_on_merged = evaluate_v5(wx, wy, **kwargs_merged)
    stability = {
        "old_x_0_39_over_40_87": stability_ratio(old["profiles"]["sub"]["x"][STABILITY_H], STABILITY_A, STABILITY_B),
        "new_y_0_39_over_40_87": stability_ratio(new["profiles"]["sub"]["y"][STABILITY_H], STABILITY_A, STABILITY_B),
        "new_x_tail_0_39_over_40_50": stability_ratio(new["profiles"]["sub"]["x"][STABILITY_H], (0, 39), (40, 50)),
        "threshold_proposed": STABILITY_THRESHOLD,
        "old_x_fail": bool(
            stability_ratio(old["profiles"]["sub"]["x"][STABILITY_H], STABILITY_A, STABILITY_B)
            > STABILITY_THRESHOLD
        ),
        "new_y_pass": bool(
            stability_ratio(new["profiles"]["sub"]["y"][STABILITY_H], STABILITY_A, STABILITY_B)
            <= STABILITY_THRESHOLD
        ),
    }
    v5_logic = {
        "merged_v4_passed_raw": v5_on_merged["v4_passed_raw"],
        "merged_v5_criteria_pass": v5_on_merged["v5_criteria_pass"],
        "merged_v5_v2_fails": v5_on_merged["v5_v2_fails"],
        "merged_v2_fails_from_v4": _read_json(gap_dir / "merged_diagnostic_v2_replay.json")["fails"],
        "stability": stability,
        "normalization": {
            "per_session_caliber": saved_merged["merge"]["per_session_caliber"],
            "x_v1_conservative": saved_merged["merge"]["v1_reference_combination"],
            "single_session_new_y_no_cross_session_step": True,
            "note": "跨会话台阶仅出现在拼接口径；单会话 Y 不使用 old-X 的 mean_total/泄漏归一",
        },
    }

    print("[6/6] S0 名义合成重放 ...", flush=True)
    s0 = None if skip_synthetic else _s0_nominal()

    payload: dict[str, Any] = {
        "schema": "pupil-knife-v5-offline-test-1",
        "generated": _iso(),
        "device": "none; strictly offline (no SLM / CCD / laser)",
        "frozen_verdict_unchanged": "DESIGN_GATE_FAILED_V4",
        "inputs": {
            "new_profiles_sha256": _sha256(new_dir / "pupil_knife_v4_profiles.json"),
            "merged_profiles_sha256": _sha256(gap_dir / "merged_full_sequence_profiles.json"),
            "merged_analysis_sha256": _sha256(gap_dir / "merged_full_sequence_analysis.json"),
            "v4_frozen_script_sha256": _sha256(REPO_ROOT / V4_REL),
        },
        "new_session_recompute": new_recompute,
        "merged_recompute": merged_recompute,
        "y_only_diagnostic": y_only,
        "v5_logic": v5_logic,
        "s0_nominal": s0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_json} in {payload['elapsed_s']} s", flush=True)
    return payload


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT, help="离线结果 JSON 路径")
    ap.add_argument("--skip-synthetic", action="store_true", help="跳过 S0 名义合成重放（节省时间）")
    args = ap.parse_args(argv)
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    payload = run(skip_synthetic=args.skip_synthetic, out_json=out)
    ok = bool(
        all(v["all_close"] for k, v in payload["new_session_recompute"].items() if isinstance(v, dict) and "all_close" in v)
        and payload["merged_recompute"]["gates_match_saved"]
        and payload["merged_recompute"]["verdict_match_saved"]
        and payload["merged_recompute"]["fit_match_saved"]
        and payload["merged_recompute"]["windows_match_saved"]
        and payload["merged_recompute"]["boundary_match_saved"]
        and payload["merged_recompute"]["mean_total_ratio_match_saved"]
    )
    print(f"recompute_consistency={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
