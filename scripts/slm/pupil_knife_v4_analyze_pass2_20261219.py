"""v4 刀口复测第二轮（0.025 ms，P2 二次运行）离线分析 —— 第 2 份。

背景
----
2026-12-18 晚的 P2 二次运行（``device_20261218T190000Z``）在写入第 192 点相位时
因 SLM 驱动 USB 写错误 ``-10032`` 中止，落盘 X 轴 192/243 点（Y 轴 0/243）。
本脚本是纯离线分析，**不碰设备、不改任何冻结常数/判据**，只回答两件事：

A. 光路是否一致（口径：零级/一级峰位置、两轴一阶位移、扫描过程零级稳定性，
   并与当日凌晨首轮会话及更早会话对照）。
B. 结合算法需要确定分析口径（口径：整帧总能量分母、固定一级窗中心与半宽、
   零级泄漏扣除、有效扫描段覆盖、饱和口径 stored/16）。

纪律：本脚本任何数字都不构成对冻结门（G1′–G6′ / V1–V8 / §3.1）的修改或翻案；
数据不完整（X 192/243、Y 0/243）本身即意味着无法判通过或失败。
"""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_MAIN = REPO_ROOT / "data/debug/pupil_knife_v4_replan_20261218/device_20261218T190000Z"
RUN_PREV = REPO_ROOT / "data/debug/pupil_knife_v4_20261217/device_20261218T012821Z"
OUT_JSON = RUN_MAIN / "offline_analysis_pass2.json"
SCALE = 16.0  # sweep_*.npy = round(mean_frame * 16)
FULL_SCALE = 4095


def _load(name: str, rel: str) -> Any:
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bgsub_peak(img: np.ndarray) -> dict[str, float]:
    a = np.asarray(img, dtype=np.float64)
    d = a - float(np.median(a))
    iy, ix = np.unravel_index(int(np.argmax(d)), d.shape)
    return {"x": float(ix), "y": float(iy), "counts": float(d[iy, ix])}


def _load_ref(run: Path, name: str) -> np.ndarray | None:
    p = run / "references" / f"{name}.npy"
    return np.load(p) if p.exists() else None


def _sweep_files(frames_dir: Path) -> list[Path]:
    return [
        Path(f)
        for f in sorted(glob.glob(str(frames_dir / "sweep_x_*.npy")))
        if "_h" not in Path(f).name
    ]


def part_a_optical_consistency() -> dict[str, Any]:
    """A. 光路一致性：峰位、位移、扫描过程零级稳定性、历史对照。"""
    out: dict[str, Any] = {"sessions": {}, "x_sweep_zero_stability": {}}

    # 会话级参考帧峰位（当前轮 + 当日凌晨 + 更早）
    session_dirs = [RUN_MAIN, RUN_PREV]
    session_dirs += [
        Path(d)
        for d in sorted(glob.glob(str(REPO_ROOT / "data/debug/pupil_knife_v4_20261217" / "*")))
        if Path(d).is_dir()
    ]
    seen = set()
    for d in session_dirs:
        tag = f"{d.parent.name}/{d.name}"
        if tag in seen:
            continue
        seen.add(tag)
        flat = _load_ref(d, "flat_start")
        if flat is None:
            continue
        entry: dict[str, Any] = {"flat_zero_peak": _bgsub_peak(flat)}
        for ax in ("x", "y"):
            ref = _load_ref(d, f"tilt_reference_{ax}")
            if ref is not None:
                entry[f"tilt_{ax}_peak"] = _bgsub_peak(ref)
        out["sessions"][tag] = entry

    # 当前轮的平场/参考由 manifest 直接给出（更权威）
    man = json.loads((RUN_MAIN / "manifest.json").read_text(encoding="utf-8"))
    ref = man.get("references", {})
    out["current_manifest_shifts"] = {
        "x": ref.get("tilt_reference_x", {}).get("shift_from_zero_cam_raw"),
        "y": ref.get("tilt_reference_y", {}).get("shift_from_zero_cam_raw"),
        "min_shift_cam": ref.get("tilt_reference_x", {}).get("min_shift_cam"),
        "shift_ok_x": ref.get("tilt_reference_x", {}).get("shift_ok"),
        "shift_ok_y": ref.get("tilt_reference_y", {}).get("shift_ok"),
    }

    # 扫描过程中零级峰位稳定性（固定窗搜索，避免末段 +1 级耗尽干扰）
    frames_dir = RUN_MAIN / "frames"
    files = _sweep_files(frames_dir)
    zero_xy = []
    for f in files:
        a = np.load(f).astype(np.float64) / SCALE
        zc = a[1159 - 40 : 1159 + 41, 1273 - 40 : 1273 + 41]
        iy, ix = np.unravel_index(int(np.argmax(zc)), zc.shape)
        zero_xy.append((1273 - 40 + ix, 1159 - 40 + iy))
    z = np.array(zero_xy, dtype=np.float64)
    out["x_sweep_zero_stability"] = {
        "n_points": int(z.shape[0]),
        "x_span_px": int(z[:, 0].max() - z[:, 0].min()),
        "y_span_px": int(z[:, 1].max() - z[:, 1].min()),
        "median_xy": [float(np.median(z[:, 0])), float(np.median(z[:, 1]))],
        "first10_median_xy": [float(np.median(z[:10, 0])), float(np.median(z[:10, 1]))],
        "last10_median_xy": [float(np.median(z[-10:, 0])), float(np.median(z[-10:, 1]))],
    }
    return out


def part_b_algorithm_caliber() -> dict[str, Any]:
    """B. 算法口径：整帧总能量分母、+1 级窗能量、零级泄漏、有效段、饱和口径。"""
    v4 = _load("ke_v4_pass2_20261219", "scripts/slm/hwverify_pupil_knife_v4_device_ready_20261217.py")
    s2b1 = _load(
        "s2b1_pass2_20261219", "scripts/slm/hwverify_s2b_illumination_map_20261210.py"
    )

    man = json.loads((RUN_MAIN / "manifest.json").read_text(encoding="utf-8"))
    ref = man["references"]
    fo_x = tuple(ref["tilt_reference_x"]["first_order_peak_cam"])
    fo_y = tuple(ref["tilt_reference_y"]["first_order_peak_cam"])
    halves = tuple(int(h) for h in man["method"]["half_widths"])

    flat = np.load(RUN_MAIN / "references" / "flat_start.npy").astype(np.float64)
    flat_bg = float(np.median(flat))
    flat_total = float(np.clip(flat - flat_bg, 0.0, None).sum())

    # 平场同曝光一级窗泄漏（原始，算法口径）
    leak_raw = {"x": {}, "y": {}}
    for ax, pos in (("x", fo_x), ("y", fo_y)):
        for h in halves:
            w = s2b1._window_energy(flat, float(pos[0]), float(pos[1]), int(h))
            leak_raw[ax][str(int(h))] = float(w["E"])

    # 扫描：每点整帧总能量（与冻结 tot_list 同口径）+ 一级窗能量
    files = _sweep_files(RUN_MAIN / "frames")
    tot = []  # 整帧 sum（与冻结 mean_frame.sum() 一致，未扣背景）
    e_win = {h: [] for h in halves}
    sat_true = []  # mean_frame>=FULL_SCALE 的像素数（stored/16）
    mean_peak_counts = []  # 均值帧峰值 counts
    for f in files:
        stored = np.load(f)
        mean_frame = stored.astype(np.float64) / SCALE
        tot.append(float(mean_frame.sum()))
        mean_peak_counts.append(float(mean_frame.max()))
        sat_true.append(int((mean_frame >= FULL_SCALE).sum()))
        for h in halves:
            w = s2b1._window_energy(mean_frame, float(fo_x[0]), float(fo_x[1]), int(h))
            e_win[h].append(float(w["E"]))

    # 零级泄漏归一化（算法口径：raw * mean_total/flat_total）
    mean_total = float(np.mean(tot)) if tot else 0.0
    leak_norm = {
        ax: {
            str(int(h)): leak_raw[ax][str(int(h))] * (mean_total / flat_total if flat_total else 1.0)
            for h in halves
        }
        for ax in ("x", "y")
    }

    # 有效扫描段：X 覆盖 192/243，判据要求两端平台，末段 +1 级耗尽处不可用
    n_total = int(round((man["method"]["sweep_x"][1] - man["method"]["sweep_x"][0]) / man["method"]["sweep_x"][2])) + 1
    x0, x1, step = man["method"]["sweep_x"]
    edge_covered = [float(x0), float(x0 + step * (len(files) - 1))] if files else [None, None]

    # 剖面扣除零级后的 +1 级能量（h=96 示例），观察是否随刀口推进单调下降（正确）而非异常
    e96 = np.array(e_win[96], dtype=np.float64)
    tot_arr = np.array(tot, dtype=np.float64)
    tot_arr = np.where(np.isfinite(tot_arr) & (tot_arr > 0.0), tot_arr, 1.0)
    # 冻结口径：先 E_norm = E_raw/tot*mean(tot)，再减 leak_norm（同归一尺度）
    e96_norm = e96 / tot_arr * float(np.mean(tot_arr))
    e96_sub = e96_norm - leak_norm["x"]["96"]

    return {
        "caliber_notes": {
            "total_energy_denominator": "每点整帧 mean_frame.sum()（含零级，与冻结 tot_list 一致）",
            "window_center": {"x": list(fo_x), "y": list(fo_y)},
            "window_halves": list(halves),
            "window_energy": "固定窗 (cx±h, cy±h) 减帧中值背景后求和",
            "zero_leak_subtracted_in_frozen": bool(man["method"].get("zero_leak_subtracted", False)),
            "zero_leak_rule": "raw_energy(平场窗) × (扫描mean_total/平场flat_total)",
            "saturation_rule": "stored uint16 / 16 = mean_frame; 饱和当 mean_frame>=4095（stored>=65520）",
        },
        "flat": {
            "peak_counts": float(flat.max()),
            "flat_total": flat_total,
            "flat_bg": flat_bg,
            "leak_raw": leak_raw,
        },
        "scan_coverage": {
            "n_points_captured": len(files),
            "n_points_total_per_axis": n_total,
            "axis_x_done": f"{len(files)}/{n_total}",
            "axis_y_done": f"0/{n_total}",
            "edge_covered_panel_px": edge_covered,
            "edge_total_range_panel_px": [float(x0), float(x1)],
        },
        "total_energy": {
            "mean_total": mean_total,
            "min": float(np.min(tot)) if tot else None,
            "max": float(np.max(tot)) if tot else None,
        },
        "zero_leak_normalized": leak_norm,
        "saturation": {
            "frames_with_true_saturation": int(sum(1 for s in sat_true if s > 0)),
            "n_frames": len(sat_true),
            "max_mean_peak_counts": float(max(mean_peak_counts)) if mean_peak_counts else None,
            "min_mean_peak_counts": float(min(mean_peak_counts)) if mean_peak_counts else None,
            "soft_upper_counts": 3200.0,
        },
        "profile_e96": {
            "first5": e96[:5].tolist() if len(e96) >= 5 else e96.tolist(),
            "last5": e96[-5:].tolist() if len(e96) >= 5 else e96.tolist(),
            "first5_minus_leak": e96_sub[:5].tolist() if len(e96_sub) >= 5 else e96_sub.tolist(),
            "last5_minus_leak": e96_sub[-5:].tolist() if len(e96_sub) >= 5 else e96_sub.tolist(),
            "first5_norm": e96_norm[:5].tolist() if len(e96_norm) >= 5 else e96_norm.tolist(),
            "monotonic_fraction": float(
                np.mean(np.diff(e96_norm) <= 0)
            )
            if len(e96_norm) > 1
            else None,
        },
    }


def main() -> int:
    a = part_a_optical_consistency()
    b = part_b_algorithm_caliber()
    payload = {"run": str(RUN_MAIN.relative_to(REPO_ROOT)), "A_optical_consistency": a, "B_algorithm_caliber": b}
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    print("========== A. 光路一致性 ==========")
    for tag, e in a["sessions"].items():
        p = e["flat_zero_peak"]
        print(f"  {tag:50s} flat_zero=({p['x']:.0f},{p['y']:.0f}) pk={p['counts']:.0f}")
    print("  current shifts:", a["current_manifest_shifts"])
    z = a["x_sweep_zero_stability"]
    print(f"  x-sweep zero stability: span=({z['x_span_px']},{z['y_span_px']})px "
          f"median={z['median_xy']} first10={z['first10_median_xy']} last10={z['last10_median_xy']}")

    print("\n========== B. 算法口径 ==========")
    c = b["caliber_notes"]
    print("  total denom:", c["total_energy_denominator"])
    print("  window center:", c["window_center"], "halves:", c["window_halves"])
    print("  cover:", b["scan_coverage"]["axis_x_done"], "&", b["scan_coverage"]["axis_y_done"],
          "edge covered:", b["scan_coverage"]["edge_covered_panel_px"], "/ total", b["scan_coverage"]["edge_total_range_panel_px"])
    s = b["saturation"]
    print(f"  saturation: {s['frames_with_true_saturation']}/{s['n_frames']} frames sat; "
          f"mean peak counts {s['min_mean_peak_counts']:.0f}..{s['max_mean_peak_counts']:.0f} (soft {s['soft_upper_counts']:.0f})")
    print("  leak_raw x96:", b["flat"]["leak_raw"]["x"]["96"], " leak_norm x96:", b["zero_leak_normalized"]["x"]["96"])
    pe = b["profile_e96"]
    print("  profile e96 first5:", [round(v, 0) for v in pe["first5"]], " last5:", [round(v, 0) for v in pe["last5"]])
    print("  e96 monotone-decreasing fraction:", None if pe["monotonic_fraction"] is None else round(pe["monotonic_fraction"], 3))
    print("\nwritten:", OUT_JSON.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
