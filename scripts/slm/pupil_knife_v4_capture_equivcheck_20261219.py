"""v4 光瞳中心刀口复测：优化采集循环的**机上**等价性验证（2026-12-19）。

用法：先让优化自检（``pupil_knife_v4_capture_optimized_20261219.py --self-check``）
离线通过，再在设备在线时运行本脚本，对比冻结 ``_capture_axis_sweep_v4`` 与
优化 ``capture_axis_sweep_v4_optimized`` 在**同一小批量**上的输出。

小批量固定：沿 x 轴 8 个刀口位置（``xs`` 由冻结扫描几何截取），每点
``FRAMES_PER_POINT=64`` 帧，曝光沿用 P1 选取的 ``0.025 ms``（不覆盖）。

判定（与冻结门控无关，仅为采集路径等价性）：
- 每点均值帧 uint16 全等、方差帧 max|d| ≤ 0（逐位一致）；
- ``_frame_stats`` 五项（peak / saturated_px / mean / median_bg / total_bgsub）全等；
- 三档半窗（``V4_HALVES``）剖面 ``E`` 全等；
- 全程 sat==0（否则脚本在帧循环内硬停，不产出对比）。

任何一项不等即 FAIL，**不得**以「近似相等」放行；不得改动门控常量。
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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


OPT = _load_module(
    "ke_v4_opt_bench",
    REPO_ROOT / "scripts" / "slm" / "pupil_knife_v4_capture_optimized_20261219.py",
)
V4 = OPT.V4
V3W = OPT.V3W
KV3 = OPT.KV3

EXP_MS = 0.025  # P1_probe_v7 选取值（不覆盖平场门控）
N_POINTS = 8


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _pick_xs() -> np.ndarray:
    """冻结扫描几何中沿 x 轴均匀取 8 个刀口位置（居中对齐点附近，避开端点）。"""
    step = 8
    # 冻结：W=250, halves{32,96,160}，近侧外留 500 px，243 点/轴
    # 取以 0 为中心的窗口，跨度覆盖最窄半窗 32 px 的两侧
    xs = np.arange(-56.0, 57.0, step, dtype=np.float64)[:N_POINTS + 4]
    # 均匀取 8 个
    idx = np.linspace(0, len(xs) - 1, N_POINTS).round().astype(int)
    return xs[idx]


def _compare(a: dict[str, Any], b: dict[str, Any], a_dir: Path, b_dir: Path) -> list[str]:
    diffs: list[str] = []
    if a["xs"] != b["xs"]:
        diffs.append("xs mismatch")
    for h in V4.V4_HALVES:
        pa = np.asarray(a["profiles"][str(h)], dtype=np.float64)
        pb = np.asarray(b["profiles"][str(h)], dtype=np.float64)
        if not np.array_equal(pa, pb):
            diffs.append(f"profile h{h} mismatch max|d|={np.max(np.abs(pa - pb)):.3e}")
    for sa, sb in zip(a["stats"], b["stats"]):
        for key in ("peak", "saturated_px", "mean", "median_bg", "total_bgsub"):
            if sa[key] != sb[key]:
                diffs.append(
                    f"stat[{sa['index']}].{key} mismatch {sa[key]} vs {sb[key]}"
                )
    for i in range(len(a["xs"])):
        for label, sub in (("mean", f"sweep_x_{i:04d}.npy"), ("var", f"var_x_{i:04d}.npy")):
            fa = a_dir / sub
            fb = b_dir / sub
            if fa.exists() and fb.exists():
                da = np.load(fa)
                db = np.load(fb)
                if da.shape != db.shape:
                    diffs.append(f"{label} frame {i} shape mismatch")
                else:
                    md = float(np.max(np.abs(da.astype(np.float64) - db.astype(np.float64))))
                    if md != 0.0:
                        diffs.append(f"{label} frame {i} not identical max|d|={md:.3e}")
    return diffs


def run(out_root: Path) -> int:
    from ao_shaping.drivers.ccd.daheng import DahengCamera

    out_root.mkdir(parents=True, exist_ok=True)
    xs = _pick_xs()
    manifest: dict[str, Any] = {
        "id": "pupil_knife_v4_capture_equivcheck_20261219",
        "generated": _iso(),
        "exp_ms": EXP_MS,
        "n_points": int(len(xs)),
        "xs": xs.tolist(),
        "frames_per_point": int(OPT.FRAMES_PER_POINT),
        "note": "机上等价性验证：冻结 vs 优化采集循环，非门控，不改判据",
    }

    slm = None
    cam = None
    try:
        from ao_shaping.drivers.slm.santec import SantecSLM  # type: ignore

        slm = SantecSLM(monitor_id=1, wavelength_nm=1064.0)
        slm.open()
        cam = DahengCamera(camera_id=0)
        cam.open()
        cam.set_exposure_time(EXP_MS)

        # 与冻结 run_device 同口径：平场帧 → zero_peak（全局最大像素），再对 x 轴
        # 倾斜参考帧取一级峰，作为 x 轴 8 点扫描的 fo_pos（本验证仅跑 x 轴）。
        flat_phase = np.zeros((int(KV3.PANEL_H), int(KV3.PANEL_W)), dtype=np.float64)
        flat_frame = V3W.grab_locked_exposure_frame(
            cam, slm, flat_phase, V3W.ENC_SCALE, EXP_MS
        )
        flat_stats = KV3.S1B._frame_stats(flat_frame, KV3.FULL_SCALE)
        manifest["flat_peak"] = float(flat_stats["peak"])
        manifest["flat_saturated_px"] = int(flat_stats["saturated_px"])
        zero_peak = KV3.S2B1._peak_xy(flat_frame)[:2]
        ref_frame = V3W.grab_locked_exposure_frame(
            cam, slm, V3W._tilt_reference_phase(1), V3W.ENC_SCALE, EXP_MS
        )
        fo = KV3.S2B1._first_order_peak(
            ref_frame, (float(zero_peak[0]), float(zero_peak[1]))
        )
        fo_pos = (float(fo["peak_cam"][0]), float(fo["peak_cam"][1]))
        manifest["fo_pos_x"] = fo_pos

        # 冻结版
        t0 = time.perf_counter()
        frozen = V4._capture_axis_sweep_v4(
            axis="x",
            axis_i=0,
            xs=xs,
            cam=cam,
            slm=slm,
            exp_ms=EXP_MS,
            fo_pos=fo_pos,
            frames_dir=out_root / "frozen_frames",
        )
        t_frozen = time.perf_counter() - t0

        # 优化版
        t0 = time.perf_counter()
        opt = OPT.capture_axis_sweep_v4_optimized(
            axis="x",
            axis_i=0,
            xs=xs,
            cam=cam,
            slm=slm,
            exp_ms=EXP_MS,
            fo_pos=fo_pos,
            frames_dir=out_root / "opt_frames",
        )
        t_opt = time.perf_counter() - t0

        diffs = _compare(frozen, opt, out_root / "frozen_frames", out_root / "opt_frames")
        manifest.update(
            {
                "ok": len(diffs) == 0,
                "diffs": diffs,
                "seconds_frozen": float(t_frozen),
                "seconds_opt": float(t_opt),
                "speedup": float(t_frozen / t_opt) if t_opt > 0 else None,
                "frozen_stats_sat_max": int(
                    max(s["saturated_px"] for s in frozen["stats"])
                ),
                "opt_stats_sat_max": int(max(s["saturated_px"] for s in opt["stats"])),
            }
        )
    finally:
        release: dict[str, bool] = {}
        for name, dev in (("cam", cam), ("slm", slm)):
            if dev is not None:
                try:
                    dev.close()
                    release[name] = True
                except Exception:  # noqa: BLE001
                    release[name] = False
        manifest["device_release"] = release

    (out_root / "equivcheck.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if manifest.get("ok") else 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "debug"
        / "pupil_knife_v4_20261219"
        / "equivcheck",
    )
    args = ap.parse_args(argv)
    return run(Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
