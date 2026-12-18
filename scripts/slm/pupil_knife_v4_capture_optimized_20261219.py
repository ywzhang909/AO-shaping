"""v4 光瞳中心刀口复测：采集循环离线加速版（2026-12-19）。

目的：在不改动**任何冻结门控**的前提下，把每点的 64×(相位传输 + dwell +
单帧读 + 统计) 降为 **1 次相位传输 + 1 次 dwell + 64 次纯读 + 1 次统计**，
使 ``device_20261218T190000Z`` 中测得的 ~71 s/点降到 ~11 s/点量级。

硬不变量（与冻结 ``_capture_axis_sweep_v4`` **输出逐位等价**）：

- 每点相位**只传输一次**（同一 ``edge`` 下 64 帧相位完全相同，冻结循环内 64 次
  ``_display`` 是纯冗余）；``DWELL_S`` 仍是 0.5 s，传输后**只等一次**。
- 64 帧**逐帧读取**（``get_numpy_image(n_sample=1, skip_first=False)``），**不使用**
  ``n_sample=64`` 硬件突发：驱动突发只累加均值并丢弃逐帧数据，会丢掉冻结循环的
  逐帧 ``≥FULL_SCALE`` 硬饱和停止保证。
- 逐帧饱和检查**保留且立即生效**：任一帧 ``saturated_px != 0`` 立即
  ``RuntimeError``，与冻结循环同一条错误文案、同一次时机（在第 k+1 帧读到后立刻）。
- 均值帧 / 方差 / ``_frame_stats`` / 窗口能量 / 剖面 / 保存格式全部沿用冻结实现，
  唯一区别是跳过重复的相位传输与 dwell。

安全模式 ``--self-check``：纯离线，用合成帧替身验证优化循环相对冻结循环的
**输出等价性**（不打开 SLM/CCD/激光）。机上等价性验证见
``pupil_knife_v4_capture_equivcheck_20261219.py``。
"""

from __future__ import annotations

import argparse
import importlib.util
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


KV3 = _load_module(
    "ke_v3_opt", REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v3_20261215.py"
)
V3W = _load_module(
    "ke_v3_device_ready_opt",
    REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v3_device_ready_20261215.py",
)
V4 = _load_module(
    "ke_v4_opt",
    REPO_ROOT / "scripts" / "slm" / "hwverify_pupil_knife_v4_device_ready_20261217.py",
)

FRAMES_PER_POINT = int(V4.FRAMES_PER_POINT)
V4_HALVES = tuple(int(h) for h in V4.V4_HALVES)
FULL_SCALE = float(KV3.FULL_SCALE)
DWELL_S = float(KV3.DWELL_S)


def _build_phase(edge: float, axis_i: int) -> np.ndarray:
    return KV3.KE.build_halfplane_ramp(
        edge=float(edge),
        period=int(KV3.PERIOD),
        axis=int(axis_i),
        panel_shape=(int(KV3.PANEL_H), int(KV3.PANEL_W)),
    )


def capture_axis_sweep_v4_optimized(
    *,
    axis: str,
    axis_i: int,
    xs: np.ndarray,
    cam: Any,
    slm: Any,
    exp_ms: float,
    fo_pos: tuple[float, float],
    frames_dir: Path,
    phase_cache: dict[tuple[int, float], np.ndarray] | None = None,
) -> dict[str, Any]:
    """优化版 ``_capture_axis_sweep_v4``：逐点单次传输/dwell，输出与冻结版等价。

    输出 dict 与冻结实现字段一致：``xs`` / ``profiles`` / ``stats`` /
    ``mean_total``，并额外返回 ``timing`` 供验证脚本逐点核对。
    """
    del exp_ms  # 与冻结 grab_locked_exposure_frame 一致：扫描路径不重设曝光。
    halves = V4_HALVES
    e_raw_by_h: dict[int, list[float]] = {h: [] for h in halves}
    tot_list: list[float] = []
    stats_list: list[dict[str, Any]] = []
    frames_dir.mkdir(parents=True, exist_ok=True)
    if phase_cache is None:
        phase_cache = {}

    t_transfer = 0.0
    t_read = 0.0
    for i, edge in enumerate(xs):
        key = (int(axis_i), float(edge))
        phase = phase_cache.get(key)
        if phase is None:
            phase = _build_phase(float(edge), int(axis_i))
            phase_cache[key] = phase

        # 每点仅一次相位传输 + 一次 dwell（冻结循环里这两步重复了 64 次）。
        t0 = time.perf_counter()
        KV3.S2B1._display(slm, phase, int(V3W.ENC_SCALE))
        time.sleep(DWELL_S)
        t_transfer += time.perf_counter() - t0

        sum_frame: np.ndarray | None = None
        sumsq: np.ndarray | None = None
        t1 = time.perf_counter()
        for _k in range(FRAMES_PER_POINT):
            frame = np.asarray(
                cam.get_numpy_image(n_sample=1, skip_first=False)
            )
            f = np.asarray(frame, dtype=np.float64)
            # 逐帧硬饱和检查：与冻结 grab_locked_exposure_frame 同文案、同时机。
            sat_px = int((f >= FULL_SCALE - 0.5).sum())
            if sat_px != 0:
                raise RuntimeError(
                    "锁曝光扫描帧饱和："
                    f"saturated_px={sat_px} > 0，禁止 retake/降曝光续采"
                )
            sum_frame = f.copy() if sum_frame is None else sum_frame + f
            sumsq = f * f if sumsq is None else sumsq + f * f
        t_read += time.perf_counter() - t1

        assert sum_frame is not None and sumsq is not None
        mean_frame = sum_frame / float(FRAMES_PER_POINT)
        var_frame = np.clip(
            sumsq / float(FRAMES_PER_POINT) - mean_frame ** 2, 0.0, None
        )
        st = KV3.S1B._frame_stats(np.rint(mean_frame), FULL_SCALE)

        mean_u16 = np.rint(mean_frame * 16.0).astype(np.uint16)
        base_path = frames_dir / f"sweep_{axis}_{i:04d}.npy"
        KV3.S1B._save_npy(base_path, mean_u16)
        for h in halves:
            V3W._link_or_copy(base_path, frames_dir / f"sweep_{axis}_h{h}_{i:04d}.npy")
        np.save(frames_dir / f"var_{axis}_{i:04d}.npy", var_frame.astype(np.float32))

        stats_list.append({"index": i, "mean_frame_scale": 16.0, **dict(st)})
        tot_list.append(float(mean_frame.sum()))
        for h in halves:
            w = KV3.S2B1._window_energy(
                mean_frame, float(fo_pos[0]), float(fo_pos[1]), int(h)
            )
            e_raw_by_h[h].append(float(w["E"]))

    profiles: dict[int, np.ndarray] = {}
    for h in halves:
        profiles[h] = V3W._profile_from_window_energies(
            np.asarray(e_raw_by_h[h], dtype=np.float64),
            np.asarray(tot_list, dtype=np.float64),
        )
    return {
        "xs": [float(v) for v in xs],
        "profiles": {str(h): profiles[h].tolist() for h in halves},
        "stats": stats_list,
        "mean_total": float(np.mean(tot_list)),
        "timing": {
            "n_points": int(len(xs)),
            "seconds_transfer_dwell": float(t_transfer),
            "seconds_reads": float(t_read),
        },
    }


# --------------------------------------------------------------------------- #
# 离线自检：合成帧替身，验证输出等价性（不打开任何设备）
# --------------------------------------------------------------------------- #
class _FakeCam:
    """按轮次返回固定合成帧序列的相机替身；可选择在第 k 帧注入饱和。"""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._ptr = 0
        self.calls: list[int] = []

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        assert n_sample == 1
        self.calls.append(n_sample)
        fr = self._frames[self._ptr % len(self._frames)]
        self._ptr += 1
        return fr.copy()


class _FakeSLM:
    def __init__(self) -> None:
        self.displays = 0

    def create_phase_from_array(self, phase: np.ndarray, max_grayscale: int) -> np.ndarray:
        return np.asarray(phase)

    def display_data(self, gray: np.ndarray, wait_time_s: float = 0.0, memory_number: Any = None) -> None:
        self.displays += 1


def _synthetic_frames(n: int, shape: tuple[int, int], seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.integers(100, 400, size=shape).astype(np.float64)
    frames = []
    for k in range(n):
        noise = rng.normal(0.0, 5.0, size=shape)
        frames.append(np.clip(base + noise, 0, FULL_SCALE).astype(np.uint16))
    return frames


def _run_selfcheck(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = (64, 64)  # 小面板模拟，足以覆盖统计算子等价性
    n_frames = FRAMES_PER_POINT
    xs = np.array([100.0, 150.0], dtype=np.float64)
    fo_pos = (32.0, 32.0)

    # 冻结循环的等价替身：每帧重新传输/dwell（用 FakeSLM 计数），逐帧抓取。
    def frozen_equiv() -> dict[str, Any]:
        halves = V4_HALVES
        e_raw_by_h: dict[int, list[float]] = {h: [] for h in halves}
        tot_list: list[float] = []
        stats_list: list[dict[str, Any]] = []
        fdir = out_dir / "frozen"
        fdir.mkdir(parents=True, exist_ok=True)
        cam = _FakeCam(_synthetic_frames(n_frames * len(xs), shape, seed=7))
        slm = _FakeSLM()
        for i, edge in enumerate(xs):
            phase = _build_phase(float(edge), axis_i=0)
            sum_frame = None
            sumsq = None
            for _k in range(FRAMES_PER_POINT):
                # 冻结 grab_locked_exposure_frame 的等价：display + dwell + 单帧 + 饱和硬停
                slm.create_phase_from_array(phase, int(V3W.ENC_SCALE))
                slm.display_data(np.asarray(phase))
                fr = cam.get_numpy_image(n_sample=1, skip_first=False)
                f = np.asarray(fr, dtype=np.float64)
                sat_px = int((f >= FULL_SCALE - 0.5).sum())
                if sat_px != 0:
                    raise RuntimeError("锁曝光扫描帧饱和")
                sum_frame = f.copy() if sum_frame is None else sum_frame + f
                sumsq = f * f if sumsq is None else sumsq + f * f
            mean_frame = sum_frame / float(FRAMES_PER_POINT)
            var_frame = np.clip(
                sumsq / float(FRAMES_PER_POINT) - mean_frame ** 2, 0.0, None
            )
            st = KV3.S1B._frame_stats(np.rint(mean_frame), FULL_SCALE)
            mean_u16 = np.rint(mean_frame * 16.0).astype(np.uint16)
            KV3.S1B._save_npy(fdir / f"sweep_0_{i:04d}.npy", mean_u16)
            np.save(fdir / f"var_0_{i:04d}.npy", var_frame.astype(np.float32))
            stats_list.append({"index": i, "mean_frame_scale": 16.0, **dict(st)})
            tot_list.append(float(mean_frame.sum()))
            for h in halves:
                w = KV3.S2B1._window_energy(mean_frame, fo_pos[0], fo_pos[1], int(h))
                e_raw_by_h[h].append(float(w["E"]))
        profiles = {}
        for h in halves:
            profiles[h] = V3W._profile_from_window_energies(
                np.asarray(e_raw_by_h[h], dtype=np.float64),
                np.asarray(tot_list, dtype=np.float64),
            )
        return {
            "xs": [float(v) for v in xs],
            "profiles": {str(h): profiles[h].tolist() for h in halves},
            "stats": stats_list,
            "mean_total": float(np.mean(tot_list)),
            "slm_displays": slm.displays,
        }

    frozen = frozen_equiv()

    cam_opt = _FakeCam(_synthetic_frames(n_frames * len(xs), shape, seed=7))
    slm_opt = _FakeSLM()
    opt = capture_axis_sweep_v4_optimized(
        axis="0",
        axis_i=0,
        xs=xs,
        cam=cam_opt,
        slm=slm_opt,
        exp_ms=0.025,
        fo_pos=fo_pos,
        frames_dir=out_dir / "opt",
    )

    # 逐项比较
    diffs: list[str] = []
    if frozen["xs"] != opt["xs"]:
        diffs.append("xs mismatch")
    for h in V4_HALVES:
        a = np.asarray(frozen["profiles"][str(h)], dtype=np.float64)
        b = np.asarray(opt["profiles"][str(h)], dtype=np.float64)
        if not np.allclose(a, b, rtol=0, atol=0):
            diffs.append(f"profile h{h} mismatch max|d|={np.max(np.abs(a - b)):.3e}")
    if not abs(frozen["mean_total"] - opt["mean_total"]) < 1e-6:
        diffs.append(
            f"mean_total mismatch {frozen['mean_total']:.6f} vs {opt['mean_total']:.6f}"
        )
    for sa, sb in zip(frozen["stats"], opt["stats"]):
        for key in ("peak", "saturated_px", "mean", "median_bg", "total_bgsub"):
            if sa[key] != sb[key]:
                diffs.append(f"stat[{sa['index']}].{key} mismatch {sa[key]} vs {sb[key]}")

    # 帧文件逐字节一致性
    import hashlib

    def _h(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for i in range(len(xs)):
        fz = _h(out_dir / "frozen" / f"sweep_0_{i:04d}.npy")
        op = _h(out_dir / "opt" / f"sweep_0_{i:04d}.npy")
        if fz != op:
            diffs.append(f"mean frame file {i} hash mismatch")
        fz = _h(out_dir / "frozen" / f"var_0_{i:04d}.npy")
        op = _h(out_dir / "opt" / f"var_0_{i:04d}.npy")
        if fz != op:
            diffs.append(f"var frame file {i} hash mismatch")

    candidate = len(diffs) == 0
    print(f"self-check candidate_equivalent={candidate}")
    print(
        f"  frozen slm_displays={frozen['slm_displays']} (per-frame), "
        f"optimized slm_displays={slm_opt.displays} (once per point)"
    )
    print(
        f"  optimized timing: transfer+dwell={opt['timing']['seconds_transfer_dwell']:.4f}s "
        f"reads={opt['timing']['seconds_reads']:.4f}s"
    )
    for d in diffs:
        print(f"  DIFF: {d}")
    return 0 if candidate else 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--self-check",
        action="store_true",
        help="纯离线等价性自检（不打开任何设备）",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data" / "debug" / "pupil_knife_v4_20261219" / "selfcheck",
    )
    args = ap.parse_args(argv)
    if args.self_check:
        return _run_selfcheck(Path(args.out))
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
