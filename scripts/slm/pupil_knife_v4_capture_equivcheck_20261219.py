"""v4 光瞳中心刀口复测：采集循环的机上等价性验证（2026-12-19）。

在**真实设备**上实采 x 轴 8 点 × 64 帧 × 0.025 ms 原始帧，对同一帧流做两层证据：

1. **逐位等价（硬判据，真实帧精确回放）**：优化循环在机上采得 8 点 × 64 帧原始
   读数（逐帧 ``get_numpy_image(n_sample=1, skip_first=False)``），随后在同一批
   原始帧上分别回放冻结 ``_capture_axis_sweep_v4`` 与优化
   ``capture_axis_sweep_v4_optimized``：``_ReplayCam`` 按序返回同一帧序列，
   ``_AuditSLM`` 记录每次相位编码/显示而不驱动硬件；回放期间临时把标准库
   ``time.sleep`` 置空（``V3W.time``/``OPT.time``/``KV3.time`` 指向同一模块，
   审计如实记录）。比对均值帧 uint16 与方差帧 float32 **字节全等**、
   ``_frame_stats`` 五项、三档半窗剖面、``mean_total``、``xs``，并核对相位传输
   审计（冻结 512 次、优化 8 次；同点相位摘要相同）及活采-回放优化路径逐位一致。
2. **物理统计对照（软判据，非逐位）**：相机噪声使两次独立物理采集不可能逐位
   相等。在控制点（``xs[4]``，edge=1160.0）另用冻结循环**活采**一次（每帧
   display+dwell），与同点优化活采做统计一致性对照（全帧 Pearson r、总能量与
   三档半窗能量相对偏差）。预登记阈值：r ≥ 0.99、相对偏差 ≤ 5%。此层不构成任何
   冻结门控判据。

判定：回放逐位 diffs 为空 + 相位审计一致 + 活采与回放优化逐位一致 + 物理统计
达标 → PASS；任一项不满足即 FAIL，**不得以「近似相等」放行**。本脚本不改任何
冻结门控常量（§3.1 / G1′–G6′ / V1–V8 原样）。

固定小批量：x 轴 8 点取自冻结 ``sweep_coords("x")`` 的已采无饱和区间索引 0..191
（``np.linspace(0, 191, 8).round()`` → ``[0, 27, 55, 82, 109, 136, 164, 191]``），
每点 ``FRAMES_PER_POINT=64`` 帧，曝光 0.025 ms（P1 选定值）。输出目录必须是
``data/debug/`` 下的新空目录；原始帧、均值/方差帧与各阶段 JSON 全部落在该目录内。

设备纪律（docs/dev/hardware_discipline.md）：DeviceLock + wait_until_idle，
持锁后空等 ``--post-acquire-delay-s``（默认 210 s，满足 SLM 背靠背 ≥200 s）；
``-10002 未找到USB设备`` 属物理层——不重试 open，记录后立即停手；
finally 关闭 SLM/CCD、释放锁并写 ``device_release.json``。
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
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
    "ke_v4_capture_optimized_equivcheck",
    REPO_ROOT / "scripts" / "slm" / "pupil_knife_v4_capture_optimized_20261219.py",
)
V4 = OPT.V4
V3W = OPT.V3W
KV3 = OPT.KV3

EXP_MS = 0.025  # P1 选定曝光（不覆盖冻结平场门控）
N_POINTS = 8
CTRL_INDEX = 4  # xs[4] = 1160.0，位于已采区间 0..191 内
FRAMES_PER_POINT = int(OPT.FRAMES_PER_POINT)
PHYS_R_MIN = 0.99
PHYS_REL_MAX = 0.05

_STAT_KEYS = (
    "index",
    "mean_frame_scale",
    "peak",
    "saturated_px",
    "mean",
    "median_bg",
    "total_bgsub",
)


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_out_root(out_root: Path) -> None:
    resolved = out_root.resolve()
    debug_root = (REPO_ROOT / "data" / "debug").resolve()
    if debug_root not in resolved.parents and resolved != debug_root:
        raise ValueError(f"输出目录必须位于 data/debug/ 下：{resolved}")
    if resolved == debug_root:
        raise ValueError("输出目录不能是 data/debug 根目录本身")
    if resolved.exists() and any(resolved.iterdir()):
        raise ValueError(f"输出目录必须为新目录或空目录：{resolved}")


def _pick_xs() -> tuple[np.ndarray, list[int]]:
    """从冻结扫描几何的已采无饱和区间 0..191 内均匀取 8 个刀口位置。"""
    full = np.asarray(V4.sweep_coords("x"), dtype=np.float64)
    if len(full) != int(V4.N_PER_AXIS):
        raise RuntimeError(
            f"冻结 sweep_coords('x') 长度 {len(full)} != {V4.N_PER_AXIS}"
        )
    idx = np.linspace(0, 191, N_POINTS).round().astype(int)
    return np.asarray(full[idx], dtype=np.float64), [int(v) for v in idx]


class _AuditSLM:
    """回放用 SLM 替身：只记录相位编码/显示调用，不驱动硬件。"""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.displayed: list[dict[str, Any]] = []

    def create_phase_from_array(
        self, phase: np.ndarray, max_grayscale: int
    ) -> dict[str, Any]:
        p = np.asarray(phase)
        rec = {
            "shape": list(p.shape),
            "dtype": str(p.dtype),
            "max_grayscale": int(max_grayscale),
            "phase_sha256": hashlib.sha256(
                np.ascontiguousarray(p).tobytes()
            ).hexdigest(),
        }
        self.created.append(rec)
        return rec

    def display_data(
        self, gray: Any, wait_time_s: float = 0.0, memory_number: Any = None
    ) -> None:
        del memory_number
        token = gray if isinstance(gray, dict) else {}
        self.displayed.append(
            {
                "phase_sha256": token.get("phase_sha256"),
                "wait_time_s": float(wait_time_s),
            }
        )


class _ForwardingAuditSLM:
    """实机用 SLM 旁路审计：原样转发给真实 SLM，只记录调用。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.created: list[dict[str, Any]] = []
        self.displayed: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def create_phase_from_array(self, phase: np.ndarray, max_grayscale: int) -> Any:
        p = np.asarray(phase)
        self.created.append(
            {
                "shape": list(p.shape),
                "dtype": str(p.dtype),
                "max_grayscale": int(max_grayscale),
                "phase_sha256": hashlib.sha256(
                    np.ascontiguousarray(p).tobytes()
                ).hexdigest(),
            }
        )
        return self._inner.create_phase_from_array(phase, max_grayscale=max_grayscale)

    def display_data(
        self, gray: Any, wait_time_s: float = 0.0, memory_number: Any = None
    ) -> Any:
        self.displayed.append({"wait_time_s": float(wait_time_s)})
        return self._inner.display_data(
            gray, wait_time_s=wait_time_s, memory_number=memory_number
        )


class _ReplayCam:
    """回放用相机替身：按序吐出同一批真实原始帧，不驱动硬件。"""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._ptr = 0

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        if int(n_sample) != 1 or bool(skip_first):
            raise RuntimeError(
                f"回放读帧约定被破坏：n_sample={n_sample} skip_first={skip_first}"
            )
        if self._ptr >= len(self._frames):
            raise RuntimeError(f"回放帧已耗尽：ptr={self._ptr} / {len(self._frames)}")
        fr = self._frames[self._ptr]
        self._ptr += 1
        return fr

    def consumed(self) -> int:
        return self._ptr

    def remaining(self) -> int:
        return len(self._frames) - self._ptr


class _TeeCam:
    """实机相机旁路：记录每一帧原始读数与摘要，供之后精确回放。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.frames: list[np.ndarray] = []
        self.digests: list[str] = []
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        arr = np.asarray(
            self._inner.get_numpy_image(n_sample=n_sample, skip_first=skip_first)
        )
        self.frames.append(arr.copy())
        self.digests.append(
            hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        )
        self.calls.append({"n_sample": int(n_sample), "skip_first": bool(skip_first)})
        return arr

    def call_summary(self) -> dict[str, Any]:
        return {
            "calls": len(self.calls),
            "n_sample_values": sorted({int(c["n_sample"]) for c in self.calls}),
            "skip_first_values": sorted({bool(c["skip_first"]) for c in self.calls}),
        }


def _compare_capture_results(
    a: dict[str, Any],
    b: dict[str, Any],
    a_dir: Path,
    b_dir: Path,
    label: str,
) -> list[str]:
    diffs: list[str] = []
    if [float(v) for v in a["xs"]] != [float(v) for v in b["xs"]]:
        diffs.append(f"{label}: xs mismatch")
    if len(a["stats"]) != len(b["stats"]):
        diffs.append(f"{label}: stats length {len(a['stats'])} != {len(b['stats'])}")
    for sa, sb in zip(a["stats"], b["stats"]):
        for key in _STAT_KEYS:
            if sa.get(key) != sb.get(key):
                diffs.append(
                    f"{label}: stat[{sa.get('index')}].{key} {sa.get(key)!r} != {sb.get(key)!r}"
                )
    for h in V4.V4_HALVES:
        pa = np.asarray(a["profiles"][str(h)], dtype=np.float64)
        pb = np.asarray(b["profiles"][str(h)], dtype=np.float64)
        if pa.shape != pb.shape or not np.array_equal(pa, pb):
            md = (
                float(np.max(np.abs(pa - pb)))
                if pa.shape == pb.shape and pa.size
                else float("nan")
            )
            diffs.append(f"{label}: profile h{h} mismatch max|d|={md:.6e}")
    if float(a["mean_total"]) != float(b["mean_total"]):
        diffs.append(
            f"{label}: mean_total {float(a['mean_total'])!r} != {float(b['mean_total'])!r}"
        )
    names_a = sorted(p.name for p in a_dir.iterdir() if p.is_file())
    names_b = sorted(p.name for p in b_dir.iterdir() if p.is_file())
    if names_a != names_b:
        diffs.append(f"{label}: output file name sets differ")
    for i in range(len(a["xs"])):
        for name in (f"sweep_x_{i:04d}.npy", f"var_x_{i:04d}.npy"):
            fa = a_dir / name
            fb = b_dir / name
            if not fa.is_file() or not fb.is_file():
                diffs.append(
                    f"{label}: missing {name} (a={fa.is_file()}, b={fb.is_file()})"
                )
                continue
            if fa.read_bytes() != fb.read_bytes():
                diffs.append(f"{label}: {name} bytes differ")
    return diffs


def _audit_check(
    frozen: _AuditSLM, opt: _AuditSLM, live: _ForwardingAuditSLM
) -> tuple[list[str], dict[str, Any]]:
    issues: list[str] = []
    k = FRAMES_PER_POINT
    n = N_POINTS
    fd = [str(r["phase_sha256"]) for r in frozen.created]
    od = [str(r["phase_sha256"]) for r in opt.created]
    ld = [str(r["phase_sha256"]) for r in live.created]
    if len(fd) != n * k:
        issues.append(f"冻结回放相位传输 {len(fd)} 次 != {n}×{k}={n * k}")
    if len(frozen.displayed) != n * k:
        issues.append(f"冻结回放显示调用 {len(frozen.displayed)} 次 != {n * k}")
    if len(od) != n:
        issues.append(f"优化回放相位传输 {len(od)} 次 != {n}")
    if len(opt.displayed) != n:
        issues.append(f"优化回放显示调用 {len(opt.displayed)} 次 != {n}")
    if len(ld) != n:
        issues.append(f"优化活采相位传输 {len(ld)} 次 != {n}")
    if len(live.displayed) != n:
        issues.append(f"优化活采显示调用 {len(live.displayed)} 次 != {n}")
    per_point: list[str] = []
    for i in range(min(n, len(fd) // k)):
        grp = fd[i * k : (i + 1) * k]
        if len(set(grp)) != 1:
            issues.append(f"冻结回放第 {i} 点 64 帧相位摘要不全相同")
        per_point.append(grp[0])
    if per_point != od:
        issues.append("冻结回放逐点相位摘要 != 优化回放逐点相位摘要")
    if ld != od:
        issues.append("优化活采相位摘要 != 优化回放相位摘要")
    scales = sorted(
        {
            int(r["max_grayscale"])
            for r in (*frozen.created, *opt.created, *live.created)
        }
    )
    expected_scale = int(V3W.ENC_SCALE)
    if scales != [expected_scale]:
        issues.append(f"max_grayscale={scales} != [{expected_scale}]")
    waits = sorted(
        {
            float(d["wait_time_s"])
            for d in (*frozen.displayed, *opt.displayed, *live.displayed)
        }
    )
    if waits != [0.0]:
        issues.append(f"display wait_time_s={waits} != [0.0]")
    summary = {
        "frozen_replay": {
            "creates": len(frozen.created),
            "displays": len(frozen.displayed),
            "per_point_phase_sha256": per_point,
        },
        "opt_replay": {
            "creates": len(opt.created),
            "displays": len(opt.displayed),
            "phase_sha256": od,
        },
        "opt_live": {
            "creates": len(live.created),
            "displays": len(live.displayed),
            "phase_sha256": ld,
        },
        "max_grayscale": scales,
        "display_wait_time_s": waits,
    }
    return issues, summary


def _physical_compare(
    frozen_ctrl_res: dict[str, Any],
    frozen_ctrl_dir: Path,
    live_opt_res: dict[str, Any],
    live_opt_dir: Path,
    fo_pos: tuple[float, float],
) -> dict[str, Any]:
    """控制点两次独立活采的统计一致性（非逐位，不作门控判据）。"""
    a_u16 = np.load(frozen_ctrl_dir / "sweep_x_0000.npy")
    b_u16 = np.load(live_opt_dir / f"sweep_x_{CTRL_INDEX:04d}.npy")
    if a_u16.shape != b_u16.shape:
        raise RuntimeError(f"控制点均值帧形状不一致：{a_u16.shape} vs {b_u16.shape}")
    a = a_u16.astype(np.float64) / 16.0
    b = b_u16.astype(np.float64) / 16.0
    av = a.ravel()
    bv = b.ravel()
    ma = float(av.mean())
    mb = float(bv.mean())
    da = av - ma
    db = bv - mb
    denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
    r = float(np.dot(da, db) / denom) if denom > 0 else float("nan")
    diff = b - a
    total_a = float(a.sum())
    total_b = float(b.sum())
    rel_total = (total_b - total_a) / total_a if total_a else float("nan")
    windows: dict[str, Any] = {}
    for h in V4.V4_HALVES:
        ea = float(
            KV3.S2B1._window_energy(a, float(fo_pos[0]), float(fo_pos[1]), int(h))["E"]
        )
        eb = float(
            KV3.S2B1._window_energy(b, float(fo_pos[0]), float(fo_pos[1]), int(h))["E"]
        )
        rel = (eb - ea) / ea if ea else float("nan")
        ratio_rel = float("nan")
        if ea and total_a and total_b:
            ra = ea / total_a
            rb = eb / total_b
            ratio_rel = (rb - ra) / ra
        pf = float(np.asarray(frozen_ctrl_res["profiles"][str(h)], dtype=np.float64)[0])
        po = float(
            np.asarray(live_opt_res["profiles"][str(h)], dtype=np.float64)[CTRL_INDEX]
        )
        prof_rel = (po - pf) / pf if pf else float("nan")
        windows[str(h)] = {
            "E_frozen_ctrl": ea,
            "E_opt_live": eb,
            "rel_diff": float(rel),
            "rel_diff_energy_over_total": float(ratio_rel),
            "profile_frozen_ctrl": pf,
            "profile_opt_live_point": po,
            "profile_rel_diff": float(prof_rel),
        }
    checks = {
        "pearson_r_ge_min": bool(np.isfinite(r) and r >= PHYS_R_MIN),
        "rel_total_le_max": bool(abs(rel_total) <= PHYS_REL_MAX),
        "windows_rel_le_max": bool(
            all(abs(v["rel_diff"]) <= PHYS_REL_MAX for v in windows.values())
        ),
    }
    return {
        "ok": bool(all(checks.values())),
        "criterion": {"pearson_r_min": PHYS_R_MIN, "rel_diff_max": PHYS_REL_MAX},
        "pearson_r_full": r,
        "total_frozen_counts": total_a,
        "total_opt_counts": total_b,
        "rel_total_diff": float(rel_total),
        "mean_abs_diff_counts": float(np.abs(diff).mean()),
        "max_abs_diff_counts": float(np.abs(diff).max()),
        "rms_diff_counts": float(np.sqrt(np.mean(diff * diff))),
        "windows": windows,
        "checks": checks,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="v4 采集循环机上等价性验证（真实设备；不改任何冻结门控）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--out", required=True, help="输出目录：data/debug 下的新空目录")
    p.add_argument(
        "--device-released",
        action="store_true",
        help="用户已明确放行设备时必须显式给出",
    )
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    return p


def run(args: argparse.Namespace) -> int:
    out_root = Path(args.out)
    try:
        _validate_out_root(out_root)
    except ValueError as exc:
        print(f"拒绝：{exc}", file=sys.stderr)
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    log_fp = (out_root / "equivcheck_runtime.log").open(
        "a", encoding="utf-8", buffering=1
    )

    def log(*parts: Any) -> None:
        line = f"[{_iso()}] " + " ".join(str(p) for p in parts)
        print(line, flush=True)
        log_fp.write(line + "\n")

    xs, src_idx = _pick_xs()
    payload: dict[str, Any] = {
        "schema": "pupil-knife-v4-capture-equivcheck-1",
        "started": _iso(),
        "argv": sys.argv[1:],
        "script": {
            "path": Path(__file__).resolve().relative_to(REPO_ROOT).as_posix(),
            "sha256": _sha256_file(Path(__file__).resolve()),
        },
        "constants": {
            "exp_ms": EXP_MS,
            "n_points": N_POINTS,
            "ctrl_index": CTRL_INDEX,
            "frames_per_point": FRAMES_PER_POINT,
            "halves": list(V4.V4_HALVES),
            "sweep_step_px": float(V4.SWEEP_STEP),
            "n_per_axis": int(V4.N_PER_AXIS),
            "flat_peak_range": list(V4.FLAT_PEAK_RANGE),
            "min_shift_cam": float(V4.MIN_SHIFT_CAM),
            "post_acquire_delay_s": float(args.post_acquire_delay_s),
        },
        "xs": [float(v) for v in xs],
        "xs_source_indices": src_idx,
        "xs_source": (
            "V4.sweep_coords('x') 的已采无饱和区间索引 0..191 内 "
            f"np.linspace(0, 191, {N_POINTS}).round()"
        ),
        "physical_criterion": {
            "pearson_r_min": PHYS_R_MIN,
            "rel_diff_max": PHYS_REL_MAX,
            "note": "控制点两次独立活采的统计一致性（软判据，非逐位，不构成冻结门控判据）",
        },
        "stages": {},
        "verdict": {"ok": False, "reasons": ["未完成"]},
        "device_released": {},
    }
    manifest_path = out_root / "equivcheck.json"

    def write_manifest() -> None:
        _write_json(manifest_path, payload)

    write_manifest()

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
    exit_code = 2
    try:
        lock_obj = DeviceLock.default()
        verdict = wait_until_idle(
            float(args.wait_until_idle),
            lock=lock_obj,
            own_paths=[Path(__file__).resolve()],
            slm_number=int(args.slm_number),
            cam_id=int(args.cam_id),
            cam_type=str(args.cam_type),
            exposure_ms=float(EXP_MS),
        )
        if not verdict.ok or verdict.lock is None:
            raise RuntimeError(f"设备未空闲/获取锁失败：{verdict}")
        lock = verdict.lock
        lock_acquired = True
        payload["bench_lock"] = {
            "acquired_utc": _iso(),
            "path": str(getattr(lock, "path", "")),
        }
        write_manifest()
        log(f"设备锁已获取：{getattr(lock, 'path', '')}")
        delay = float(args.post_acquire_delay_s)
        if delay > 0:
            log(f"持锁空等 {delay:.1f} s（SLM 背靠背 open 间隔要求 ≥200 s）")
            time.sleep(delay)
        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=float(EXP_MS),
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
        }
        write_manifest()
        log("设备已打开：CCD/SLM")

        # ---- 参考：平场零级 + x 轴倾斜参考（与冻结 run_device 同口径） ----
        flat_phase = np.zeros((int(KV3.PANEL_H), int(KV3.PANEL_W)), dtype=np.float64)
        flat_frame = V3W.grab_locked_exposure_frame(
            cam, slm, flat_phase, V3W.ENC_SCALE, EXP_MS
        )
        flat_stats = KV3.S1B._frame_stats(flat_frame, KV3.FULL_SCALE)
        KV3.S1B._save_npy(
            out_root / "references" / "flat_start.npy", flat_frame.astype(np.uint16)
        )
        payload["flat"] = {"stats": flat_stats, "file": "references/flat_start.npy"}
        peak = float(flat_stats["peak"])
        sat = int(flat_stats["saturated_px"])
        lo, hi = (float(v) for v in V4.FLAT_PEAK_RANGE)
        if sat != 0 or not (lo <= peak <= hi):
            raise RuntimeError(
                f"平场曝光检查失败：peak={peak} sat={sat} required_peak={V4.FLAT_PEAK_RANGE} sat=0"
            )
        zero_peak = KV3.S2B1._peak_xy(flat_frame)[:2]
        ref_frame = V3W.grab_locked_exposure_frame(
            cam, slm, V3W._tilt_reference_phase(1), V3W.ENC_SCALE, EXP_MS
        )
        KV3.S1B._save_npy(
            out_root / "references" / "tilt_reference_x.npy",
            ref_frame.astype(np.uint16),
        )
        fo = KV3.S2B1._first_order_peak(
            ref_frame, (float(zero_peak[0]), float(zero_peak[1]))
        )
        fo_pos = (float(fo["peak_cam"][0]), float(fo["peak_cam"][1]))
        wrap = 0.5 * float(KV3.EXPECTED_SHIFT_CAM * KV3.PERIOD)
        raw_shift = float(
            np.hypot(
                fo_pos[0] - float(zero_peak[0]),
                fo_pos[1] - float(zero_peak[1]),
            )
        )
        shift = abs(((raw_shift + wrap * 0.5) % wrap) - wrap * 0.5)
        payload["references"] = {
            "flat_start": {
                "file": "references/flat_start.npy",
                **flat_stats,
            },
            "tilt_reference_x": {
                "file": "references/tilt_reference_x.npy",
                "peak_cam": [fo_pos[0], fo_pos[1]],
                "zero_peak_cam": [float(zero_peak[0]), float(zero_peak[1])],
                "shift_cam_wrapped": float(shift),
                "min_shift_cam_frozen": float(V4.MIN_SHIFT_CAM),
            },
        }
        write_manifest()
        log(
            f"平场 peak={peak:.1f} sat={sat}；零级=({zero_peak[0]:.2f},{zero_peak[1]:.2f}) "
            f"fo=({fo_pos[0]:.2f},{fo_pos[1]:.2f}) shift={shift:.2f}"
        )
        if shift < float(V4.MIN_SHIFT_CAM):
            raise RuntimeError(
                f"一级峰位移 {shift:.2f} px < 冻结下限 {V4.MIN_SHIFT_CAM} px"
            )

        # ---- 活采：优化循环 8 点 × 64 帧，逐帧原始读数入 _TeeCam ----
        tee = _TeeCam(cam)
        live_slm_audit = _ForwardingAuditSLM(slm)
        live_opt_dir = out_root / "live_opt"
        log(f"开始优化循环机上实采：xs={payload['xs']}")
        t0 = time.perf_counter()
        live_opt_res = OPT.capture_axis_sweep_v4_optimized(
            axis="x",
            axis_i=1,
            xs=xs,
            cam=tee,
            slm=live_slm_audit,
            exp_ms=EXP_MS,
            fo_pos=fo_pos,
            frames_dir=live_opt_dir,
        )
        live_opt_wall = time.perf_counter() - t0
        expected_frames = N_POINTS * FRAMES_PER_POINT
        if len(tee.frames) != expected_frames:
            raise RuntimeError(f"实采原始帧数 {len(tee.frames)} != {expected_frames}")
        payload["stages"]["live_opt"] = {
            "wall_s": float(live_opt_wall),
            "timing": live_opt_res.get("timing"),
            "frames_collected": len(tee.frames),
            "mean_total": float(live_opt_res["mean_total"]),
            "stats": live_opt_res["stats"],
            "reads": tee.call_summary(),
        }
        write_manifest()
        log(f"优化循环实采完成：{live_opt_wall:.1f} s，原始帧 {len(tee.frames)}")

        # 原始帧落盘（data/debug 下），并记录逐帧/逐点摘要
        raw_dtype = np.asarray(tee.frames[0]).dtype
        raw_shape = tuple(np.asarray(tee.frames[0]).shape)
        if any(
            np.asarray(f).dtype != raw_dtype or tuple(np.asarray(f).shape) != raw_shape
            for f in tee.frames
        ):
            raise RuntimeError("实采原始帧 dtype/shape 不一致")
        raw_dir = out_root / "raw_frames"
        raw_dir.mkdir(parents=True, exist_ok=True)
        per_point_files = []
        for i in range(N_POINTS):
            p = raw_dir / f"raw_x_{i:04d}.npy"
            mm = np.lib.format.open_memmap(
                p,
                mode="w+",
                dtype=raw_dtype,
                shape=(FRAMES_PER_POINT, *raw_shape),
            )
            for k in range(FRAMES_PER_POINT):
                mm[k] = tee.frames[i * FRAMES_PER_POINT + k]
            mm.flush()
            del mm
            per_point_files.append(
                {
                    "index": i,
                    "edge": float(xs[i]),
                    "file": f"raw_frames/raw_x_{i:04d}.npy",
                    "sha256": _sha256_file(p),
                }
            )
        _write_json(
            out_root / "raw_frames_sha256.json",
            {
                "count": len(tee.frames),
                "dtype": str(raw_dtype),
                "shape_per_frame": list(raw_shape),
                "shape_per_point_file": [FRAMES_PER_POINT, *raw_shape],
                "per_point_files": per_point_files,
                "per_frame_sha256": tee.digests,
            },
        )
        payload["stages"]["raw_frames"] = {
            "count": len(tee.frames),
            "dtype": str(raw_dtype),
            "shape_per_frame": list(raw_shape),
            "dir": "raw_frames",
            "digests_file": "raw_frames_sha256.json",
            "reads": tee.call_summary(),
        }
        write_manifest()
        log("原始帧已落盘 raw_frames/ 并写摘要 raw_frames_sha256.json")

        # ---- 物理统计对照：控制点冻结循环活采一次 ----
        ctrl_edge = float(xs[CTRL_INDEX])
        ctrl_slm_audit = _ForwardingAuditSLM(slm)
        live_ctrl_dir = out_root / "live_frozen_ctrl"
        log(f"控制点冻结循环实采：index={CTRL_INDEX} edge={ctrl_edge} ms={EXP_MS}")
        t0 = time.perf_counter()
        live_frozen_ctrl = V4._capture_axis_sweep_v4(
            axis="x",
            axis_i=1,
            xs=np.asarray([ctrl_edge], dtype=np.float64),
            cam=cam,
            slm=ctrl_slm_audit,
            exp_ms=EXP_MS,
            fo_pos=fo_pos,
            frames_dir=live_ctrl_dir,
        )
        live_ctrl_wall = time.perf_counter() - t0
        payload["stages"]["live_frozen_ctrl"] = {
            "edge": ctrl_edge,
            "wall_s": float(live_ctrl_wall),
            "phase_transfers": len(ctrl_slm_audit.created),
            "displays": len(ctrl_slm_audit.displayed),
            "stats": live_frozen_ctrl["stats"],
        }
        write_manifest()
        log(
            f"控制点冻结循环完成：{live_ctrl_wall:.1f} s "
            f"phase_transfers={len(ctrl_slm_audit.created)}"
        )

        # ---- 真实帧精确回放：同一帧流喂冻结与优化两条路径 ----
        frozen_audit = _AuditSLM()
        opt_audit = _AuditSLM()
        frozen_dir = out_root / "replay_frozen"
        opt_replay_dir = out_root / "replay_opt"
        replay_issues: list[str] = []
        orig_sleep = time.sleep
        log("开始原始帧回放：冻结循环 → replay_frozen")
        try:
            time.sleep = lambda _s: None  # type: ignore[assignment]
            rcam = _ReplayCam(list(tee.frames))
            t0 = time.perf_counter()
            frozen_res = V4._capture_axis_sweep_v4(
                axis="x",
                axis_i=1,
                xs=xs,
                cam=rcam,
                slm=frozen_audit,
                exp_ms=EXP_MS,
                fo_pos=fo_pos,
                frames_dir=frozen_dir,
            )
            frozen_replay_wall = time.perf_counter() - t0
            frozen_consumed = rcam.consumed()
            if rcam.remaining() != 0:
                replay_issues.append(
                    f"冻结回放消费 {frozen_consumed}/{expected_frames} 帧"
                )
            log(f"冻结回放完成：{frozen_replay_wall:.1f} s；开始优化回放 → replay_opt")
            ocam = _ReplayCam(list(tee.frames))
            t0 = time.perf_counter()
            opt_res = OPT.capture_axis_sweep_v4_optimized(
                axis="x",
                axis_i=1,
                xs=xs,
                cam=ocam,
                slm=opt_audit,
                exp_ms=EXP_MS,
                fo_pos=fo_pos,
                frames_dir=opt_replay_dir,
            )
            opt_replay_wall = time.perf_counter() - t0
            opt_consumed = ocam.consumed()
            if ocam.remaining() != 0:
                replay_issues.append(
                    f"优化回放消费 {opt_consumed}/{expected_frames} 帧"
                )
        finally:
            time.sleep = orig_sleep

        log("比对回放输出：冻结回放 vs 优化回放、活采优化 vs 回放优化")
        bit_diffs = _compare_capture_results(
            frozen_res,
            opt_res,
            frozen_dir,
            opt_replay_dir,
            "replay_frozen_vs_replay_opt",
        )
        live_diffs = _compare_capture_results(
            live_opt_res,
            opt_res,
            live_opt_dir,
            opt_replay_dir,
            "live_opt_vs_replay_opt",
        )
        audit_issues, audit_summary = _audit_check(
            frozen_audit, opt_audit, live_slm_audit
        )
        if len(ctrl_slm_audit.created) != FRAMES_PER_POINT:
            audit_issues.append(
                f"控制点冻结活采相位传输 {len(ctrl_slm_audit.created)} 次 != {FRAMES_PER_POINT}"
            )
        payload["stages"]["replays"] = {
            "sleep_patched_during_replay": True,
            "sleep_patch_note": (
                "回放期间临时把标准库 time.sleep 置空（V3W.time / OPT.time / "
                "KV3.time 指向同一模块），finally 中恢复原函数"
            ),
            "frozen_replay": {
                "wall_s": float(frozen_replay_wall),
                "frames_consumed": int(frozen_consumed),
                "frames_total": int(expected_frames),
            },
            "opt_replay": {
                "wall_s": float(opt_replay_wall),
                "frames_consumed": int(opt_consumed),
                "frames_total": int(expected_frames),
            },
            "replay_frozen_vs_replay_opt": {
                "bit_exact": not bit_diffs,
                "diffs": bit_diffs,
            },
            "live_opt_vs_replay_opt": {
                "bit_exact": not live_diffs,
                "diffs": live_diffs,
            },
            "audit": audit_summary,
            "audit_issues": audit_issues,
            "replay_issues": replay_issues,
        }
        write_manifest()

        # ---- 物理统计对照（软判据） ----
        log("物理统计对照：控制点冻结活采 vs 优化活采（非逐位）")
        phys = _physical_compare(
            live_frozen_ctrl, live_ctrl_dir, live_opt_res, live_opt_dir, fo_pos
        )
        payload["stages"]["physical_compare"] = phys
        write_manifest()
        log(
            f"物理统计：r={phys['pearson_r_full']:.6f} "
            f"rel_total={phys['rel_total_diff']:+.4%} ok={phys['ok']}"
        )

        reasons: list[str] = []
        if bit_diffs:
            reasons.append(f"回放逐位差异 {len(bit_diffs)} 项")
        if live_diffs:
            reasons.append(f"活采-回放优化差异 {len(live_diffs)} 项")
        if audit_issues:
            reasons.append(f"相位审计问题 {len(audit_issues)} 项")
        if replay_issues:
            reasons.append(f"回放读帧问题 {len(replay_issues)} 项")
        if not phys["ok"]:
            reasons.append("物理统计对照未达标")
        ok = not reasons
        payload["verdict"] = {
            "ok": bool(ok),
            "reasons": reasons,
            "hard_criteria": [
                "回放逐位：均值帧 u16/方差帧 f32 字节全等、_frame_stats 五项全等、三档剖面全等、mean_total、xs、输出文件集一致",
                "相位审计：冻结回放 512 次传输/显示（8 点×64）、优化回放与活采 8 次（逐点 1 次）、逐点摘要一致、max_grayscale 与 wait_time_s 一致",
                "活采优化输出与优化回放逐位一致",
            ],
            "soft_criteria": [
                f"控制点（xs[{CTRL_INDEX}]={ctrl_edge}）两次独立活采：Pearson r ≥ {PHYS_R_MIN}，总能量/三档半窗背景扣除能量相对偏差 ≤ {PHYS_REL_MAX:.0%}"
            ],
        }
        write_manifest()
        exit_code = 0 if ok else 2
        log("VERDICT: " + ("PASS" if ok else "FAIL: " + "; ".join(reasons)))
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        payload.setdefault("errors", []).append({"at": _iso(), "error": msg})
        if "-10002" in msg:
            payload["physical_layer_usb_error"] = (
                "-10002 未找到USB设备：属物理层；本脚本不重试 open，已停手等待人工复位"
            )
            log("检测到 -10002 未找到USB设备：属物理层，不重试 open，立即停手")
        log(f"异常中止：{msg}")
        write_manifest()
        exit_code = 2
    finally:
        slm_closed = True
        if slm is not None:
            try:
                slm.close()
                slm_closed = True
            except Exception as exc:
                slm_closed = False
                log(f"SLM 关闭失败：{exc!r}")
        cam_closed = True
        if cam is not None:
            try:
                cam.close()
                cam_closed = True
            except Exception as exc:
                cam_closed = False
                log(f"CCD 关闭失败：{exc!r}")
        lock_released = True
        if lock is not None:
            try:
                lock.release()
                lock_released = True
            except Exception as exc:
                lock_released = False
                log(f"设备锁释放失败：{exc!r}")
        payload["device_released"] = {
            "finished": _iso(),
            "slm_opened": bool(slm_opened),
            "slm_closed": bool(slm_closed),
            "camera_opened": bool(camera_opened),
            "camera_closed": bool(cam_closed),
            "lock_acquired": bool(lock_acquired),
            "lock_released": bool(lock_released),
        }
        try:
            _write_json(out_root / "device_release.json", payload["device_released"])
            write_manifest()
        finally:
            log_fp.close()
        log(
            f"设备释放：slm_closed={slm_closed} cam_closed={cam_closed} "
            f"lock_released={lock_released}"
        )
    return exit_code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.device_released:
        print(
            "拒绝：--device-released 未给出，用户明确放行前不得占用设备",
            file=sys.stderr,
        )
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
