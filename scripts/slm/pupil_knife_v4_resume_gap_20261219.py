"""v4 刀口复测缺口补采（2026-12-19）：只采缺失段，优化采集循环。

背景
----
2026-12-18 晚的 v4 低曝光重做在写入第 192 点相位时因 SLM 驱动 USB 写错误
``-10032`` 中止，落盘 X 轴 0..191（192 点），Y 轴 0 点。按冻结预注册与用户
2026-12-19 指令，用已通过机上等价性验证的 ``capture_axis_sweep_v4_optimized``
只补采缺失段：

* X 轴：全局索引 192..242（51 点，坐标 1824.0..2224.0 px）
* Y 轴：全局索引 0..242（243 点，坐标 -49.5..1886.5 px）

本模块是独立实验入口（与 ``pupil_knife_v4_replan_device_20261218.py`` 同
模式）：只替换采集循环与采集范围，**不改**任何冻结门控/阈值（G1′–G6′、
V1–V8、§3.1 中止条件）。门控只在旧+新合并后的完整 243+243 序列上统一判定，
本缺口运行不调用 ``evaluate_v4``。

硬约束
------
1. 须 ``--device-released`` 与 ``--playbook-ack``；P1 预检证据推荐曝光须与
   ``--exposure-ms`` 逐位相等，且曝光严格低于冻结 ``0.031 ms``、不低于相机
   下限 ``0.02 ms``。
2. 预注册须已冻结、光路六步探测记录须 ``probe_status=ok``（本次会话重做）。
3. 输出目录必须是 ``data/debug/`` 下的新目录/空目录。
4. ``DeviceLock`` + ``wait_until_idle`` + 持锁空等 ``--post-acquire-delay-s``
   （默认 210 s，不降低 200 s 背靠背硬下限）。
5. 曝光锁定不重设、不 retake；平场或任一帧饱和立即中止；一级峰位移不足
   ``MIN_SHIFT_CAM=150`` 立即中止（§3.1 第 2 条）。
6. 优化采集按传入局部 ``xs`` 的索引命名帧与 stats ``index``；本脚本采集后
   将 X 轴局部索引 i 重映射为全局 i+192（基础帧、h 硬链接、var 帧与 stats
   ``index``），Y 轴偏移为 0。重映射后帧名/索引与冻结全序列一致。
7. 本会话的参考帧、一级峰位、零级泄漏、归一尺度只属于本会话，写入
   ``pupil_knife_v4_profiles.json``（含 ``scope=gap_only``），不得与旧会话混用。
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

SCRIPT_PATH = Path(__file__).resolve()
V4_DEVICE_READY_REL = (
    Path("scripts") / "slm" / "hwverify_pupil_knife_v4_device_ready_20261217.py"
)
OPTIMIZED_REL = (
    Path("scripts") / "slm" / "pupil_knife_v4_capture_optimized_20261219.py"
)
OLD_RUN_REL = (
    Path("data")
    / "debug"
    / "pupil_knife_v4_replan_20261218"
    / "device_20261218T190000Z"
)
PLAYBOOK_REL = (
    Path("libs")
    / "skills"
    / "slm-mil-transfer"
    / "playbooks"
    / "P1-v4-replan-lowexposure-20261218.md"
)
CAMERA_MIN_EXPOSURE_MS = 0.02

# 缺口范围（全局索引，左闭右开）
GAP_X_START = 192
GAP_X_END = 243
GAP_Y_START = 0
GAP_Y_END = 243


def _load(name: str, rel: Path) -> Any:
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KV4 = _load("ke_v4_device_ready_gap", V4_DEVICE_READY_REL)
OPT = _load("ke_v4_capture_optimized_gap", OPTIMIZED_REL)
V3W = KV4.V3W
KV3 = KV4.KV3
V4_HALVES = tuple(int(h) for h in KV4.V4_HALVES)


def _iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@contextlib.contextmanager
def _override_exposure(exposure_ms: float):
    """临时替换冻结模块的 EXPOSURE_MS 常量（仅覆盖函数体内名字查找）。"""
    original = KV4.EXPOSURE_MS
    if abs(float(original) - float(exposure_ms)) < 1e-12:
        raise RuntimeError("实验曝光不得等于冻结曝光（0.031 ms）")
    KV4.EXPOSURE_MS = float(exposure_ms)
    try:
        yield
    finally:
        KV4.EXPOSURE_MS = original


def _load_p1_probe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"拒绝：P1 预检证据不存在：{path}")
    probe = json.loads(path.read_text(encoding="utf-8"))
    if probe.get("schema") != "pupil-knife-v4-probe-exposure-1":
        raise SystemExit(f"拒绝：P1 预检证据 schema 不符：{probe.get('schema')!r}")
    picked = probe.get("verdict", {}).get("recommand_exposure_ms")
    if picked is None:
        raise SystemExit(
            "拒绝：P1 预检未给出推荐曝光（verdict.recommand_exposure_ms 为空）；"
            "不得在本实验模式下自行选曝光"
        )
    probe["_source_path"] = str(path)
    return probe


def _gap_coords() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (full_x, full_y, gap_x_xs, gap_y_xs) 与全局索引范围校验。"""
    full_x = np.asarray(KV4.sweep_coords("x"), dtype=np.float64)
    full_y = np.asarray(KV4.sweep_coords("y"), dtype=np.float64)
    if full_x.shape != (KV4.N_PER_AXIS,) or full_y.shape != (KV4.N_PER_AXIS,):
        raise RuntimeError(f"冻结扫描长度异常：x={full_x.shape} y={full_y.shape}")
    gx = np.arange(GAP_X_START, GAP_X_END, dtype=int)
    gy = np.arange(GAP_Y_START, GAP_Y_END, dtype=int)
    return full_x, full_y, full_x[gx], full_y[gy]


def _validate_resume_old_run(old_run: Path) -> dict[str, Any]:
    """校验旧段目录确实只有 X 0..191，缺失段与缺口定义一致。"""
    frames_dir = old_run / "frames"
    manifest_path = old_run / "manifest.json"
    if not old_run.is_dir():
        raise RuntimeError(f"旧段目录不存在：{old_run}")
    if not manifest_path.is_file():
        raise RuntimeError(f"旧段 manifest 不存在：{manifest_path}")
    missing_x = [
        g for g in range(0, GAP_X_START) if not (frames_dir / f"sweep_x_{g:04d}.npy").is_file()
    ]
    if missing_x:
        raise RuntimeError(f"旧段 X 0..{GAP_X_START - 1} 帧不完整，缺 {len(missing_x)} 个：{missing_x[:5]}")
    present_gap_x = [
        g for g in range(GAP_X_START, GAP_X_END) if (frames_dir / f"sweep_x_{g:04d}.npy").is_file()
    ]
    if present_gap_x:
        raise RuntimeError(f"旧段已存在缺口 X 帧，拒绝重复采集：{present_gap_x[:5]}")
    present_y = [
        g for g in range(0, KV4.N_PER_AXIS) if (frames_dir / f"sweep_y_{g:04d}.npy").is_file()
    ]
    if present_y:
        raise RuntimeError(f"旧段已存在 Y 帧，缺口定义不符：{present_y[:5]}")
    return {
        "path": old_run.resolve().relative_to(REPO_ROOT).as_posix(),
        "manifest_sha256": KV4._sha256_file(manifest_path),
        "old_x_frames": int(GAP_X_START),
        "old_y_frames": 0,
        "old_x_range": [0, GAP_X_START - 1],
        "missing_x_range": [GAP_X_START, GAP_X_END - 1],
        "missing_y_range": [GAP_Y_START, GAP_Y_END - 1],
    }


def _remap_axis_frames(
    frames_dir: Path, axis: str, offset: int, local_count: int
) -> dict[str, Any]:
    """把优化采集的局部索引帧名重命名为全局索引（基础帧、h 硬链接、var 帧）。"""
    if offset == 0:
        return {"offset": 0, "local_count": int(local_count), "renamed": 0}
    renamed = 0
    for i in range(int(local_count)):
        g = i + int(offset)
        pairs = [(f"sweep_{axis}_{i:04d}.npy", f"sweep_{axis}_{g:04d}.npy")]
        for h in V4_HALVES:
            pairs.append(
                (f"sweep_{axis}_h{h}_{i:04d}.npy", f"sweep_{axis}_h{h}_{g:04d}.npy")
            )
        pairs.append((f"var_{axis}_{i:04d}.npy", f"var_{axis}_{g:04d}.npy"))
        for src_name, dst_name in pairs:
            src = frames_dir / src_name
            dst = frames_dir / dst_name
            if not src.exists():
                continue
            if dst.exists():
                raise RuntimeError(f"全局索引帧已存在，拒绝覆盖：{dst}")
            src.rename(dst)
            renamed += 1
    return {
        "offset": int(offset),
        "local_count": int(local_count),
        "renamed": int(renamed),
    }


def _rewrite_stats_indices(
    stats: list[dict[str, Any]], global_indices: np.ndarray
) -> list[dict[str, Any]]:
    if len(stats) != len(global_indices):
        raise RuntimeError(
            f"stats 长度 {len(stats)} 与全局索引长度 {len(global_indices)} 不一致"
        )
    out: list[dict[str, Any]] = []
    for j, st in enumerate(stats):
        item = dict(st)
        item["index"] = int(global_indices[j])
        out.append(item)
    return out


def run_selfcheck() -> int:
    """离线自检：缺口坐标/索引映射/帧重命名（不导入或打开任何设备）。"""
    full_x, full_y, gap_x_xs, gap_y_xs = _gap_coords()
    assert gap_x_xs.shape == (GAP_X_END - GAP_X_START,), gap_x_xs.shape
    assert gap_y_xs.shape == (GAP_Y_END - GAP_Y_START,), gap_y_xs.shape
    assert float(gap_x_xs[0]) == float(full_x[GAP_X_START])
    assert float(gap_x_xs[-1]) == float(full_x[GAP_X_END - 1])
    assert float(gap_y_xs[0]) == float(full_y[GAP_Y_START])
    assert float(gap_y_xs[-1]) == float(full_y[GAP_Y_END - 1])
    assert GAP_X_END - GAP_X_START == 51
    assert GAP_Y_END - GAP_Y_START == 243

    tmp = Path(tempfile.mkdtemp(prefix="v4_gap_selfcheck_"))
    try:
        frames_dir = tmp / "frames"
        frames_dir.mkdir(parents=True)
        for i in range(3):
            base = frames_dir / f"sweep_x_{i:04d}.npy"
            base.write_bytes(b"x")
            for h in V4_HALVES:
                (frames_dir / f"sweep_x_h{h}_{i:04d}.npy").write_bytes(b"x")
            (frames_dir / f"var_x_{i:04d}.npy").write_bytes(b"v")
        info = _remap_axis_frames(frames_dir, "x", GAP_X_START, 3)
        assert info["renamed"] == 3 * (1 + len(V4_HALVES) + 1), info
        for i in range(3):
            g = i + GAP_X_START
            assert (frames_dir / f"sweep_x_{g:04d}.npy").is_file()
            assert (frames_dir / f"var_x_{g:04d}.npy").is_file()
            for h in V4_HALVES:
                assert (frames_dir / f"sweep_x_h{h}_{g:04d}.npy").is_file()
            assert not (frames_dir / f"sweep_x_{i:04d}.npy").exists()
        stats = _rewrite_stats_indices(
            [{"index": i} for i in range(3)], np.arange(GAP_X_START, GAP_X_START + 3)
        )
        assert [s["index"] for s in stats] == [GAP_X_START, GAP_X_START + 1, GAP_X_START + 2]
        # Y 轴偏移 0 不改名
        for i in range(2):
            (frames_dir / f"sweep_y_{i:04d}.npy").write_bytes(b"y")
        info_y = _remap_axis_frames(frames_dir, "y", 0, 2)
        assert info_y["renamed"] == 0
        assert (frames_dir / "sweep_y_0000.npy").is_file()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(
        "selfcheck PASS: "
        f"gap_x={GAP_X_END - GAP_X_START} pts [{float(gap_x_xs[0])}..{float(gap_x_xs[-1])}], "
        f"gap_y={GAP_Y_END - GAP_Y_START} pts [{float(gap_y_xs[0])}..{float(gap_y_xs[-1])}], "
        "x 局部索引 +192 重映射与 stats index 改写通过"
    )
    return 0


def run_gap(args: argparse.Namespace) -> int:
    if not args.device_released:
        print("拒绝：--device-released 未给出，用户书面放行前不得进入设备模式", file=sys.stderr)
        return 2
    if not args.playbook_ack:
        print("拒绝：必须 --playbook-ack 确认已读 P1 playbook", file=sys.stderr)
        return 2
    playbook = REPO_ROOT / PLAYBOOK_REL
    if not playbook.is_file():
        print(f"拒绝：playbook 不存在：{PLAYBOOK_REL.as_posix()}", file=sys.stderr)
        return 2

    frozen_exposure_ms = float(KV4.EXPOSURE_MS)
    probe = _load_p1_probe(Path(args.p1_probe))
    picked = float(probe["verdict"]["recommand_exposure_ms"])
    exp = float(args.exposure_ms)
    if abs(exp - picked) > 1e-12:
        print(
            f"拒绝：--exposure-ms={exp} 与 P1 预检选定值 {picked} 不一致；"
            "本实验模式下不得自行选曝光",
            file=sys.stderr,
        )
        return 2
    if not (CAMERA_MIN_EXPOSURE_MS <= exp < frozen_exposure_ms):
        print(
            f"拒绝：实验曝光必须在 [{CAMERA_MIN_EXPOSURE_MS}, {frozen_exposure_ms}) ms 内，收到 {exp}",
            file=sys.stderr,
        )
        return 2

    out_root = Path(args.out)
    try:
        KV4._validate_out_root(out_root)
    except ValueError as exc:
        print(f"拒绝：{exc}", file=sys.stderr)
        return 2

    frozen = KV4.check_prereg_frozen()
    if not frozen["ok"]:
        print(f"拒绝采集：预注册未冻结：{frozen.get('reason')}", file=sys.stderr)
        return 2

    record_paths = [Path(p) for p in (args.optical_path_record or [])]
    if not record_paths:
        print(
            "拒绝采集：缺少 --optical-path-record（§3.1 第 2 条要求本次会话重做光路六步探测）",
            file=sys.stderr,
        )
        return 2
    optical_gate = KV4.check_optical_path_gate(record_paths)
    if not optical_gate["ok"]:
        print(f"拒绝采集：光路六步探测未通过：{optical_gate['failed']}", file=sys.stderr)
        return 2

    old_run = Path(args.resume_old_run)
    if not old_run.is_absolute():
        old_run = REPO_ROOT / old_run
    try:
        old_info = _validate_resume_old_run(old_run.resolve())
    except Exception as exc:
        print(f"拒绝采集：旧段校验失败：{exc}", file=sys.stderr)
        return 2

    full_x, full_y, gap_x_xs, gap_y_xs = _gap_coords()
    gap_x_idx = np.arange(GAP_X_START, GAP_X_END, dtype=int)
    gap_y_idx = np.arange(GAP_Y_START, GAP_Y_END, dtype=int)

    out_root.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(out_root / "pupil_knife_v4_resume_gap_run.log", level="INFO", enqueue=False)

    with _override_exposure(exp):
        config = KV4.design_snapshot()  # 记录实验曝光，退出后冻结常量原样恢复
    config["schema"] = "hwverify-pupil-knife-v4-gap/config-1"
    config["argv"] = sys.argv[1:]
    config["script_sha256"] = KV4._sha256_file(SCRIPT_PATH)
    config["created"] = _iso()
    config["gap"] = {
        "x_global_indices": [GAP_X_START, GAP_X_END - 1],
        "x_n_points": int(len(gap_x_xs)),
        "x_xs": [float(v) for v in gap_x_xs],
        "y_global_indices": [GAP_Y_START, GAP_Y_END - 1],
        "y_n_points": int(len(gap_y_xs)),
        "y_xs": [float(v) for v in gap_y_xs],
        "resume_old_run": old_info,
        "capture_impl": "capture_axis_sweep_v4_optimized",
        "capture_impl_sha256": KV4._sha256_file(REPO_ROOT / OPTIMIZED_REL),
        "gates_judged": False,
    }
    config["experiment"] = {
        "kind": "v4_resume_gap_optimized_capture",
        "prereg_exposure_ms_frozen": frozen_exposure_ms,
        "experiment_exposure_ms": exp,
        "criteria_source": "frozen_wrapper_unchanged",
        "p1_probe": {
            "path": str(Path(args.p1_probe)),
            "sha256": KV4._sha256_file(Path(args.p1_probe)),
            "recommand_exposure_ms": picked,
        },
        "equivalence_check": "data/debug/pupil_knife_v4_equivcheck_20261219T060856Z (PASS)",
        "gates_judged": False,
        "note": (
            "缺口补采（X 192–242、Y 0–242）不判 G1′–G6′/V1–V8；"
            "判据只在旧+新合并后的完整 243+243 序列上统一判定"
        ),
    }
    config_path = out_root / "config.json"
    _write_json(config_path, config)
    config_sha = KV4._sha256_file(config_path)

    payload: dict[str, Any] = {
        "schema": "hwverify-pupil-knife-v4-gap/device-1",
        "started": _iso(),
        "argv": sys.argv[1:],
        "config": {"file": "config.json", "sha256": config_sha},
        "prereg": frozen,
        "optical_path_gate": optical_gate,
        "devices": {"single_santec_open": False},
        "method": {
            "pattern": "half_plane_tilt_kink_v4",
            "half_widths": list(V4_HALVES),
            "frames_per_point": KV4.FRAMES_PER_POINT,
            "sweep_x": [float(full_x[0]), float(full_x[-1]), float(KV4.SWEEP_STEP)],
            "sweep_y": [float(full_y[0]), float(full_y[-1]), float(KV4.SWEEP_STEP)],
            "exposure_us": exp * 1000.0,
            "zero_leak_subtracted": False,
            "gap_x_global_indices": [GAP_X_START, GAP_X_END - 1],
            "gap_y_global_indices": [GAP_Y_START, GAP_Y_END - 1],
            "gap_x_n_points": int(len(gap_x_xs)),
            "gap_y_n_points": int(len(gap_y_xs)),
            "gates_judged": False,
        },
        "gap": old_info,
        "experiment": config["experiment"],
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
            own_paths=[SCRIPT_PATH],
            slm_number=int(args.slm_number),
            cam_id=int(args.cam_id),
            cam_type=str(args.cam_type),
            exposure_ms=exp,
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
        if float(args.post_acquire_delay_s) > 0:
            time.sleep(float(args.post_acquire_delay_s))
        cam = create_camera(
            str(args.cam_type),
            int(args.cam_id),
            exposure_time_ms=exp,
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
            cam, slm, flat_phase, V3W.ENC_SCALE, exp
        )
        flat_stats = KV3.S1B._frame_stats(flat_frame, KV3.FULL_SCALE)
        peak = float(flat_stats["peak"])
        sat = int(flat_stats["saturated_px"])
        if sat != 0 or not (KV4.FLAT_PEAK_RANGE[0] <= peak <= KV4.FLAT_PEAK_RANGE[1]):
            raise RuntimeError(
                f"平场曝光冻结检查失败：peak={peak} sat={sat} "
                f"required_peak={KV4.FLAT_PEAK_RANGE} sat=0"
            )
        KV3.S1B._save_npy(
            out_root / "references" / "flat_start.npy", flat_frame.astype(np.uint16)
        )
        payload["references"] = {
            "flat_start": {"frame": "references/flat_start.npy", **flat_stats}
        }
        payload["exposure"] = {
            "requested_ms": exp,
            "final_ms": exp,
            "final_us": exp * 1000.0,
            "scan_exposure_locked": True,
            "retake_policy": "forbidden_single_read_hard_stop_on_saturation",
            "target_peak": float(KV3.S2B1.FLAT_TARGET_PEAK),
            "ok_range": [float(KV3.S2B1.FLAT_OK_LO), float(KV3.S2B1.FLAT_OK_HI)],
            "saturated_px_final": sat,
        }
        write_manifest()
        logger.info("平场检查通过：exposure={}ms peak={:.0f} sat=0", exp, peak)

        zero_peak = KV3.S2B1._peak_xy(flat_frame)[:2]
        fo_positions: dict[str, tuple[float, float]] = {}
        fo_shifts: dict[str, float] = {}
        for axis_i, ax, refkey in (
            (1, "x", "tilt_reference_x"),
            (0, "y", "tilt_reference_y"),
        ):
            ref_frame = V3W.grab_locked_exposure_frame(
                cam, slm, V3W._tilt_reference_phase(axis_i), V3W.ENC_SCALE, exp
            )
            KV3.S1B._save_npy(
                out_root / "references" / f"{refkey}.npy", ref_frame.astype(np.uint16)
            )
            fo = KV3.S2B1._first_order_peak(
                ref_frame, (float(zero_peak[0]), float(zero_peak[1]))
            )
            fo_positions[ax] = (float(fo["peak_cam"][0]), float(fo["peak_cam"][1]))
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
                "first_order_peak_cam": [
                    float(fo["peak_cam"][0]),
                    float(fo["peak_cam"][1]),
                ],
                "shift_from_zero_cam_raw": raw_shift,
                "shift_from_zero_cam_wrapped": shift,
                "min_shift_cam": KV4.MIN_SHIFT_CAM,
                "shift_ok": bool(shift >= KV4.MIN_SHIFT_CAM),
            }
            write_manifest()
        if not all(v >= KV4.MIN_SHIFT_CAM for v in fo_shifts.values()):
            raise RuntimeError(
                "一级峰位移不足冻结下限（§3.1 第 2 条）："
                f"{dict(fo_shifts)} min_shift_cam={KV4.MIN_SHIFT_CAM}；"
                "SLM 可能未在调制或光路改变"
            )
        raw_leak = V3W.raw_zero_leak(flat_frame, fo_positions, V4_HALVES)

        frames_dir = out_root / "frames"
        phase_cache: dict[tuple[int, float], np.ndarray] = {}
        logger.info(
            "开始缺口采集：X 全局索引 {}-{}（{} 点），Y 全局索引 {}-{}（{} 点），"
            "每点 {} 帧，曝光 {} ms（优化采集：逐点单次传输/dwell）",
            GAP_X_START, GAP_X_END - 1, len(gap_x_xs),
            GAP_Y_START, GAP_Y_END - 1, len(gap_y_xs),
            KV4.FRAMES_PER_POINT, exp,
        )
        t0 = time.perf_counter()
        cap_x_local = OPT.capture_axis_sweep_v4_optimized(
            axis="x",
            axis_i=1,
            xs=gap_x_xs,
            cam=cam,
            slm=slm,
            exp_ms=exp,
            fo_pos=fo_positions["x"],
            frames_dir=frames_dir,
            phase_cache=phase_cache,
        )
        remap_x = _remap_axis_frames(frames_dir, "x", GAP_X_START, len(gap_x_xs))
        cap_x = dict(cap_x_local)
        cap_x["stats"] = _rewrite_stats_indices(cap_x_local["stats"], gap_x_idx)
        payload["gap_remap"] = {"x": remap_x}
        payload["capture_progress"] = {
            "x_done": True,
            "x_seconds": float(time.perf_counter() - t0),
        }
        write_manifest()
        logger.info(
            "X 缺口采集完成：{} 点，用时 {:.1f} s，帧重映射 {} 个文件",
            len(gap_x_xs), float(time.perf_counter() - t0), remap_x["renamed"],
        )

        t1 = time.perf_counter()
        cap_y_local = OPT.capture_axis_sweep_v4_optimized(
            axis="y",
            axis_i=0,
            xs=gap_y_xs,
            cam=cam,
            slm=slm,
            exp_ms=exp,
            fo_pos=fo_positions["y"],
            frames_dir=frames_dir,
            phase_cache=phase_cache,
        )
        remap_y = _remap_axis_frames(frames_dir, "y", 0, len(gap_y_xs))
        cap_y = dict(cap_y_local)
        cap_y["stats"] = _rewrite_stats_indices(cap_y_local["stats"], gap_y_idx)
        payload["gap_remap"]["y"] = remap_y
        payload["capture_progress"].update(
            {"y_done": True, "y_seconds": float(time.perf_counter() - t1)}
        )
        write_manifest()
        logger.info(
            "Y 缺口采集完成：{} 点，用时 {:.1f} s",
            len(gap_y_xs), float(time.perf_counter() - t1),
        )

        leak_norm = V3W.normalize_zero_leak(
            raw_leak,
            {"x": cap_x["mean_total"], "y": cap_y["mean_total"]},
            V4_HALVES,
        )
        prof_x: dict[str, list[float]] = {}
        prof_y: dict[str, list[float]] = {}
        prof_x_raw: dict[str, list[float]] = {}
        prof_y_raw: dict[str, list[float]] = {}
        for h in V4_HALVES:
            E_x = V3W.subtract_zero_leak(
                np.asarray(cap_x["profiles"][str(h)]),
                float(leak_norm["axes"]["x"][str(h)]["leak_norm"]),
            )
            E_y = V3W.subtract_zero_leak(
                np.asarray(cap_y["profiles"][str(h)]),
                float(leak_norm["axes"]["y"][str(h)]["leak_norm"]),
            )
            prof_x[str(h)] = [float(v) for v in E_x]
            prof_y[str(h)] = [float(v) for v in E_y]
            prof_x_raw[str(h)] = [float(v) for v in cap_x["profiles"][str(h)]]
            prof_y_raw[str(h)] = [float(v) for v in cap_y["profiles"][str(h)]]

        payload["zero_leak_subtracted"] = True
        payload["zero_leak"] = leak_norm
        payload["raw_zero_leak"] = raw_leak
        payload["mean_total"] = {
            "x": float(cap_x["mean_total"]),
            "y": float(cap_y["mean_total"]),
        }
        payload["profiles_file"] = "pupil_knife_v4_profiles.json"
        payload["criteria_judged"] = False
        payload["result_file"] = None
        payload["verdict"] = None
        payload["passed"] = None
        _write_json(
            out_root / "pupil_knife_v4_profiles.json",
            {
                "schema": "hwverify-pupil-knife-v4-gap/profiles-1",
                "scope": "gap_only",
                "run_dir": str(out_root),
                "capture_impl": "capture_axis_sweep_v4_optimized",
                "halves": list(V4_HALVES),
                "gap_x_global_indices": [GAP_X_START, GAP_X_END - 1],
                "gap_y_global_indices": [GAP_Y_START, GAP_Y_END - 1],
                "x_xs": [float(v) for v in cap_x["xs"]],
                "y_xs": [float(v) for v in cap_y["xs"]],
                "x_profiles": prof_x,
                "y_profiles": prof_y,
                "x_profiles_raw": prof_x_raw,
                "y_profiles_raw": prof_y_raw,
                "zero_leak": leak_norm,
                "raw_zero_leak": raw_leak,
                "mean_total": payload["mean_total"],
                "stats_x": cap_x["stats"],
                "stats_y": cap_y["stats"],
                "timing": {"x": cap_x.get("timing"), "y": cap_y.get("timing")},
                "criteria_judged": False,
                "note": (
                    "缺口段（X 192–242、Y 0–242）单独会话的剖面、零级泄漏与归一尺度；"
                    "不得单独用于冻结门判定，须与旧段各自口径合并后在完整 243+243 "
                    "序列上统一判定"
                ),
            },
        )
        payload["finished"] = _iso()
        write_manifest()
        logger.info("缺口采集全部完成，未判 G1′–G6′/V1–V8（仅存数据）")
        return 0
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        try:
            write_manifest()
        except Exception:
            pass
        logger.error("v4 缺口采集失败：{}", exc)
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--device-released", action="store_true", help="确认用户已手动放行设备")
    p.add_argument("--playbook-ack", action="store_true", help="确认已读 P1 playbook")
    p.add_argument("--p1-probe", required=False, default="", help="P1 预检证据 probe_exposure_plan.json")
    p.add_argument("--exposure-ms", type=float, default=0.025, help="实验曝光（须等于 P1 推荐值）")
    p.add_argument("--out", required=False, default="", help="输出目录（data/debug 下新目录）")
    p.add_argument("--resume-old-run", default=str(OLD_RUN_REL), help="旧段采集目录（校验缺口定义）")
    p.add_argument("--slm-number", type=int, default=1)
    p.add_argument("--cam-type", default="daheng")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--wait-until-idle", type=float, default=900.0)
    p.add_argument("--post-acquire-delay-s", type=float, default=210.0)
    p.add_argument(
        "--optical-path-record",
        action="append",
        default=[],
        help="本次会话的 optical_path_record.json（须 probe_status=ok）",
    )
    p.add_argument("--selfcheck", action="store_true", help="离线自检缺口映射，不碰设备")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selfcheck:
        return run_selfcheck()
    if not args.device_released:
        print(
            "拒绝：本脚本为设备入口；须 --device-released --playbook-ack 并提供 "
            "--p1-probe/--out/--optical-path-record；离线自检用 --selfcheck",
            file=sys.stderr,
        )
        return 2
    if not args.p1_probe or not args.out:
        print("拒绝：必须提供 --p1-probe 与 --out", file=sys.stderr)
        return 2
    return run_gap(args)


if __name__ == "__main__":
    raise SystemExit(main())
