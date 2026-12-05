"""定位远场 0 级中心 (SLM#1 @1064nm + Daheng CCD 全帧).

默认**只打印实验前检查清单**, 不打开任何设备; 只有显式 ``--execute`` 才
连接 SLM/相机、写平场灰度 0、快速连拍 3 帧并落盘 ``zero_center.json``.

判定口径
--------
每帧取全局 ``argmax`` 得到 ``(row, col)``; 三帧两两欧氏距离必须 ``<= 20 px``
(纯函数 :func:`centers_consistent`, 可离线单测). 不满足时保存原始帧与带
``consistent=false`` 的 JSON 供排查, 并抛 :class:`RuntimeError` —— 绝不悄悄
接受一个漂移的 0 级中心.

本脚本**不自带设备实现**: SLM/相机/SlotRotator/台面锁/图案/饱和判据全部复用
:mod:`ao_shaping.tools.slm.phase_speed.measure` 的同名入口.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_OUT_DIR = Path("data/slm/zero_center")
DEFAULT_EXPOSURE_MS = 0.05
DEFAULT_MAX_DISTANCE_PX = 20.0
DEFAULT_N_FRAMES = 3
DEFAULT_GRAY = 0

CHECKLIST = """0 级中心定位实验前检查清单 (本脚本默认不碰设备):
  1) SLM#1 (1064nm) 已连、处于内部内存模式 (video_mode=0), 台面无其他人占用;
  2) Daheng CCD 在线、全帧 (不设 ROI), 远场 2f 光路已对准且激光已开;
  3) 曝光用短档 (默认 0.05 ms) 避免 0 级削顶, 环境杂散光尽量低;
  4) 连拍 3 帧, 逐帧 argmax (row,col), 两两距离须 <= 20 px 才接受;
  5) 产物: <out-dir>/zero_center.json + zero_center_frames.npz;
  6) 确认无误后加 --execute 才真正开设备.
"""


def per_frame_centers(frames: Sequence[np.ndarray]) -> list[tuple[int, int]]:
    """逐帧取全局最亮像素, 返回 ``(row, col)`` 列表 (0 级候选中心)."""
    centers: list[tuple[int, int]] = []
    for frame in frames:
        arr = np.asarray(frame)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError(f"frame must be a non-empty 2-D array, got shape {arr.shape}")
        row, col = (int(v) for v in np.unravel_index(int(np.argmax(arr)), arr.shape))
        centers.append((row, col))
    return centers


def centers_consistent(
    centers: Sequence[tuple[int, int]],
    max_distance_px: float = DEFAULT_MAX_DISTANCE_PX,
) -> bool:
    """所有中心两两欧氏距离 <= ``max_distance_px`` 才判为一致."""
    if len(centers) < 2:
        return False
    limit = float(max_distance_px)
    for (r1, c1), (r2, c2) in combinations(centers, 2):
        dist = float(np.hypot(r1 - r2, c1 - c2))
        if dist > limit:
            return False
    return True


def consensus_center(centers: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """取逐帧中心的行/列中位数作为共识中心 (奇数帧时即中间那帧)."""
    if not centers:
        raise ValueError("centers must be non-empty")
    rows = [float(c[0]) for c in centers]
    cols = [float(c[1]) for c in centers]
    return (int(round(float(np.median(rows)))), int(round(float(np.median(cols)))))


def _open_and_capture(
    *,
    config: Any,
    slm_factory: Callable[[Any], Any],
    camera_factory: Callable[[Any], Any],
    lock_factory: Callable[[], Any] | None,
    injected: bool,
    settle_s: float,
) -> tuple[Any, Any, Any, Any, list[np.ndarray]]:
    """拿锁 + 开设备 + 写平场 + 连拍; 返回 (exit_stack, slm, cam, exposure, frames).

    调用方负责在 ``finally`` 里 ``exit_stack.close()`` (关闭 SLM/相机 + 释放锁).
    """
    from ao_shaping.tools.slm.phase_speed import measure as psm
    from ao_shaping.drivers.slm.santec import SlotRotator

    stack = ExitStack()
    try:
        stack.enter_context(
            psm._bench_lock_context(lock_factory=lock_factory, injected=injected)
        )
        slm = stack.enter_context(slm_factory(config))
        cam = stack.enter_context(camera_factory(config))

        height, width = int(slm.Panel_Res[1]), int(slm.Panel_Res[0])
        pattern = psm.build_pattern("flat", (height, width), int(config.gray_a), 0.0)
        rotator = SlotRotator(slm, psm._SLOT_MIN, psm._SLOT_MAX)
        psm.write_pattern(slm, rotator, pattern, settle_s)

        frames: list[np.ndarray] = []
        for _ in range(max(1, int(config.n_frames))):
            frames.append(np.asarray(cam.get_numpy_image(1, skip_first=False)).copy())

        exposure = psm._call_exposure(cam)
        return stack, slm, cam, exposure, frames
    except BaseException:
        stack.close()
        raise


def locate_zero_center(
    *,
    out_dir: Path,
    exposure_ms: float = DEFAULT_EXPOSURE_MS,
    max_distance_px: float = DEFAULT_MAX_DISTANCE_PX,
    n_frames: int = DEFAULT_N_FRAMES,
    gray: int = DEFAULT_GRAY,
    slm_number: int = 1,
    wavelength_nm: int = 1064,
    cam_type: str = "daheng",
    cam_id: int = 0,
    settle_s: float = 0.5,
    slm_factory: Callable[[Any], Any] | None = None,
    camera_factory: Callable[[Any], Any] | None = None,
    lock_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """执行 0 级定位并落盘; 注入工厂时用于离线单测."""
    from ao_shaping.tools.slm.phase_speed import measure as psm
    from ao_shaping.tools.slm.phase_speed.__main__ import SpeedConfig

    config = SpeedConfig(
        out_dir=Path(out_dir),
        slm_number=int(slm_number),
        wavelength_nm=int(wavelength_nm),
        cam_type=cam_type,
        cam_id=int(cam_id),
        exposure_ms=float(exposure_ms),
        gray_a=int(gray),
        gray_b=int(gray),
        n_frames=max(1, int(n_frames)),
    )

    injected = slm_factory is not None or camera_factory is not None
    make_slm = slm_factory or (lambda cfg: psm._open_slm(cfg))
    make_cam = camera_factory or (lambda cfg: psm._open_camera(cfg))

    stack: ExitStack | None = None
    try:
        stack, _slm, cam, exposure, frames = _open_and_capture(
            config=config,
            slm_factory=make_slm,
            camera_factory=make_cam,
            lock_factory=lock_factory,
            injected=injected,
            settle_s=settle_s,
        )
        full_scale_value = psm.full_scale(frames[-1], cam)
        saturated = [i for i, frame in enumerate(frames) if psm.is_saturated(frame, cam)]
        centers = per_frame_centers(frames)
        consistent = centers_consistent(centers, max_distance_px)
        row, col = consensus_center(centers)

        payload: dict[str, Any] = {
            "instrument": "zero-order center locator (SLM#1 @1064nm + Daheng CCD)",
            "row_col": [row, col],
            "col_row": [col, row],
            "per_frame": [[r, c] for r, c in centers],
            "full_scale": float(full_scale_value),
            "saturated": saturated,
            "exposure_ms": exposure if exposure is not None else float(exposure_ms),
            "consistent": consistent,
            "max_distance_px": float(max_distance_px),
            "n_frames": len(frames),
            "frame_shape": list(frames[0].shape),
        }

        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "zero_center.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        np.savez_compressed(dest / "zero_center_frames.npz", frames=np.stack(frames))

        if not consistent:
            raise RuntimeError(
                f"逐帧 0 级中心不一致 (两两距离 > {max_distance_px} px): {centers}; "
                f"原始帧与诊断 JSON 已保存到 {dest}, 请检查光路/曝光后重测"
            )
        return payload
    finally:
        if stack is not None:
            stack.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="定位远场 0 级中心; 默认只打印检查清单, --execute 才开设备.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--execute", action="store_true", help="真正打开 SLM/相机并采集 (默认仅打印清单)"
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="产物目录")
    parser.add_argument(
        "--exposure-ms", type=float, default=DEFAULT_EXPOSURE_MS, help="全帧曝光 ms"
    )
    parser.add_argument(
        "--max-distance-px",
        type=float,
        default=DEFAULT_MAX_DISTANCE_PX,
        help="允许的逐帧中心两两最大距离 px",
    )
    parser.add_argument("--n-frames", type=int, default=DEFAULT_N_FRAMES, help="连拍帧数")
    parser.add_argument("--gray", type=int, default=DEFAULT_GRAY, help="平场灰度")
    parser.add_argument("--slm-number", type=int, default=1, help="SLM 设备编号")
    parser.add_argument("--wavelength-nm", type=int, default=1064, help="SLM 波长 nm")
    parser.add_argument("--cam-type", default="daheng", help="相机后端类型")
    parser.add_argument("--cam-id", type=int, default=0, help="相机编号")
    parser.add_argument("--settle-s", type=float, default=0.5, help="写图案后像素翻转等待 s")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.execute:
        print(CHECKLIST)
        return 0
    payload = locate_zero_center(
        out_dir=Path(args.out_dir),
        exposure_ms=args.exposure_ms,
        max_distance_px=args.max_distance_px,
        n_frames=args.n_frames,
        gray=args.gray,
        slm_number=args.slm_number,
        wavelength_nm=args.wavelength_nm,
        cam_type=args.cam_type,
        cam_id=args.cam_id,
        settle_s=args.settle_s,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
