"""Capture current-path phase diversity without reusing historical geometry.

Raw frames, displayed grayscale, raw phase and per-frame clocks are retained.
Defaults to a device-free plan; hardware is opened only with --execute.

The measurements are handed to the fit stage **in memory** by default: one
``sample_%04d.npz`` per probe carries ``raw_frames`` (frames x 1944 x 2592 uint8),
a float64 ``frame`` (40 MB), ``panel_phase`` (9 MB) and the exposure-probe stack,
i.e. ~60-80 MB and most of a probe's wall clock. ``fit.load_dataset`` only reads
``model_phase`` and ``raw_frames``, so the default path keeps exactly those two
arrays per probe in RAM and writes none of the npz files. The on-disk dataset
stays available as an opt-in (``--save-dataset`` / ``TransferSession.save_dataset``)
because the offline ``--dataset`` path and the analysis scripts under
``scripts/slm/`` read it; when enabled it writes the same keys and the same
content as before, so a recorded dataset stays byte-compatible.

Exposure is armed with **one** multiplicative correction plus one verification
read (the sensor is linear in exposure, so the correction is exact); the bound is
widened for the cold start, where the first probe reads a few percent of full
scale and needs a factor of ~9. When that single step lands outside the accepted
band anyway — a probe that concentrates enough light to overshoot into
saturation — the ladder is resumed from the exposure it computed but never
measured, with a wider step budget (:data:`EXPOSURE_RETRY_STEPS`), instead of
failing the whole lane: it already knows which way to go, it only ran out of rungs.
"""

from __future__ import annotations
from loguru import logger

import argparse
import hashlib
import json
import os
import pickle
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from .light_guard import LightGuard, OpticalPathInvalid, verify_light
from .hardware import DeviceOpenError
from .exposure_policy import (
    AUTO_TOKEN,
    argparse_exposure_type,
    policy_source,
    record_effective_exposure,
    resolve_seed_exposure,
)
from .live_frame import _resolve_observer, frame_payload, notify_frame

#: Exposure search for one probe: one exact correction + one verification read.
#: The old loop allowed 12 multiplicative steps under a (0.15, 6.0) clamp; a cold
#: start at the camera floor (peak ~5% of full scale) needs a factor of ~9, which
#: that clamp cannot do in one step. Both values are recorded in ``config.json``.
EXPOSURE_MAX_STEPS = 2
EXPOSURE_RATIO_BOUNDS = (0.1, 50.0)

#: 冻结判据 (docs/dev/frame_stability_criterion_frozen_20261203.md §3.1/§3.3) 的
#: 采集入口接线: 写完相位、接受均值帧之前先过「连续 N 帧读数一致」稳定门。
#: 这里的默认值就是冻结值, CLI 可覆盖; ``--no-settle-gate`` 退回历史行为
#: (稳定门读帧是丢弃探针, 不改 ``args.frames`` 与探针计划行数)。
SETTLE_N_STABLE = 3
SETTLE_TOL = 0.02
SETTLE_MAX_WAIT_S = 6.0
SETTLE_DISCARD = 3

#: locate() 屏蔽零级邻域的磁盘半径 (px)。2026-11-09 光路零级未压制 (E0/E1~1.2),
#: argmax 锁零级 -> ramp_matrix 全废; 60 px 覆盖零级 FWHM (~80 px) 的大部又不吃掉
#: period>=48 的一级 (~113 px 外)。
ZERO_ORDER_EXCLUDE_RADIUS = 60.0

#: 一次走不到接受带就接着走: ``EXPOSURE_RETRIES`` 次, 每次给 ``EXPOSURE_RETRY_STEPS``
#: 档预算。2 档的阶梯只够「一次乘法修正 + 一次复核」, 那一步一旦跨过头就**没有档位
#: 往下走**了 —— 2026-11-03 17:40 的会话正是这样死在 probe_012_zernike 上: 它从上一个
#: 探针停住的 1.428 ms 起阶梯, 峰值 255 (饱和) → 修正到 0.642 ms 仍是 255 → 两档用完,
#: 阶梯已经把下一档算成 0.289 ms 却没档位去测它, 于是第 13 条探针 abort 掉整个会话,
#: 前面 12 条好数据一起作废。重试就从那个**算好但没测过**的档位接着走, 乘法阶梯自己
#: 会收敛。
EXPOSURE_RETRIES = 2
EXPOSURE_RETRY_STEPS = 6


def clock() -> dict:
    return dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        monotonic_ns=time.monotonic_ns(),
    )


def exposure_setter(cam) -> Callable[[float], float]:
    """Wrap a camera into the ``set_exposure_ms`` callback the light guard wants.

    ``reset_exposure_time`` returns the effective exposure on the hardware driver,
    but the leaf backends (sim / image_folder) are allowed to return ``None``, and
    the value that matters for the ``exposure_ceiling`` diagnosis is the one the
    **sensor** reports, not the one we asked for — ``get_camera_exposure_ms`` is
    already the single readback entry point (issue #32, ``回读恒为 3.0``). So set,
    then read back, instead of trusting a return value that half the backends
    omit.
    """
    from ao_shaping.drivers.ccd.common import get_camera_exposure_ms

    def set_exposure(ms: float) -> float:
        cam.reset_exposure_time(float(ms))
        return get_camera_exposure_ms(cam)

    return set_exposure


#: 面板布局契约的版本标记：每条 manifest 行记录**实际显示在面板上的数组**契约
#: (哈希 / 形状 / dtype / 步长 / 连续性 / 载波 / 填充)。``artifacts.audit_run`` 用同一个
#: :func:`panel_layout` 复核，字段语义变化必须同步递增，否则旧记录会被误当成新契约。
PANEL_LAYOUT_SCHEMA = "panel-layout/v1"
#: 无面板数组可哈希时 (旧调用点直接拼 manifest 行) 的显式原因：缺项写 null 并说明，
#: 绝不静默省略 —— 省略会让「没记」与「记了但没差别」不可区分。
PANEL_LAYOUT_UNAVAILABLE = "该调用点没有面板数组，布局无法重算"
#: 非 ramp 探针没有独立载波相位：载波布局记 null 并注明原因。
PANEL_CARRIER_ABSENT = "非 ramp 标签：相位即完整控制网格，没有独立载波"


def panel_array_sha256(array: np.ndarray) -> str:
    """数组 C 序原始字节的 sha256；与 ``np.savez`` 落盘的 ``.npy`` 数据段一一对应。"""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def _unavailable_layout() -> dict[str, Any]:
    """布局不可重算时的显式空记录（键齐全，值 null + 原因）。"""
    return dict.fromkeys(
        ("panel_phase_sha256", "panel_gray_sha256", "panel_shape", "panel_dtype",
         "panel_strides", "panel_c_contiguous", "panel_carrier", "panel_fill"),
    ) | dict(
        panel_layout_schema=PANEL_LAYOUT_SCHEMA,
        panel_carrier_reason=PANEL_LAYOUT_UNAVAILABLE,
        panel_fill_reason=PANEL_LAYOUT_UNAVAILABLE,
    )


def panel_layout(panel: np.ndarray, gray: np.ndarray, grid: np.ndarray, label: str) -> dict[str, Any]:
    """记录一次显示的面板布局契约：哈希、数组几何、载波与填充方式。

    哈希必须在写 npz **之前**计算，且 ``panel_phase`` 按落盘口径转成 float32
    (ramp 相位在内存里是 float64)，这样 manifest 里的哈希与 ``audit_run`` 从 npz
    重算的哈希逐字节可比。载波来自 ``ramp_<axis>_<period>_<sign>`` 标签
    (``fit.geometry`` 的同一份标签语义)；非 ramp 行载波为 null 并带原因。
    """
    phase = np.asarray(panel, dtype=np.float32)
    display = np.asarray(gray)
    grid_array = np.asarray(grid)
    size = int(grid_array.shape[0])
    pitch = 1920 // size if size < 1200 else 1
    carrier: dict[str, Any] | None = None
    carrier_reason: str | None = PANEL_CARRIER_ABSENT
    parts = str(label).split("_")
    if len(parts) == 4 and parts[0] == "ramp":
        _, axis, period, sign = parts
        carrier = dict(
            axis=axis,
            period_px=float(period),
            sign=int(sign),
            control_grid=size,
            # 控制网格一格的相位步进：探针相位在面板 px 坐标上定义
            # (``probes()`` 的 ``xx * (1920 / size)``)。
            phase_rad_per_control=float(int(sign) * 2 * np.pi * pitch / float(period)),
        )
        carrier_reason = None
    if size < 1200:
        panel_fill = dict(
            mode="repeat",
            grid_shape=[size, size],
            pitch_xy=[pitch, pitch],
            panel_shape=[1200, 1920],
            # to_panel 重复后只保留前 1200 行，无平移/居中。
            crop_rows=1200,
            offset_xy=[0, 0],
        )
    else:
        # 1920² 控制网格：驱动从中心裁切到 1200×1920，与模型
        # center_padded_control_grid 同一偏移 (off_y=(h-1200)//2、off_x=(w-1920)//2)。
        panel_fill = dict(
            mode="center_crop",
            grid_shape=[int(v) for v in grid_array.shape[-2:]],
            pitch_xy=[1, 1],
            panel_shape=[1200, 1920],
            crop_rows=1200,
            offset_xy=[
                (int(grid_array.shape[-1]) - 1920) // 2,
                (int(grid_array.shape[-2]) - 1200) // 2,
            ],
        )
    return dict(
        panel_layout_schema=PANEL_LAYOUT_SCHEMA,
        panel_phase_sha256=panel_array_sha256(phase),
        panel_gray_sha256=panel_array_sha256(display),
        panel_shape=[int(v) for v in phase.shape],
        panel_dtype=str(phase.dtype),
        panel_strides=[int(v) for v in phase.strides],
        panel_c_contiguous=bool(phase.flags["C_CONTIGUOUS"]),
        panel_carrier=carrier,
        panel_carrier_reason=carrier_reason,
        panel_fill=panel_fill,
        panel_fill_reason=None,
    )


def to_panel(grid: np.ndarray) -> np.ndarray:
    """Expand the exact model controls, without averaging wrapped phases."""
    size = grid.shape[0]
    if grid.shape != (size, size) or 1920 % size or 1200 % (1920 // size):
        raise ValueError("grid must exactly tile the physical panel")
    pitch = 1920 // size
    return np.repeat(np.repeat(grid, pitch, axis=0), pitch, axis=1)[:1200]


def panel_for_display(grid: np.ndarray) -> np.ndarray:
    """返回真正上屏的 1200×1920 数组（与模型 ``center_padded`` 同一语义）。

    小控制网格 (640/128) 沿用历史 :func:`to_panel`：repeat 到 1920² 后取前
    1200 行。控制网格本身已是 1920² 时不再 repeat，而按驱动
    ``resize_to_panel`` 的中心裁切取 ``grid[360:1560]`` —— Step A 驱动日志
    「输入相位图尺寸 (1920, 1920) 超过面板…将从中心裁切」实证这条路径，模型
    ``center_padded_control_grid`` 也按同一偏移采样。返回 C 序数组，与 npz
    落盘的 ``panel_phase`` 逐字节一致，供 ``panel_layout`` 哈希复核。
    """
    array = np.asarray(grid)
    h, w = int(array.shape[-2]), int(array.shape[-1])
    if h >= 1200 and w >= 1920:
        off_y, off_x = (h - 1200) // 2, (w - 1920) // 2
        return np.ascontiguousarray(
            array[..., off_y : off_y + 1200, off_x : off_x + 1920]
        )
    return to_panel(array)


def locate(
    frame: np.ndarray,
    *,
    exclude_xy: tuple[float, float] | None = None,
    exclude_radius: float = ZERO_ORDER_EXCLUDE_RADIUS,
) -> tuple[float, float]:
    """Locate the dominant component using a smoothed peak and local moments.

    ``exclude_xy`` masks a disk around that point (the session zero order) so
    the argmax can fall through to the first diffraction order. Without it a
    beam whose zero order is not suppressed locks every ramp spot onto the
    zero order and ``fit.geometry()`` extracts a degenerate ramp matrix.
    """
    smooth = gaussian_filter(np.asarray(frame, dtype=float), 3)
    if exclude_xy is not None:
        yy, xx = np.mgrid[: smooth.shape[0], : smooth.shape[1]]
        keep = (xx - exclude_xy[0]) ** 2 + (yy - exclude_xy[1]) ** 2 > exclude_radius**2
        masked = np.where(keep, smooth, -np.inf)
        row, col = np.unravel_index(masked.argmax(), masked.shape)
    else:
        row, col = np.unravel_index(smooth.argmax(), smooth.shape)
    y0, y1 = max(0, row - 30), min(frame.shape[0], row + 31)
    x0, x1 = max(0, col - 30), min(frame.shape[1], col + 31)
    weights = np.maximum(frame[y0:y1, x0:x1] - np.median(frame), 0)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float((xx * weights).sum() / weights.sum()), float(
        (yy * weights).sum() / weights.sum()
    )


class _LivePrediction:
    """采集段实时预测：有 checkpoint 用历史参数，没有则用理想物理参数。

    两条路径都只初始化一次，并等本次 ``reference_start`` 的实测零点出现后
    重建 origin/相机窗；否则旧会话的零点会平移当前预测。理想模型还必须等
    本次 signed-ramp 几何到齐，不能借用历史几何，也不必先写 bootstrap 文件。
    """

    def __init__(
        self, checkpoint: Path | None, *, capture_grid: int, device: str | None
    ) -> None:
        self.device = device
        self.capture_grid = capture_grid
        self.params = None
        if checkpoint is not None:
            from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
                load_frozen_parameters,
            )

            self.params = load_frozen_parameters(checkpoint)
        self.model_grid = (
            int(self.params.grid_size) if self.params is not None else capture_grid
        )
        self.forward = None
        self.origin: tuple[float, float] | None = None
        self.camera_xy: np.ndarray | None = None
        # 历史网格不同才准备转换缓存。坐标与零面板只分配一次；逐帧成本是
        # 一次 to_panel + map_coordinates + forward，不重复读 JSON 或重建模型。
        self._panel: np.ndarray | None = None
        self._sample_coordinates: tuple[np.ndarray, np.ndarray] | None = None
        if capture_grid != self.model_grid:
            gy, gx = np.mgrid[: self.model_grid, : self.model_grid] * (
                1920 / self.model_grid
            )
            self._sample_coordinates = (gy, gx)
            self._panel = np.zeros((1920, 1920), dtype=np.float32)

    def attach_reference(self, reference_row: dict) -> None:
        """保存本次平场实测零点；历史模型可随即建 forward，理想模型继续等几何。"""
        if self.forward is not None or self.camera_xy is not None:
            return
        from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
            recentre_window,
        )
        from ao_shaping.tools.slm.transfer.fit import spot

        measured = spot(reference_row)
        self.origin = (float(measured[0]), float(measured[1]))
        self.camera_xy = recentre_window(self.origin, half_span_px=120.0)
        if self.params is not None:
            self._build_forward(self.params)

    def _build_forward(self, params) -> None:
        """以当前会话零点覆盖参数中的 origin，再创建唯一的 frozen forward。"""
        if self.origin is None or self.camera_xy is None:
            raise RuntimeError("reference_start is required before live prediction")
        from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
            FrozenDefocusForward,
        )

        self.params = replace(params, origin_xy=self.origin)
        self.forward = FrozenDefocusForward(
            self.params, self.camera_xy, device=self.device
        )

    def attach_geometry(self, rows: list[dict]) -> None:
        """signed-ramp 到齐后直接构造零校正理想模型，不等待离线 bootstrap。"""
        if self.params is not None:
            return
        from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
            FrozenDefocusParameters,
        )
        from ao_shaping.tools.slm.transfer.fit import geometry, valid

        matrix, _ = geometry([row for row in rows if valid(row)])
        ramp_matrix = tuple(tuple(float(value) for value in row) for row in matrix)
        self._build_forward(
            FrozenDefocusParameters(
                defocus_diopter=0.0,
                origin_xy=self.origin,
                amplitude_center_xy=(960.0, 600.0),
                amplitude_width_xy=(400.0, 300.0),
                residual_noll_radians={j: 0.0 for j in range(5, 12)},
                gain=1.0,
                background=0.0,
                sigma_ccd_px=0.0,
                ramp_matrix=ramp_matrix,
                fft_size=max(1024, self.capture_grid),
                pixel_samples=3,
                grid_size=self.capture_grid,
            )
        )

    def _model_phase(self, phase_grid: np.ndarray) -> np.ndarray:
        """按 fit.load_dataset 的面板阈值，把当前采集控制网格送到模型网格。"""
        phase = np.asarray(phase_grid, dtype=np.float32)
        if self._panel is None:
            return phase
        from scipy.ndimage import map_coordinates

        # 与 fit.load_dataset 的非控制网格分支一致：1920² 画布的上方 1200
        # 行是实际面板，其余保持零；不能直接把控制数组 zoom 到另一尺寸。
        # panel_for_display 对 1920² 控制网格走中心裁切，与上屏语义一致。
        self._panel[:1200] = panel_for_display(phase)
        return map_coordinates(self._panel, self._sample_coordinates, order=1)

    def predict(self, phase_grid: np.ndarray | None) -> np.ndarray | None:
        if self.forward is None or phase_grid is None:
            return None
        model_phase = self._model_phase(phase_grid)
        return self.forward.predict(model_phase)[0].detach().cpu().numpy()


def probes(size: int, count: int, seed: int, periods=(64, 128)):
    from ao_shaping.tools.slm.transfer.probes import probe_grid

    zero = np.zeros((size, size), np.float32)
    yield "reference_start", "calibration", zero
    yy, xx = np.mgrid[:size, :size] * (1920 / size)
    for axis, coord in (("x", xx), ("y", yy)):
        for period in periods:
            for sign in (-1, 1):
                yield (
                    f"ramp_{axis}_{period}_{sign}",
                    "calibration",
                    sign * 2 * np.pi * coord / period,
                )
    for index in range(count):
        family, grid = probe_grid(index, size, seed)
        # All families occur in both disjoint splits.
        yield (
            f"probe_{index:03d}_{family}",
            "validation" if index % 6 >= 3 else "train",
            grid,
        )
    yield "reference_end", "calibration", zero


def _resolve_capture_exposure(args) -> tuple[int, str, float | None, dict]:
    """开场曝光三态种子解析: 返回 (步数上限, token 来源, 种子毫秒, 相机 kwargs)。"""
    exposure_steps = int(getattr(args, "exposure_max_steps", EXPOSURE_MAX_STEPS))
    if exposure_steps < 2:
        raise ValueError("exposure_max_steps must be >= 2")
    # 开场曝光不再写死 0.02: 三态种子策略见 exposure_policy (auto / default / 数字)。
    # None = 「别碰相机」, 于是 create_camera 连 exposure_time_ms 关键字都不收到。
    exposure_source = policy_source(getattr(args, "exposure_ms", None))
    seed_exposure = resolve_seed_exposure(
        getattr(args, "exposure_ms", None),
        camera=args.camera,
        cam_id=args.cam_id,
    )
    camera_kwargs: dict = (
        {} if seed_exposure is None else {"exposure_time_ms": seed_exposure}
    )
    # 请求的位深必须真正下发到相机, 不能只躺在 config.json 的元数据里
    # (validate.run 同样把 bit_depth 交给 create_camera)。没请求就一个字都不改,
    # 保持 8-bit 默认行为; 注册表的 accepted_kwargs 会过滤掉不支持位深的后端。
    requested_bit_depth = getattr(args, "bit_depth", None)
    if requested_bit_depth is not None:
        camera_kwargs["bit_depth"] = int(requested_bit_depth)
    return exposure_steps, exposure_source, seed_exposure, camera_kwargs


def _verify_capture_bit_depth(args, cam) -> float:
    """确认请求的位深真的在设备上生效, 返回**生效位深对应的满量程**。

    位深是满量程 (8→255 / 12→4095) 的唯一来源: 若相机没认下请求的位深却继续
    采集, 饱和判据与曝光阶梯会按错量纲运行 (issue #246)。回读不符直接报错,
    不用错满量程硬凑数据。不回读位深的后端 (``bit_depth`` 为 None) 跳过校验,
    按相机的 ``_full_scale()`` 兜底。
    """
    requested = getattr(args, "bit_depth", None)
    if requested is not None:
        actual = getattr(cam, "bit_depth", None)
        if actual is not None and int(actual) != int(requested):
            raise RuntimeError(
                f"Requested bit depth {requested} but camera reports {actual}; "
                f"refusing to capture with the wrong full scale"
            )
    full_scale_fn = getattr(cam, "_full_scale", None)
    if full_scale_fn is None:  # 鸭子类型相机无位深契约: 沿用 8-bit 满量程
        return 255.0
    return float(full_scale_fn())


def _camera_exposure_ms(cam) -> float:
    """相机当前**生效**曝光 (ms)。

    惰性导入相机 SDK 侧的读取, 保证本模块在模块级保持无设备依赖 (同一个 SDK 在
    ``capture()`` 里也是先 ``prepare_camera_sdk`` 再导入)。
    """
    from ao_shaping.drivers.ccd.common import get_camera_exposure_ms

    return float(get_camera_exposure_ms(cam))


def _cap_frames_at_camera_exposure(cam, read, frames_n: int):
# One probe's frames at whatever exposure the camera is already set to
    frames, clocks = [], []
    for _ in range(frames_n):
        stamp = clock()
        frames.append(read().copy())
        clocks.append(
            {
                **stamp,
                "end_monotonic_ns": time.monotonic_ns(),
                "exposure_ms": _camera_exposure_ms(cam),
            }
        )
    return np.stack(frames), clocks


def _cap_settle_enabled(args) -> bool:
    """Whether the frozen settle gate runs (default on; ``--no-settle-gate`` off)."""
    return bool(getattr(args, "settle_gate", True))


def _cap_settle_parameters(args) -> dict[str, float | int]:
    """Stable-gate parameters: frozen defaults unless the CLI overrode them."""
    return {
        "n_stable": int(getattr(args, "settle_n_stable", SETTLE_N_STABLE)),
        "stable_tol": float(getattr(args, "settle_tol", SETTLE_TOL)),
        "max_wait_s": float(getattr(args, "settle_max_wait_s", SETTLE_MAX_WAIT_S)),
        "n_discard": int(getattr(args, "settle_discard", SETTLE_DISCARD)),
    }


def _cap_settle_config(args) -> dict[str, Any]:
    """``config.json`` block recording what the settle gate was set to."""
    from ao_shaping.tools.kernels.bench_kernels import DEFAULT_MIN_WAIT_S

    return {
        "enabled": _cap_settle_enabled(args),
        **_cap_settle_parameters(args),
        "min_wait_s": float(DEFAULT_MIN_WAIT_S),
    }


def _cap_run_settle_gate(args, cam, started_at: float):
    """One phase write's settle criterion; ``None`` when the gate is disabled.

    委托给 :func:`ao_shaping.tools.kernels.bench_kernels.wait_for_settle` —— 台面上
    「稳定」只有这一个定义。这里读的帧**全部丢弃**: 它们只判面板是否停止变化,
    正式均值仍按 ``args.frames`` 另取, 所以每探针帧预算与探针计划行数不变。
    """
    if not _cap_settle_enabled(args):
        return None
    from ao_shaping.tools.kernels.bench_kernels import (
        DEFAULT_MIN_WAIT_S,
        wait_for_settle,
    )

    params = _cap_settle_parameters(args)
    return wait_for_settle(
        cam,
        n_discard=params["n_discard"],
        min_wait_s=DEFAULT_MIN_WAIT_S,
        stable_tol=params["stable_tol"],
        max_wait_s=params["max_wait_s"],
        n_stable=params["n_stable"],
        started_at=started_at,
    )


def _cap_settle_row_fields(report) -> dict[str, Any]:
    """Manifest fields for one settle verdict; empty when the gate was disabled.

    键名是 ``settle`` (不是 ``settled``): ``fit.valid`` 读的是顶层 ``settled``,
    不该因为采集入口多了一个稳定判读就把一行测得的样片推出拟合。不稳定只说清
    「没稳住」, 是否接纳由离线判读器 (判据 §3.1 的 s_b) 决定。
    """
    if report is None:
        return {}
    return {
        "stable": bool(report.settled),
        "settle": {
            "settled": bool(report.settled),
            "reason": str(report.reason),
            "n_probes": int(report.n_probes),
            "n_stable": int(report.n_stable),
            "waited_s": float(report.waited_s),
            "peak": float(report.peak),
            "fwhm_px": float(report.fwhm_px),
            "centroid_x": float(report.centroid_x),
            "centroid_y": float(report.centroid_y),
        },
    }


def _cap_locked_setting(label, exposure_ms, raw, full_scale):
# Locked-exposure verdict: no ladder to back off, so saturation/dark are fatal
    """固定曝光下的一张成片: 判饱和与无光, 返回 ``status="ok"`` 的曝光记录。

    锁定曝光没有阶梯可以退 (``adapt_exposure`` 的 ``clipped``/``dim`` 两条退路都
    不存在), 所以两种不可用状态都当场判死, 并在报错里带够数字: 饱和要能看出是
    「真峰到量程」而不是热像素, 无光要能看出峰值与它自己噪声底的差距。

    落在带内时 ``status`` 仍是 ``"ok"``: 这个字段的语义是「曝光可用」(峰值在带内、
    未饱和、未到噪声底), 不是「跑过阶梯」. ``fit.valid`` / ``validate`` 等下游只认
    ``{"ok"}`` 这一个可用值, 造一个 ``"locked"`` 会让整批 manifest 行被判不可用.
    「本次为强制锁定、未跑阶梯」这条出处由 manifest 的 ``exposure_lock`` 块和每行的
    成片时钟承担.
    """
    from ao_shaping.tools.slm.panel.exposure_adapt import ExposureSetting, robust_peak
    from ao_shaping.utils.image.exposure_control import frame_noise_floor

    peak = float(raw.max())
    clean_peak = robust_peak(raw)
    noise = frame_noise_floor(raw)
    if clean_peak >= float(full_scale):
        raise RuntimeError(
            f"Locked exposure {float(exposure_ms):.5f} ms saturates {label}: "
            f"despiked peak={clean_peak:.1f} >= full scale {float(full_scale):.1f} "
            f"(raw peak={peak:.1f}, "
            f"saturation_pixels={int((raw >= full_scale).sum())}); a locked exposure "
            f"has no ladder to back off -- lower --exposure-lock-ms; "
            f"data retained, releasing devices"
        )
    if clean_peak <= float(noise.threshold_counts):
        raise RuntimeError(
            f"Locked exposure {float(exposure_ms):.5f} ms leaves {label} at its own "
            f"noise floor: despiked peak={clean_peak:.1f} <= "
            f"threshold={float(noise.threshold_counts):.1f} "
            f"(median={float(noise.median_counts):.1f}, "
            f"sigma={float(noise.sigma_counts):.1f}); raise --exposure-lock-ms; "
            f"data retained, releasing devices"
        )
    return ExposureSetting(
        exposure_ms=float(exposure_ms),
        peak=peak,
        fraction=(peak / float(full_scale)) if full_scale else 0.0,
        status="ok",
        reads=1,
    )


def parse_exposure_lock(raw):
    """``--exposure-lock-ms`` 的 CLI 类型: ``auto`` 或正的毫秒数。"""
    text = str(raw).strip().lower()
    if text == "auto":
        return "auto"
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--exposure-lock-ms expects 'auto' or a positive millisecond value, "
            f"got {raw!r}"
        ) from exc
    if not value > 0.0:
        raise argparse.ArgumentTypeError(
            f"--exposure-lock-ms must be positive, got {value}"
        )
    return value


def _cap_sample_row(attempt, clocks, exposure, exposure_clocks, flat_frame_name, label, live_prediction, path, raw, setting, split, x, y, full_scale: float = 255.0, layout: dict[str, Any] | None = None):
# Manifest row build plus live-prediction annotation lifted verbatim
    row = dict(
        file=path,
        label=label,
        split=split,
        exposure_ms=exposure,
        frames=clocks,
        exposure_probe_clocks=exposure_clocks,
        exposure_setting=asdict(setting),
        peak=float(raw.max()),
        saturation_pixels=int((raw >= full_scale).sum()),
        exposure_attempts=attempt,
        spot_xy=[x, y],
        **clock(),
    )
    # 面板布局契约：哈希在 save_dataset 写 npz 之前算好，审计端按同一函数复核。
    row.update(layout if layout is not None else _unavailable_layout())
    if label == "reference_start" and live_prediction[0] is not None:
        try:
            # 第一张平场读完后才有一次会话的零点；下一张曝光/
            # 探针帧开始即可预测，参考帧自身不伪造 predicted。
            live_prediction[0].attach_reference(row)
        except Exception as exc:  # policy: 物理预测模型构建失败 → 禁用 live 预测并继续采集
            logger.warning(
                f"Live capture prediction disabled while building the forward model: {exc!r}"
            )
            live_prediction[0] = None
    return row




def _cap_spot_xy(args, exposure, flat_frame_name, frame, label, session_zero, slm_serial):
# Probe spot location plus flat-frame sidecar lifted verbatim
    if label == "reference_start":
        x, y = locate(frame)
        session_zero = (x, y)
        # 平场参照帧 (平面相位下的 0 级斑) 落盘: 下次光路复用拿它
        # 做形状判比。少一帧形状证据不该让一次几十分钟的采集失败
        # (复用自动退回零点判比), 所以这里兜住能真实抛出的类型:
        # 惰性导入的 ImportError, 以及帧/曝光量纲不合的 TypeError
        # / ValueError。磁盘类错误由 save_flat_frame 自己吞掉并
        # 返回 None —— 不用宽 except, 见 test_conventions 的棘轮。
        try:
            from ao_shaping.tools.slm.transfer.optical_probe import (
                save_flat_frame,
            )

            flat_frame_name = save_flat_frame(
                args.out,
                frame,
                spot_xy=(x, y),
                exposure_ms=exposure,
                slm_serial=slm_serial[0],
            )
        except (ImportError, OSError, TypeError, ValueError) as exc:
            logger.warning(f"平场参照帧保存失败: {exc!r}")
    elif label.startswith("ramp_") and session_zero is not None:
        # 零级未被压制时 argmax 会锁零级 -> 屏蔽零级邻域后找一级。
        x, y = locate(frame, exclude_xy=session_zero)
    else:
        x, y = locate(frame)
    return flat_frame_name, session_zero, x, y




def _dataset_npz_payload(
    exposure_frames: list[np.ndarray],
    frame: np.ndarray,
    gray: np.ndarray,
    grid: np.ndarray,
    panel: np.ndarray,
    raw: np.ndarray,
) -> dict[str, np.ndarray]:
    """The probe npz key set, in the order the synchronous writer used.

    The dict is built once and handed to either writer unchanged, so the two
    paths produce the same zip entry order (``savez_compressed(**payload)``) and
    the same bytes.
    """
    return dict(
        raw_frames=raw,
        frame=frame,
        model_phase=grid.astype(np.float32),
        panel_phase=panel.astype(np.float32),
        panel_gray=gray,
        # 固定曝光锁下一次会话没有阶梯读帧: 用成片均值帧占位 (1 帧),
        # 保持 npz 里该键的存在与「≥1 帧」的形状契约, 而不是让 np.stack([]) 抛。
        exposure_probe_frames=(
            np.stack(exposure_frames)
            if exposure_frames
            else np.asarray(frame, dtype=np.float32)[None]
        ),
    )


def _write_dataset_npz(
    path: Path,
    payload: dict[str, np.ndarray],
    compresslevel: int = 6,
) -> None:
    """Write ``payload`` to ``path`` atomically (temp file, then ``os.replace``).

    ``np.savez_compressed`` would append ``.npz`` to a string path, so the temp
    name would end in ``.npz`` and a crash mid-write would leave a file that a
    glob over ``*.npz`` reads as a complete probe. Passing an open file handle
    skips that suffix rule: the temp file is ``<name>.tmp`` (never matched by an
    ``*.npz`` sweep) and only a full archive is renamed onto the final path.

    ``compresslevel``: 6 走 ``np.savez_compressed`` (与旧路径逐位一致); 其他值
    走 zipfile 手工路径, 以控制 zlib 级别。级别 1 在本机 640 MB payload 上比
    级别 6 快 4× 而文件大小仅差 2%, 80 帧采集用它把写盘瓶颈从 94 s 压到 22 s。
    """
    partial = path.with_name(path.name + ".tmp")
    try:
        # 文件句柄路径: np.savez* 不补后缀, 临时名因此不带 .npz。
        with partial.open("wb") as stream:
            if compresslevel == 6:
                # allow_pickle 显式给出 (仍是默认值): ``**payload`` 的键全部是数组,
                # 显式传参让「哪些是数组键」对读者/类型检查都无歧义。
                np.savez_compressed(stream, allow_pickle=True, **payload)
            else:
                import numpy.lib.format as _fmt

                import zipfile

                with zipfile.ZipFile(
                    stream, "w", zipfile.ZIP_DEFLATED,
                    compresslevel=compresslevel, allowZip64=True,
                ) as zf:
                    for key, array in payload.items():
                        with zf.open(f"{key}.npy", "w") as entry:
                            _fmt.write_array(entry, array, allow_pickle=True)
        os.replace(partial, path)
    except Exception:
        # 半成品清掉, 让「缺失 npz」成为失败唯一可见的形态; 原异常继续上抛。
        try:
            partial.unlink()
        except OSError:
            pass
        raise


class _DatasetWriter:
    """Serialise dataset npz writes on one background thread.

    Why: ``np.savez_compressed`` of one probe's ~60-80 MB payload costs ~5.8 s
    here, most of a probe's in-state overhead. Once :func:`_dataset_npz_payload`
    has built the arrays the acquisition loop no longer needs them, so the bytes
    are handed to one worker and the loop moves on to the next probe. One worker
    keeps writes ordered and keeps ``savez`` from writing two files at once.

    The queue is bounded: a slowing disk blocks :meth:`submit` (backpressure)
    instead of dropping a probe or growing memory without limit. Every failure
    is logged where it happens and re-raised together by :meth:`close`, so a
    probe whose npz never reached the disk cannot pass silently.
    """

    #: Pending payloads allowed before :meth:`submit` waits for the oldest one.
    MAX_PENDING = 3
    _STOP = object()

    def __init__(
        self, workers: int = 1, compresslevel: int = 6
    ) -> None:
        if workers < 1:
            raise ValueError(f"workers 至少为 1, 收到 {workers}")
        self._workers = workers
        self._compresslevel = compresslevel
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.MAX_PENDING)
        self._errors: list[tuple[Path, Exception]] = []
        self._closed = False
        self._threads = [
            threading.Thread(
                target=self._run, name=f"dataset-writer-{i}", daemon=True
            )
            for i in range(workers)
        ]
        for t in self._threads:
            t.start()

    def submit(self, path: Path, payload: dict[str, np.ndarray]) -> None:
        """Hand one probe's npz to the worker; blocks only when the queue is full."""
        if self._closed:
            raise RuntimeError(f"后台落盘器已关闭, 拒绝新任务: {path}")
        self._queue.put((path, payload))

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is self._STOP:
                return
            path, payload = job
            try:
                _write_dataset_npz(path, payload, self._compresslevel)
            except Exception as exc:  # policy: 单探针落盘失败先记录并继续, 最终由 close() 汇总抛出
                logger.error(f"数据集落盘失败 (该探针 npz 未完成): {path}: {exc!r}")
                self._errors.append((path, exc))

    def close(self) -> None:
        """Wait for every queued write, then raise one error if any failed."""
        if self._closed:
            return
        self._closed = True
        logger.info(
            f"等待后台数据集落盘完成: 队列中还有 {self._queue.qsize()} 项 ..."
        )
        for _ in range(self._workers):
            self._queue.put(self._STOP)
        for t in self._threads:
            t.join()
        if self._errors:
            first_path, first_exc = self._errors[0]
            logger.error(
                f"后台落盘失败 {len(self._errors)} 个任务, 首个: {first_path}: {first_exc!r}"
            )
            raise RuntimeError(
                f"{len(self._errors)} 个数据集 npz 落盘失败 (数据不完整), "
                f"首个: {first_path}: {first_exc!r}"
            ) from first_exc
        logger.info("后台数据集落盘已全部完成")


def _drain_dataset_writes(writer: _DatasetWriter | None) -> None:
    """Wait for every queued npz before the process leaves the capture stage.

    Called from the acquisition block's ``finally`` so a mid-run abort still
    drains. On an exception path the acquisition error is the one worth
    surfacing: a writer failure is logged instead of replacing it (the traceback
    still chains the two).
    """
    if writer is None:
        return
    inflight = sys.exc_info()[1]
    try:
        writer.close()
    except RuntimeError as exc:
        if inflight is None:
            raise
        logger.error(f"后台落盘失败, 但采集本身已异常退出, 保留原异常: {exc!r}")


def _cap_record_dataset(
    args, exposure_frames, frame, gray, grid, panel, path, raw, samples, save_dataset,
    writer: _DatasetWriter | None = None,
):
# Save-dataset branch lifted verbatim; the npz bytes go to ``writer`` when one is given
    if save_dataset:
        payload = _dataset_npz_payload(exposure_frames, frame, gray, grid, panel, raw)
        if writer is None:
            np.savez_compressed(args.out / path, allow_pickle=True, **payload)
        else:
            # 后台落盘: 投递即返回, 写盘在采集循环之外完成 (见 _DatasetWriter)。
            writer.submit(args.out / path, payload)
    samples[path] = dict(
        model_phase=grid.astype(np.float32), raw_frames=raw
    )
    return




def _cap_reuse_guard(label, live_prediction, manifest):
# Checkpoint reuse guard branch lifted verbatim
    if (
        live_prediction[0] is not None
        and manifest
        and manifest[-1]["label"].startswith("ramp_")
        and not label.startswith("ramp_")
    ):
        try:
            # 最后一个 ramp 行已写入 manifest；在首个非 ramp 帧
            # 读图前建好理想模型，让该帧就能携带 predicted。
            live_prediction[0].attach_geometry(manifest)
        except Exception as exc:  # policy: 理想模型构建失败 → 禁用 live 预测并继续采集
            logger.warning(
                f"Live capture prediction disabled while building the ideal model: {exc!r}"
            )
            live_prediction[0] = None
    return 




def _cap_verify_light(args, cam, ceiling, floor, read):
# Optical-path light verification plus sidecar lifted verbatim
    light = verify_light(
        read,
        exposure_setter(cam),
        floor_ms=floor,
        ceiling_ms=ceiling,
        label=f"capture {args.out.name}",
    )
    (args.out / "light_check.json").write_text(
        json.dumps({**light, **clock()}, default=str, indent=2),
        encoding="utf-8",
    )
    return 




def _cap_live_reader(cam, live_label, live_phase, live_prediction, live_seen, observer):
# Live frame reader closure factory lifted verbatim
    def read():
        raw = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
        if raw.ndim != 2:
            raise ValueError(
                f"Expected a monochrome 2D camera frame, got {raw.shape}"
            )
        live_seen[0] += 1
        predicted = None
        if live_prediction[0] is not None:
            try:
                predicted = live_prediction[0].predict(live_phase[0])
            except Exception as exc:
                # 第一次失败即停用，避免每帧重复报错；原始测量不受影响。
                logger.warning(
                    f"Live capture prediction disabled after a frame failed: {exc!r}"
                )
                live_prediction[0] = None
        notify_frame(
            observer,
            frame_payload(
                frame=raw,
                label=live_label[0],
                phase="capture",
                phase_grid=live_phase[0],
                predicted=predicted,
                frame_index=live_seen[0],
            ),
        )
        return raw
    return read




def _cap_load_checkpoint(args, checkpoint_value, live_prediction, observer):
# Observer checkpoint loading lifted verbatim
    if observer is not None:
        checkpoint = Path(checkpoint_value) if checkpoint_value else None
        try:
            if checkpoint is None or checkpoint.exists():
                # 无 checkpoint 也创建预测器：平场定位后、本次 signed-ramp
                # 几何到齐时直接构造零校正理想模型，而非等离线 bootstrap。
                live_prediction[0] = _LivePrediction(
                    checkpoint,
                    capture_grid=args.grid,
                    device=getattr(args, "device", None),
                )
            else:
                logger.warning(
                    f"Live capture prediction checkpoint does not exist: {checkpoint}"
                )
        except Exception as exc:
            # 实时预测只是辅助画面；模型不可用时采集仍须继续。
            logger.warning(
                f"Live capture prediction disabled during initialization: {exc!r}"
            )
    return 



def _cap_write_optical_probe(args, cam, ceiling, floor, flat_frame_name, lock_ms, lock_requested, slm_serial):
    # 光路探针参照条件块自 capture 逐字平移 (#205 第 192 批)
    # 光路复用探针的**参照条件**: 本次采集用的相机曝光区间与取图格式。
    # 与实测零点 (拟合后写进 frozen_parameters.json 的 origin) 一起构成
    # 「这条光路的条件」, 供下次会话的光路复用判比用。
    from ao_shaping.tools.slm.transfer.optical_probe import (
        read_bit_depth as _camera_bit_depth,
        read_camera_format as _camera_format,
    )

    probe_record: dict = dict(
        exposure_range_ms=[float(floor), float(ceiling)],
        camera_format=_camera_format(cam),
        bit_depth=_camera_bit_depth(cam),
        slm_serial=slm_serial[0],
    )
    if lock_requested is not None or lock_ms is not None:
        # 同曝光锁的落地证据: 请求值 + 实际锁死的曝光。没有它, 读 manifest 的
        # 人只能看到每条探针各自的 exposure_ms, 看不出它们是被**强制**对齐的。
        probe_record["exposure_lock"] = {
            "requested": lock_requested,
            "locked_ms": float(lock_ms) if lock_ms is not None else None,
        }
    if flat_frame_name is not None:
        # 平场帧真的落盘了才登记文件名 (形状判比按这个键找帧)。
        probe_record["flat_frame"] = flat_frame_name
    (args.out / "_optical_probe.json").write_text(
        json.dumps(probe_record, indent=2),
        encoding="utf-8",
    )


def _cap_write_done_stamp(args, early_stopped, n_probes, slm_serial):
    # 采集完成戳块自 capture 逐字平移 (#205 第 192 批)
    (args.out / ".capture_done").write_text(
        json.dumps(
            dict(
                early_stopped=early_stopped,
                probes=n_probes,
                slm_serial=slm_serial[0],
                **clock(),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def capture(args, *, on_frame=None):
    """Measure the probe plan; return ``{manifest file name: fit payload}``.

    ``on_frame(payload)`` is an optional live observer. Every CCD read in this
    stage -- the light check, each exposure-ladder rung, and every probe frame --
    delivers one frame through it (see :func:`.live_frame.frame_payload`). It is
    best-effort: a raising observer is logged, never propagated.

    The returned mapping is what ``fit.load_dataset(samples=...)`` consumes, so
    the fit stage never needs the npz files. Payload keys are exactly the ones
    the fit reads (``model_phase`` on the control grid, ``raw_frames`` averaged
    by the fit); ``panel_phase`` / ``panel_gray`` / ``frame`` /
    ``exposure_probe_frames`` are written only on the ``save_dataset`` path.

    Memory: ``raw_frames`` is kept as the uint8 stack (~15 MB for 3 frames of
    1944x2592), i.e. ~0.5 GB for the 34-entry default plan. The fit only ever
    averages it, so a mean-frame payload would cut that to ~40 MB — deliberately
    not done, because that would change what the fit consumes.
    """
    from .hardware import opened_device, prepare_camera_sdk

    prepare_camera_sdk(args.camera)
    from ao_shaping.drivers.ccd.common import (
        create_camera,
        get_camera_exposure_ms,
        get_camera_exposure_range,
    )
    from ao_shaping.drivers.slm.santec import Santec
    from ao_shaping.tools.slm.panel.focus_probe import adapt_exposure
    from ao_shaping.utils.image.exposure_control import configured_daheng_exposure_limit

    save_dataset = bool(getattr(args, "save_dataset", False))
    dataset_workers = int(getattr(args, "dataset_workers", 1))
    dataset_compresslevel = int(getattr(args, "dataset_compresslevel", 6))
    observer = _resolve_observer(args, on_frame)
    exposure_steps, exposure_source, seed_exposure, camera_kwargs = (
        _resolve_capture_exposure(args)
    )
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        **clock(),
        "save_dataset": save_dataset,
        "exposure_adaptation": dict(
            max_steps=exposure_steps, ratio_bounds=list(EXPOSURE_RATIO_BOUNDS)
        ),
        "settle_gate": _cap_settle_config(args),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.out / "config.json").write_text(
        json.dumps(config, default=str, indent=2), encoding="utf-8"
    )
    manifest, samples = [], {}
    early_stopped = False
    slm_serial: list[str | None] = [None]
    flat_frame_name: str | None = None
    # 数据集 npz 的后台写入器: 只有 save_dataset 才起线程, 采集循环不等待落盘。
    writer: _DatasetWriter | None = None
    with opened_device(
        create_camera(args.camera, args.cam_id, **camera_kwargs)
    ) as cam:
        # 相机开流后才回读到生效位深: 校验请求值并锁定全程使用的满量程。
        full_scale = _verify_capture_bit_depth(args, cam)
        near_full_scale = full_scale * (250.0 / 255.0)  # 历史 250/255 ≈ 98% 满量程的饱和护栏
        with opened_device(
            Santec(slm_number=args.slm_number, wavelength=1064, video_mode=0)
        ) as slm:
            # 读取这台 SLM 的设备标识 (open() 时已读到); 供 workflow 在 fit/
            # 重训后按序列号保存最新模型。读不到时保持 None —— 只是不留序列号,
            # 不报错 (离线/仿真面板没有该属性或读不到)。
            try:
                slm_serial[0] = getattr(slm, "serial_number", None)
            except Exception as exc:  # policy: 序列号读不到仅跳过按序列号保存（离线/仿真面板无此属性）
                logger.warning(f"无法读取 SLM 序列号, 跳过最新模型按序列号保存: {exc!r}")
            slm.set_phase_overlay(None)
            try:
                # 落盘器随采集段创建; save_dataset 关闭时不额外起线程。
                writer = (
                    _DatasetWriter(
                        workers=dataset_workers,
                        compresslevel=dataset_compresslevel,
                    )
                    if save_dataset
                    else None
                )
                floor, ceiling = get_camera_exposure_range(cam)
                limit = (
                    configured_daheng_exposure_limit() if args.camera == "daheng" else 0
                )
                if limit > 0:
                    ceiling = min(ceiling, limit)
                # 阶梯起点: 有种子就 max(floor, seed) (与改动前的 max(floor, 0.02) 同式),
                # 没有种子 (``default``) 就从相机自己回读的生效曝光起步。
                exposure = (
                    max(floor, seed_exposure)
                    if seed_exposure is not None
                    else float(get_camera_exposure_ms(cam))
                )

                # 实时画面: read() 是这一段的唯一取图漏斗 —— 光路检查、曝光阶梯
                # (probe_read) 与探针取帧都从它取图, 所以一处挂钩覆盖三处。
                # 标签随探针更新; 帧序号在整段里单调, 便于对照 manifest。
                live_label = [f"光路检查 · {args.out.name}"]
                live_seen = [0]
                # SLM 当前被驱动到的**控制网格**相位 (与 validate.py 的约定一致:
                # ``phase_grid`` 是控制网格, 不是面板位图)。``read()`` 是光路检查 /
                # 曝光阶梯 / 探针取帧共用的单一读取漏斗, 而这三个来源的相位各不相同,
                # 所以用一个可变单元格跟踪「此刻 SLM 上是什么相位」, 在每次真的写进
                # SLM 之前落值。没有有效相位 (尚无探针、也没有可供显示的网格) 就记
                # None —— 绝不伪造一个相位; 但它不是坏状态, 只是还没轮到驱动 SLM。
                live_phase = [None]
                live_prediction = [None]
                checkpoint_value = getattr(args, "checkpoint", None)
                _cap_load_checkpoint(args, checkpoint_value, live_prediction, observer)

                read = _cap_live_reader(cam, live_label, live_phase, live_prediction, live_seen, observer)

                # 便宜的光路检查, 在探针族之前: 2026-10-28 光路失效那次, 单条探针
                # 先烧掉整个阶梯 (每档 settle + 落盘) 才报「曝光不收敛」,
                # 一条 lane 几十秒换来一句无法诊断的话。这里先显示平场 (第一号
                # 探针 reference_start 本来就是它, 所以不多一次显示语义), 再用
                # 0.05/0.4/3.2 ms 三档少数几帧回答「有没有光」; 没有光就直接抛
                # OpticalPathInvalid (exit code 3), 不进探针族。
                #
                # settle 交给 ``display_data`` 自己的像素翻转估算 (上限
                # ``MAX_PIXEL_FLIP_TIME_MS`` = 200 ms, Santec 原生 SDK 实测足够),
                # 不再叠加固定 sleep: 固定值无论相位变化多小都付满, 且与驱动的
                # 估算重复等待 (2026-12-02 单帧拆解中这是一项纯开销)。
                slm.display_data(
                    slm.create_phase_from_array(
                        panel_for_display(np.zeros((args.grid, args.grid), np.float32))
                    )
                )
                live_phase[0] = np.zeros((args.grid, args.grid), np.float32)
                _cap_verify_light(args, cam, ceiling, floor, read)

                # reference_start 是本会话零级；之后 ramp 帧用它屏蔽零级邻域再定位。
                session_zero: tuple[float, float] | None = None
                # 固定曝光锁 (``--exposure-lock-ms``): 一次会话里所有探针共用同一个
                # 曝光, 不再逐探针自适应。``auto`` = 首个探针的阶梯落定后锁定, 数字 =
                # 连参考探针也锁死在该值 (完全不跑阶梯)。缺省 (None) 原样保留逐探针
                # 阶梯的历史行为 —— 既有调用方一个字段都不用加。
                lock_requested = getattr(args, "exposure_lock_ms", None)
                lock_ms: float | None = (
                    None if lock_requested in (None, "auto") else float(lock_requested)
                )
                lock_after_first = lock_requested == "auto"
                for label, split, grid in probes(
                    args.grid,
                    args.count,
                    args.seed,
                    getattr(args, "ramp_periods", (64, 128)),
                ):
                    live_label[0] = f"探针 {label}"
                    # The parallel-fit worker (or an operator) may ask capture to
                    # stop early; honour it before taking the next probe.
                    if (args.out / "stop_acquisition.request").is_file():
                        early_stopped = True
                        break
                    _cap_reuse_guard(label, live_prediction, manifest)
                    panel = panel_for_display(grid)
                    gray = slm.create_phase_from_array(panel)
                    # 写相位时刻: 稳定门的 min_wait 与 waiting 上限都从这里起算。
                    settle_started_at = time.monotonic()
                    slm.display_data(gray)
                    live_phase[0] = grid
                    # settle 由 ``display_data`` 的像素翻转估算负责 (≤200 ms, 按相位
                    # 变化比例线性); 不再固定 sleep, 否则相位几乎不变时也白付满额。
                    # 冻结稳定门 (判据 §3.1/§3.3): 面板写完先让读数连续 N 帧一致,
                    # 再接受均值帧。它读的帧全部丢弃, 不改 ``args.frames`` 与计划行数。
                    settle = _cap_run_settle_gate(args, cam, settle_started_at)
                    if settle is not None and not settle.settled:
                        # 不静默接受: 行内落 verdict, 但不中断整条 lane —— run7 里
                        # 大量块本就没过旧门槛, 中断会白烧整段采集。
                        logger.warning(
                            f"{label}: 稳定门未通过 (reason={settle.reason}, "
                            f"n_probes={settle.n_probes}, "
                            f"waited_s={settle.waited_s:.2f}); "
                            "样本仍保存并标记 stable=false"
                        )
                    exposure_frames, exposure_clocks = [], []

                    def probe_read(_clocks=exposure_clocks, _frames=exposure_frames):
                        _clocks.append(
                            {
                                **clock(),
                                "exposure_ms": float(get_camera_exposure_ms(cam)),
                            }
                        )
                        frame = read()
                        if save_dataset:
                            _frames.append(frame.copy())
                        return frame

                    budgets = (exposure_steps,) + (
                        EXPOSURE_RETRY_STEPS,
                    ) * EXPOSURE_RETRIES
                    # 本探针是否走固定曝光锁 (auto 模式下 reference_start 之后才为 True)。
                    locked_now = lock_ms is not None
                    if locked_now:
                        # 同曝光重采: 不跑阶梯 —— 曝光一旦逐探针变化, 跨探针的形状/
                        # 尺度比较就多出一个「亮度」变量 (2026-12-01 的艾里尺度复核里
                        # 参考 0.066 ms / 斜坡 0.124 ms 正是这样被污染的)。
                        cam.reset_exposure_time(float(lock_ms))
                        exposure = _camera_exposure_ms(cam)
                        raw, clocks = _cap_frames_at_camera_exposure(
                            cam, read, args.frames
                        )
                        frame = raw.mean(0)
                        attempt = 1
                        setting = _cap_locked_setting(label, exposure, raw, full_scale)
                        # 锁定模式没有阶梯读帧, 所以这里不伪造阶梯证据: 每帧的曝光
                        # 已在 row["frames"] 的时钟里逐帧记录, 「全程同一曝光」看那里
                        # 与 config.json 的 exposure_lock 块 (npz 里对应的单帧见
                        # _cap_record_dataset 的空列表兜底)。
                        exposure_clocks = []
                    else:
                        for attempt, steps in enumerate(budgets, start=1):
                            setting = adapt_exposure(
                                cam.reset_exposure_time,
                                probe_read,
                                start_ms=exposure,
                                floor_ms=floor,
                                ceiling_ms=ceiling,
                                full_scale=full_scale,
                                max_steps=steps,
                                ratio_bounds=EXPOSURE_RATIO_BOUNDS,
                                on_step=LightGuard(
                                    label=f"probe {label}", max_steps=steps
                                ).observe,
                            )
                            exposure = _camera_exposure_ms(cam)
                            raw, clocks = _cap_frames_at_camera_exposure(
                                cam, read, args.frames
                            )
                            frame = raw.mean(0)
                            if setting.status == "ok" and raw.max() < near_full_scale:
                                break
                            # 阶梯停在了接受带外 (clipped = 峰值达到量程饱和, dim = 到上限仍太暗)。
                            # 从阶梯**算好、但还没测过**的那一档接着走, 而不是把整条 lane
                            # 判死: 撞过头只是这一步跨度太大, 换一档就能回来。
                            if attempt < len(budgets):
                                logger.warning(
                                    f"{label}: exposure ladder ended {setting.status} "
                                    f"(measured {exposure:.5f} ms -> peak={setting.peak:.1f} "
                                    f"fraction={setting.fraction:.3f}, attempt={attempt}); "
                                    f"resuming at {float(setting.exposure_ms):.5f} ms with "
                                    f"{budgets[attempt]} steps"
                                )
                                exposure = float(setting.exposure_ms)
                    path = f"sample_{len(manifest):04d}.npz"
                    # 哈希先于落盘计算：manifest 里的布局契约就是即将写入 npz 的数组。
                    layout = panel_layout(panel, gray, grid, label)
                    _cap_record_dataset(args, exposure_frames, frame, gray, grid, panel, path, raw, samples, save_dataset, writer)
                    flat_frame_name, session_zero, x, y = _cap_spot_xy(args, exposure, flat_frame_name, frame, label, session_zero, slm_serial)
                    row = _cap_sample_row(attempt, clocks, exposure, exposure_clocks, flat_frame_name, label, live_prediction, path, raw, setting, split, x, y, full_scale=full_scale, layout=layout)
                    row.update(_cap_settle_row_fields(settle))
                    if locked_now:
                        # 强制锁定的出处也写进行内: 读某一行的人不必回查 config.json
                        # 就知道这个曝光不是阶梯选出来的, 而是被钉住的。
                        row["exposure_locked_ms"] = float(exposure)
                    manifest.append(row)
                    (args.out / "manifest.json").write_text(
                        json.dumps(manifest, indent=2), encoding="utf-8"
                    )
                    with (args.out / "capture_records.pkl").open("wb") as stream:
                        pickle.dump(manifest, stream, protocol=5)
                    logger.info(
                        f"{label}: exposure={exposure:.5f} peak={raw.max():.1f} spot=({x:.1f},{y:.1f}) {setting.status}"
                        f"{' (locked)' if locked_now else ''}"
                    )
                    if setting.status != "ok" or raw.max() >= near_full_scale:
                        where = (
                            "at its locked exposure (no ladder to back off)"
                            if locked_now
                            else f"after {attempt} ladder attempt(s)"
                        )
                        raise RuntimeError(
                            f"Unusable exposure for {label} {where}: "
                            f"exposure={exposure:.5f} ms peak={raw.max():.1f} "
                            f"status={setting.status}; data retained, releasing devices"
                        )
                    if lock_after_first and label == "reference_start":
                        # auto 锁在**首个探针的阶梯落定值**上: 参考帧已经在这个曝光
                        # 下拍完, 之后每条探针沿用同一个值。
                        lock_ms = float(exposure)
                        logger.info(
                            f"曝光锁: reference_start 落定 {lock_ms:.5f} ms, "
                            f"其后所有探针沿用同一曝光 (不再跑阶梯)"
                        )
            finally:
                slm.display_data(slm.create_phase_from_array(np.zeros((1200, 1920))))
                # 采集段结束(或异常退出)先排空后台落盘: 之后 fit 读的是内存
                # samples, 但进程退出前所有 npz 必须写全, 落盘失败在此汇总抛出。
                _drain_dataset_writes(writer)
        _cap_write_optical_probe(
            args, cam, ceiling, floor, flat_frame_name, lock_ms, lock_requested,
            slm_serial,
        )
        # 曝光阶梯落定 (相机还开着): 回读**生效**曝光并记住它 —— 这正是下一次同一条
        # 光路 `auto` 种子的来源。只在采集真的走完时记录: 阶梯没收住就没有可用曝光,
        # 记下来只会污染种子。记录本身best-effort, 绝不打断采集。
        effective_exposure = record_effective_exposure(
            cam,
            args.cam_id,
            exposure,
            source=exposure_source,
            backend=args.camera,
        )
        # 键名不能叫 `exposure_policy`: 那是 per_block / per_shape 的**配对曝光**策略
        # 字符串 (artifacts.py 与 validate.py 都按字符串读它)。这里记的是开场种子。
        config["exposure_seed_policy"] = {
            "source": exposure_source,
            "requested": getattr(args, "exposure_ms", None),
            "seed_ms": seed_exposure,
            "effective_ms": effective_exposure,
            "floor_ms": float(floor),
        }
        (args.out / "config.json").write_text(
            json.dumps(config, default=str, indent=2), encoding="utf-8"
        )
    _cap_write_done_stamp(args, early_stopped, len(manifest), slm_serial)
    return samples


def precheck_light(
    *,
    camera: str,
    cam_id: int,
    exposure_ms: str | float | None = None,
    label: str = "启动前光路检查",
    on_frame=None,
) -> dict:
    """开一次相机, 读少数几帧, 回答「这一路现在有没有光」。

    只给**跳过采集**的启动路径用 (``--model-dir`` 复用一份已拟合的模型)。正常
    路径里 :func:`capture` 已经在它自己打开的相机上做了同一件事 —— 同一实现
    :func:`ao_shaping.tools.slm.transfer.light_guard.verify_light`, 所以这里不再
    重复判据, 也不该被正常路径调用 (那会白开一次设备)。

    为什么跳过采集的路径需要它: 那份模型是在**原来那束光**上拟合的, 光路失效后
    继续用, 第一个变暗的读数要等到整形段第一块才出现, 而模型加载、目标与种子
    准备都已经跑完。这一步把坏光路挡在这些分钟级工作之前。

    面板上显示的是上一次会话留下的相位 —— 不影响「有没有光」的判定 (只影响光斑
    形状), 所以这里不为此再打开 SLM。

    Args:
        camera: ``daheng`` / ``sim`` 等相机类型。
        cam_id: 相机下标。
        exposure_ms: 开场曝光策略原值 (``auto`` / ``default`` / 正数毫秒, None=auto),
            与采集段同一个口径 —— 光检用的曝光档位不该和正式采集不一样。
        label: 写进异常的对象名。

    Returns:
        :func:`verify_light` 的判定字典 (已带实测数字)。

    Raises:
        OpticalPathInvalid: 每一档都只有噪声底。
    """
    from .hardware import opened_device, prepare_camera_sdk

    prepare_camera_sdk(camera)
    from ao_shaping.drivers.ccd.common import create_camera, get_camera_exposure_range
    from ao_shaping.utils.image.exposure_control import configured_daheng_exposure_limit

    seed_exposure = resolve_seed_exposure(exposure_ms, camera=camera, cam_id=cam_id)
    with opened_device(
        create_camera(
            camera,
            cam_id,
            **({} if seed_exposure is None else {"exposure_time_ms": seed_exposure}),
        )
    ) as cam:
        floor, ceiling = get_camera_exposure_range(cam)
        limit = configured_daheng_exposure_limit() if camera == "daheng" else 0
        if limit > 0:
            ceiling = min(ceiling, limit)

        def read():
            raw = np.asarray(cam.get_numpy_image(n_sample=1, skip_first=False))
            notify_frame(
                on_frame, frame_payload(frame=raw, label=label, phase="capture")
            )
            return raw

        return verify_light(
            read, exposure_setter(cam), floor_ms=floor, ceiling_ms=ceiling, label=label
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--ramp-periods", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--seed", type=int, default=102319)
    parser.add_argument("--exposure-max-steps", type=int, default=EXPOSURE_MAX_STEPS)
    parser.add_argument(
        "--exposure-ms",
        type=argparse_exposure_type("--exposure-ms"),
        default=AUTO_TOKEN,
        help="Seed exposure for the capture ladder (ms), not a fixed value: "
        "'auto' (default) reuses the last effective exposure recorded for this "
        "camera backend/id, falling back to 0.02; 'default' leaves the camera's "
        "own configured exposure untouched (the ladder starts from the read-back "
        "value); a positive number seeds the ladder at that many milliseconds.",
    )
    parser.add_argument(
        "--exposure-lock-ms",
        type=parse_exposure_lock,
        default=None,
        help="Lock every probe to one exposure (same-exposure re-acquisition): "
        "'auto' settles the exposure on the first probe (reference_start) with the "
        "normal ladder, then reuses that value for every later probe; a positive "
        "number locks all probes, reference included, to it and never runs the "
        "ladder. Omit for the historical per-probe ladder.",
    )
    parser.add_argument(
        "--save-dataset",
        dest="save_dataset",
        action="store_true",
        default=True,
        help="Write one sample_*.npz per probe (the standalone recorder's "
        "default). Off keeps the measurements in memory only.",
    )
    parser.add_argument(
        "--no-save-dataset",
        dest="save_dataset",
        action="store_false",
        help="Skip the per-probe npz files; the fit stage consumes the "
        "in-memory payload instead",
    )
    parser.add_argument(
        "--settle-n-stable",
        dest="settle_n_stable",
        type=int,
        default=SETTLE_N_STABLE,
        help="Consecutive agreeing readings the settle gate demands (frozen "
        "criterion default 3; docs/dev/frame_stability_criterion_frozen_20261203.md).",
    )
    parser.add_argument(
        "--settle-tol",
        dest="settle_tol",
        type=float,
        default=SETTLE_TOL,
        help="Relative agreement tolerance between settle readings (frozen "
        "default 0.02; peak/FWHM relative, centroid absolute).",
    )
    parser.add_argument(
        "--settle-max-wait-s",
        dest="settle_max_wait_s",
        type=float,
        default=SETTLE_MAX_WAIT_S,
        help="Cap on the wait for settle stability per phase write (frozen "
        "default 6.0 s); on expiry the probe is marked stable=false, not dropped.",
    )
    parser.add_argument(
        "--settle-discard",
        dest="settle_discard",
        type=int,
        default=SETTLE_DISCARD,
        help="Frames discarded before the first settle probe (frozen default 3). "
        "These are discarded probes: the args.frames mean frames are still taken.",
    )
    parser.add_argument(
        "--no-settle-gate",
        dest="settle_gate",
        action="store_false",
        default=True,
        help="Disable the settle gate entirely (historical behaviour: accept the "
        "mean frame right after the phase write, no settle verdict in the row).",
    )
    args = parser.parse_args()
    if args.frames < 2 or args.count < 6:
        parser.error("frames >= 2 and count >= 6 required")
    plan = [
        (label, split, list(grid.shape))
        for label, split, grid in probes(args.grid, args.count, args.seed)
    ]
    if args.execute:
        # 光路无光是实验系统上的预期状态, 不是缺陷: 只报实测数字, 退出码 3, 不打
        # traceback (与探针的 2、普通异常的 1 分开)。
        try:
            capture(args)
        except OpticalPathInvalid as exc:
            logger.error(exc.report())
            raise SystemExit(exc.exit_code) from None
        except DeviceOpenError as exc:
            logger.error(str(exc))
            raise SystemExit(exc.exit_code) from None
    else:
        logger.info(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
