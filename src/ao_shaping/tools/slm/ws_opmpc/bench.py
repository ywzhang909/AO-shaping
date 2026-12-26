"""WS-OPMPC 可复用台架适配器：真实硬件（Santec SLM-200 + Daheng ROI）与离线仿真台架。

本模块归属 ``tools/slm/ws_opmpc/`` 无界面工具层，**不依赖 ``gui/``**：
* 桌面控制台使用时通过可选 ``lease_acquire`` / ``lease_release`` 回调注入进程内 CCD 租约；
* CLI、自动化脚本与基准测试可直接实例化，无需 Qt；
* 严格遵守 ``docs/dev/hardware_discipline.md``：获取 ``DeviceLock``、SLM ``open()`` 后等待 2.5 s
  并调用 ``require_drive_board()``、关闭时逆序恢复全幅/归零 SLM/释放锁。
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.utils.image.offaxis_roi import FULL_SCALE, SAT_LEVEL
from ao_shaping.utils.slm.offaxis_calibration import (
    ENCODING_SCALE,
    FULL_H,
    FULL_W,
    PANEL_H,
    PANEL_W,
    Stage1Calibration,
)

__all__ = [
    "RealWSOPMPCBench",
    "SimulatedWSOPMPCBench",
    "WSOPMPCBenchProtocol",
    "validate_bench_geometry",
]

_SLOT_MIN = 2
_SLOT_MAX = 125


def validate_bench_geometry(bench: Any, shaper: OffAxisPhysicalShaper) -> None:
    """核对台架与本次会话在 eval/ctrl/fft/patch/psf 尺寸上的一致性（台架暴露该属性时）。"""
    expected_values: tuple[tuple[str, Any], ...] = (
        ("eval_size", (int(shaper.eval_w), int(shaper.eval_h))),
        ("ctrl_grid", int(shaper.ctrl_grid)),
        ("fft_size", int(shaper.fft_size)),
        ("patch_slm_px", int(shaper.patch_slm_px)),
        ("psf_sigma_px", float(shaper.psf_sigma_px)),
    )
    for name, want in expected_values:
        got = getattr(bench, name, None)
        if got is None:
            continue
        got_norm: Any = (int(got[0]), int(got[1])) if isinstance(want, tuple) else type(want)(got)
        same = abs(got_norm - want) <= 1e-6 if isinstance(want, float) else got_norm == want
        if not same:
            raise ValueError(f"台架 {name} 与会话尺寸不一致: bench={got_norm} session={want}")


def _save_gray_csv(gray: np.ndarray | None, path: str | Path) -> Path:
    """把最近一次下发给 SLM 的灰度写为 CSV（Santec 格式，可由 load_gray_from_csv 回读）。"""
    if gray is None:
        raise RuntimeError("尚未向 SLM 下发任何相位，无法导出当前相位")
    from ao_shaping.drivers.slm.santec.driver import Santec

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Santec.save_gray_to_csv(np.asarray(gray, dtype=np.uint16), str(target))
    return target


class WSOPMPCBenchProtocol(Protocol):
    """硬件与仿真台架统一协议，使核心闭环会话与物理驱动解耦。"""

    @property
    def roi_size(self) -> tuple[int, int]: ...

    @property
    def exposure_ms(self) -> float: ...

    def open(self) -> None: ...

    def release_camera(self) -> None: ...

    def reacquire_camera(self) -> None: ...

    def close(self, keep_phase: bool = False) -> None: ...

    def push_and_grab(
        self,
        gray_u16: np.ndarray,
        *,
        settle_s: float,
        discard_frames: int,
        n_avg: int = 1,
    ) -> np.ndarray: ...

    def grab_current(self) -> np.ndarray: ...

    def current_gray(self) -> np.ndarray | None: ...

    def save_current_phase(self, path: str | Path) -> Path: ...

    def set_exposure_ms(self, exposure_ms: float) -> float: ...

    def tune_exposure(
        self, test_gray_u16: np.ndarray, target_lo: int = 1200, target_hi: int = 3000
    ) -> float: ...


class RealWSOPMPCBench:
    """真实 Santec SLM-200 + Daheng MER2-507-23GM NIR 离轴硬件 ROI 台架（流水线优化版）。"""

    def __init__(
        self,
        calibration: Stage1Calibration,
        *,
        slm_number: int = 1,
        cam_id: int = 0,
        wavelength_nm: int = 1064,
        post_acquire_delay_s: int = 0,
        lock_timeout_s: int = 30,
        lease_acquire: Callable[[str, int], bool] | None = None,
        lease_release: Callable[[str, int], None] | None = None,
        roi_size: tuple[int, int] | None = None,
    ) -> None:
        if roi_size is not None:
            calibration = calibration.with_roi(roi_size)
        self._cal = calibration
        self._slm_number = int(slm_number)
        self._cam_id = int(cam_id)
        self._wavelength_nm = int(wavelength_nm)
        self._post_acquire_delay_s = max(0, int(post_acquire_delay_s))
        self._lock_timeout_s = max(1, int(lock_timeout_s))
        self._lease_acquire = lease_acquire
        self._lease_release = lease_release

        self._lock: Any = None
        self._cam: Any = None
        self._slm: Any = None
        self._lease_held = False
        self._roi_changed = False
        self._requested_roi_size: tuple[int, int] = (
            int(calibration.roi_size[0]),
            int(calibration.roi_size[1]),
        )
        self._actual_roi_size: tuple[int, int] = calibration.roi_size
        self._exposure_ms: float = calibration.recommended_start_exposure_ms
        self._last_slot: int = _SLOT_MIN
        self._last_gray: np.ndarray | None = None

    @property
    def roi_size(self) -> tuple[int, int]:
        return self._actual_roi_size

    @property
    def exposure_ms(self) -> float:
        return self._exposure_ms

    def _next_memory_slot(self) -> int:
        nxt = self._last_slot + 1
        if nxt > _SLOT_MAX or nxt < _SLOT_MIN:
            nxt = _SLOT_MIN
        self._last_slot = nxt
        return nxt

    def open(self) -> None:
        from ao_shaping.drivers.ccd.common import create_camera
        from ao_shaping.drivers.slm.santec import Santec
        from ao_shaping.tools.kernels.device_mutex import DeviceLock, find_device_using_processes

        if self._lease_acquire is not None:
            if not self._lease_acquire("daheng", self._cam_id):
                raise RuntimeError(
                    f"Daheng 相机 #{self._cam_id} 正被当前进程其他视图占用，请先关闭后再启动闭环。"
                )
            self._lease_held = True

        try:
            lock = DeviceLock.default("bench")
            t0 = time.monotonic()
            if not lock.acquire(timeout=self._lock_timeout_s):
                raise RuntimeError("等待台架设备锁超时，可能有其他采集脚本正在占用设备。")
            self._lock = lock
            waited = time.monotonic() - t0
            delay = max(self._post_acquire_delay_s, 210 if waited > 0.5 else 0)
            if delay > 0:
                logger.info("WS-OPMPC 持锁冷却 {} s（保护 SLM 驱动板开关间隔）", delay)
                time.sleep(delay)

            others = [
                p.pid for p in find_device_using_processes(exclude_pids=(os.getpid(), os.getppid()))
            ]
            if others:
                raise RuntimeError(f"检测到其他进程正在占用台架设备: pids={others}")

            cam = create_camera(
                "daheng",
                self._cam_id,
                exposure_time_ms=self._exposure_ms,
                bit_depth=12,
            )
            self._open_camera_and_roi(cam)

            slm = Santec(slm_number=self._slm_number, wavelength=self._wavelength_nm, video_mode=0)
            slm.open()
            self._slm = slm
            time.sleep(2.5)
            drive_id = slm.require_drive_board()
            try:
                cur_slot = slm.get_displayed_memory_number()
                if isinstance(cur_slot, int) and _SLOT_MIN <= cur_slot <= _SLOT_MAX:
                    self._last_slot = cur_slot
            except Exception:  # policy: grayscale 模式下无活动槽位，退回默认起始槽
                self._last_slot = _SLOT_MIN

            logger.info(
                "WS-OPMPC 硬件已打开: CCD={}, SLM #{} driveboard={}, init_slot={}",
                cam.serial_number,
                self._slm_number,
                drive_id,
                self._last_slot,
            )
        except Exception:
            self.close()
            raise

    @property
    def roi_center(self) -> tuple[int, int]:
        return self._cal.roi_center

    def _matches_offset_grid(self, cam: Any, center: tuple[int, int]) -> bool:
        """只接受大恒驱动按设备步长向下对齐的偏移，越界或未知步长仍拒绝。"""
        device = getattr(cam, "cam", None)
        if device is None:
            return False
        for i, feature in enumerate((device.OffsetX, device.OffsetY)):
            bounds = feature.get_range()
            half = self._requested_roi_size[i] // 2
            offset = self._cal.roi_center[i] - half
            if not bounds or not bounds["min"] <= offset <= bounds["max"]:
                return False
            actual = center[i] - half
            step = int(bounds.get("inc", 1))
            if not 0 <= offset - actual < step or (actual - bounds["min"]) % step:
                return False
        return True

    def _open_camera_and_roi(self, cam: Any) -> None:
        """打开相机并按标定 ROI 配置窗口，回读校验（供 open() 与 reacquire_camera() 复用）。"""
        cam.open()
        self._cam = cam
        actual_size, actual_center = cam.reset_window(
            center=self._cal.roi_center,
            size=self._cal.roi_size,
        )
        self._roi_changed = True
        self._actual_roi_size = (int(actual_size[0]), int(actual_size[1]))
        expected_center = self._cal.roi_center
        if self._actual_roi_size != self._requested_roi_size or (
            actual_center != expected_center and not self._matches_offset_grid(cam, actual_center)
        ):
            raise RuntimeError(
                f"相机 ROI 回读与配置不一致: 请求 {self._requested_roi_size}@{expected_center}，"
                f"实际 {self._actual_roi_size}@({int(actual_center[0])}, {int(actual_center[1])})"
            )
        self._cal = self._cal.with_roi(self._actual_roi_size, roi_center=actual_center)
        self._exposure_ms = float(cam.get_exposure_time_ms())
        logger.info("WS-OPMPC 硬件 ROI 生效: {} @ {}", actual_size, actual_center)

    def release_camera(self) -> None:
        """仅释放相机与进程内 CCD 租约，保留 DeviceLock 与 SLM 不动。

        供暂停点调用，让 beam quality 光束分析页可复用相机；SLM 保持打开、
        相位不动，避免 0 级光斑把整形图案冲掉。
        """
        if self._cam is None:
            return
        if self._roi_changed:
            try:
                self._cam.reset_window(center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H))
            except Exception as exc:  # policy: 分层兜底，继续释放相机与租约
                logger.warning("释放相机前恢复全幅失败: {}", exc)
            finally:
                self._roi_changed = False
        try:
            self._cam.close()
        except Exception as exc:  # policy: 关闭失败仍释放租约
            logger.warning("关闭相机失败: {}", exc)
        finally:
            self._cam = None
        if self._lease_held and self._lease_release is not None:
            try:
                self._lease_release("daheng", self._cam_id)
            except Exception as exc:  # policy: 租约释放失败仅记日志
                logger.warning("释放 CCD 租约失败: {}", exc)
            finally:
                self._lease_held = False
        logger.info("WS-OPMPC 已释放相机与 CCD 租约，SLM 与 DeviceLock 保持不变")

    def reacquire_camera(self) -> None:
        """重新获取 CCD 租约、打开相机并按当前曝光与标定 ROI 恢复，异常时回滚。"""
        if self._cam is not None:
            return
        from ao_shaping.drivers.ccd.common import create_camera

        if self._lease_acquire is not None:
            if not self._lease_acquire("daheng", self._cam_id):
                raise RuntimeError(
                    f"Daheng 相机 #{self._cam_id} 无法重获租约，可能仍被其他视图占用。"
                )
            self._lease_held = True
        cam = create_camera(
            "daheng",
            self._cam_id,
            exposure_time_ms=self._exposure_ms,
            bit_depth=12,
        )
        try:
            self._open_camera_and_roi(cam)
        except Exception:
            # 回滚：复位状态、关闭相机并释放租约，不留残留资源
            if self._cam is cam:
                try:
                    self.release_camera()
                except Exception:  # policy: 回滚阶段不再抛
                    self._cam = None
                    self._roi_changed = False
            else:
                try:
                    cam.close()
                except Exception:  # policy: 回滚阶段不再抛
                    pass
            if self._lease_held and self._lease_release is not None:
                try:
                    self._lease_release("daheng", self._cam_id)
                except Exception:  # policy: 回滚阶段不再抛
                    pass
                self._lease_held = False
            raise
        logger.info("WS-OPMPC 已重获相机与 CCD 租约，恢复曝光 {} ms、ROI {}", self._exposure_ms, self._actual_roi_size)

    def close(self, keep_phase: bool = False) -> None:
        flat_gray = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
        if self._cam is not None and self._roi_changed:
            try:
                self._cam.reset_window(center=(FULL_W // 2, FULL_H // 2), size=(FULL_W, FULL_H))
            except Exception as exc:  # policy: 分层兜底，继续释放其余资源
                logger.warning("恢复相机全幅失败: {}", exc)
            finally:
                self._roi_changed = False

        if self._slm is not None:
            # keep_phase=True 时不写 flat_gray 归零，SLM 相位保持不动；仍关闭 SLM 连接
            if not keep_phase:
                try:
                    slot = self._next_memory_slot()
                    self._slm.display_data(flat_gray, wait_time_s=0.0, memory_number=slot)
                except Exception as exc:  # policy: 归零失败仍须关闭 SLM
                    logger.warning("关闭前归零 SLM 失败: {}", exc)
            try:
                self._slm.close()
            except Exception as exc:  # policy: 关闭失败继续释放相机与锁
                logger.warning("关闭 SLM 失败: {}", exc)
            finally:
                self._slm = None

        if self._cam is not None:
            try:
                self._cam.close()
            except Exception as exc:  # policy: 关闭失败继续释放锁
                logger.warning("关闭相机失败: {}", exc)
            finally:
                self._cam = None

        if self._lock is not None:
            try:
                self._lock.release()
            except Exception as exc:  # policy: 释放锁失败记日志并释放租约
                logger.warning("释放台架设备锁失败: {}", exc)
            finally:
                self._lock = None

        if self._lease_held:
            if self._lease_release is not None:
                self._lease_release("daheng", self._cam_id)
            self._lease_held = False

    def set_exposure_ms(self, exposure_ms: float) -> float:
        if self._cam is None:
            raise RuntimeError("相机未打开")
        actual = float(self._cam.reset_exposure_time(float(exposure_ms)))
        self._exposure_ms = float(self._cam.get_exposure_time_ms())
        return actual

    def push_phase(self, gray_u16: np.ndarray) -> float:
        """向 SLM 轮换槽位下发灰度图并返回切换完成时刻的单调时间戳（供并行重叠等待）。"""
        if self._slm is None:
            raise RuntimeError("SLM 未打开")
        slot = self._next_memory_slot()
        self._slm.display_data(gray_u16, wait_time_s=0.0, memory_number=slot)
        self._last_gray = np.array(gray_u16, dtype=np.uint16, copy=True)
        return time.perf_counter()

    def current_gray(self) -> np.ndarray | None:
        """最近一次成功下发到 SLM 的灰度图副本；尚未下发时为 None。"""
        return None if self._last_gray is None else self._last_gray.copy()

    def save_current_phase(self, path: str | Path) -> Path:
        """导出当前（最近一次下发）SLM 灰度相位到 CSV 文件。"""
        return _save_gray_csv(self._last_gray, path)

    def grab_after_settle(
        self,
        t_display_done: float,
        *,
        settle_s: float,
        discard_frames: int,
        n_avg: int = 1,
    ) -> np.ndarray:
        """精确补足 ``t_display_done + settle_s`` 剩余等待后，丢帧并采集 ROI 帧。"""
        if self._cam is None:
            raise RuntimeError("相机未打开")
        if settle_s > 0.0:
            remaining = (float(t_display_done) + float(settle_s)) - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)
        for _ in range(max(0, int(discard_frames))):
            self._cam.get_numpy_image(n_sample=1, skip_first=False)
        return self.grab_current(n_avg=n_avg)

    def push_and_grab(
        self,
        gray_u16: np.ndarray,
        *,
        settle_s: float,
        discard_frames: int,
        n_avg: int = 1,
    ) -> np.ndarray:
        if self._slm is None or self._cam is None:
            raise RuntimeError("SLM 或相机未打开")
        t_disp = self.push_phase(gray_u16)
        return self.grab_after_settle(
            t_disp,
            settle_s=settle_s,
            discard_frames=discard_frames,
            n_avg=n_avg,
        )

    def grab_current(self, n_avg: int = 1) -> np.ndarray:
        if self._cam is None:
            raise RuntimeError("相机未打开")
        n = max(1, int(n_avg))
        if n == 1:
            return np.asarray(self._cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.uint16)
        acc = np.asarray(self._cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.float32)
        for _ in range(n - 1):
            acc += np.asarray(self._cam.get_numpy_image(n_sample=1, skip_first=False), dtype=np.float32)
        return np.clip(np.round(acc / float(n)), 0, FULL_SCALE).astype(np.uint16)

    def tune_exposure_and_grab(
        self,
        test_gray_u16: np.ndarray,
        *,
        settle_s: float = 0.12,
        discard_frames: int = 1,
        target_lo: int = 1200,
        target_hi: int = 3000,
    ) -> tuple[float, np.ndarray]:
        """仅推送 1 次 SLM 相位并快速定档无饱和曝光，直接返回定档后的有效 ROI 帧。"""
        t_disp = self.push_phase(test_gray_u16)
        fr = self.grab_after_settle(t_disp, settle_s=settle_s, discard_frames=discard_frames, n_avg=1)
        cur_ms = self._exposure_ms
        for _ in range(7):
            pk = int(fr.max())
            sat = int(np.count_nonzero(fr >= FULL_SCALE))
            if sat == 0 and target_lo <= pk <= target_hi:
                return self._exposure_ms, fr
            if sat > 0 or pk >= SAT_LEVEL:
                nxt = max(0.020, cur_ms * 0.45)
            elif pk > target_hi:
                nxt = max(0.020, cur_ms * (2200.0 / pk))
            else:
                nxt = min(25.0, cur_ms * (2200.0 / max(pk, 25)))
            if abs(nxt - cur_ms) < 0.002:
                return self._exposure_ms, fr
            self.set_exposure_ms(nxt)
            cur_ms = self._exposure_ms
            fr = self.grab_current(n_avg=1)
        return self._exposure_ms, fr

    def tune_exposure(
        self, test_gray_u16: np.ndarray, target_lo: int = 1200, target_hi: int = 3000
    ) -> float:
        exp_ms, _ = self.tune_exposure_and_grab(
            test_gray_u16,
            target_lo=target_lo,
            target_hi=target_hi,
        )
        return exp_ms


class SimulatedWSOPMPCBench:
    """离屏仿真台架（带真实量级的静像差、照明倾斜与读出噪声，支持可选硬件延迟仿真）。"""

    def __init__(
        self,
        calibration: Stage1Calibration,
        *,
        device: str | None = None,
        seed: int = 20261223,
        simulated_slm_write_s: float = 0.0,
        roi_size: tuple[int, int] | None = None,
        eval_size: tuple[int, int] | None = None,
        ctrl_grid: int = 256,
        fft_size: int = 512,
        patch_slm_px: int | None = None,
        psf_sigma_px: float = 1.5,
    ) -> None:
        if roi_size is not None:
            calibration = calibration.with_roi(roi_size)
        self._cal = calibration
        self._shaper = OffAxisPhysicalShaper(
            calibration,
            ctrl_grid=ctrl_grid,
            fft_size=fft_size,
            device=device,
            use_cuda_graph=False,
            eval_size=eval_size,
            patch_slm_px=patch_slm_px,
            psf_sigma_px=psf_sigma_px,
        )
        self._shaper.aberration_coeffs = torch.tensor(
            [0.35, -0.25, 0.20, 0.15, -0.10],
            dtype=torch.float32,
            device=self._shaper.device,
        )
        tilt = torch.clamp(
            1.0 + 0.30 * self._shaper.xn_t - 0.25 * self._shaper.yn_t,
            0.3,
            1.7,
        )
        self._shaper.amp_t = self._shaper.amp_t * tilt
        self._rng = np.random.default_rng(seed)
        self._simulated_slm_write_s = max(0.0, float(simulated_slm_write_s))
        self._exposure_ms = 3.2
        self._last_frame = np.full((calibration.roi_size[1], calibration.roi_size[0]), 15, dtype=np.uint16)
        self._pending_gray: np.ndarray | None = None
        self._last_gray: np.ndarray | None = None
        self._opened = False
        self.push_count = 0

    @property
    def roi_size(self) -> tuple[int, int]:
        return self._cal.roi_size

    @property
    def eval_size(self) -> tuple[int, int]:
        return (int(self._shaper.eval_w), int(self._shaper.eval_h))

    @property
    def ctrl_grid(self) -> int:
        return int(self._shaper.ctrl_grid)

    @property
    def fft_size(self) -> int:
        return int(self._shaper.fft_size)

    @property
    def patch_slm_px(self) -> int:
        return int(self._shaper.patch_slm_px)

    @property
    def psf_sigma_px(self) -> float:
        return float(self._shaper.psf_sigma_px)

    @property
    def exposure_ms(self) -> float:
        return self._exposure_ms

    def open(self) -> None:
        self._opened = True

    def release_camera(self) -> None:
        """仿真台架无真实相机，空操作。"""

    def reacquire_camera(self) -> None:
        """仿真台架无真实相机，空操作。"""

    def close(self, keep_phase: bool = False) -> None:
        self._opened = False

    def set_exposure_ms(self, exposure_ms: float) -> float:
        self._exposure_ms = float(np.clip(exposure_ms, 0.02, 25.0))
        return self._exposure_ms

    @torch.no_grad()
    def _extract_ctrl_phase(self, gray_u16: np.ndarray) -> torch.Tensor:
        two_pi = float(2.0 * np.pi)
        sh = self._shaper
        sub_gray = gray_u16[sh._sy0 : sh._sy1, sh._sx0 : sh._sx1]
        sub_rad = torch.from_numpy(sub_gray.astype(np.float32)).to(sh.device) * (two_pi / ENCODING_SCALE)
        sub_carrier = sh.panel_carrier_t[sh._sy0 : sh._sy1, sh._sx0 : sh._sx1]
        ctrl_sub = torch.remainder(sub_rad - sub_carrier, two_pi)
        patch = torch.zeros((sh.patch_slm_px, sh.patch_slm_px), dtype=torch.float32, device=sh.device)
        patch[sh._py0_l : sh._py1_l, sh._px0_l : sh._px1_l] = ctrl_sub
        g = sh.ctrl_grid
        cs = torch.stack((torch.cos(patch), torch.sin(patch)), dim=0)[None]
        cs_g = F.interpolate(cs, size=(g, g), mode="area")[0]
        return torch.atan2(cs_g[1], cs_g[0]) * sh.mask_t

    @torch.no_grad()
    def _render_frame(self, gray_u16: np.ndarray) -> np.ndarray:
        ctrl_p = self._extract_ctrl_phase(gray_u16)
        i128 = self._shaper.forward_roi_128(ctrl_p)
        rh, rw = self._cal.roi_size[1], self._cal.roi_size[0]
        i_full = (
            F.interpolate(i128[None, None], size=(rh, rw), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        )
        scale = 2400.0 * (self._exposure_ms / 3.2) / max(float(i_full.max()), 1e-12)
        noise = self._rng.normal(0.0, 1.5, size=(rh, rw))
        frame = np.clip(np.round(15.0 + i_full * scale + noise), 0, FULL_SCALE).astype(np.uint16)
        self._last_frame = frame
        return frame

    def push_phase(self, gray_u16: np.ndarray) -> float:
        self.push_count += 1
        self._pending_gray = gray_u16.copy()
        self._last_gray = self._pending_gray.copy()
        if self._simulated_slm_write_s > 0.0:
            time.sleep(self._simulated_slm_write_s)
        return time.perf_counter()

    def current_gray(self) -> np.ndarray | None:
        """最近一次下发到仿真 SLM 的灰度图副本；尚未下发时为 None。"""
        return None if self._last_gray is None else self._last_gray.copy()

    def save_current_phase(self, path: str | Path) -> Path:
        """导出当前（最近一次下发）仿真 SLM 灰度相位到 CSV 文件。"""
        return _save_gray_csv(self._last_gray, path)

    def grab_after_settle(
        self,
        t_display_done: float,
        *,
        settle_s: float,
        discard_frames: int,
        n_avg: int = 1,
    ) -> np.ndarray:
        _ = (discard_frames, n_avg)
        if settle_s > 0.0:
            rem = (float(t_display_done) + float(settle_s)) - time.perf_counter()
            if rem > 0.0:
                time.sleep(rem)
        assert self._pending_gray is not None
        return self._render_frame(self._pending_gray)

    def push_and_grab(
        self,
        gray_u16: np.ndarray,
        *,
        settle_s: float,
        discard_frames: int,
        n_avg: int = 1,
    ) -> np.ndarray:
        t_disp = self.push_phase(gray_u16)
        return self.grab_after_settle(
            t_disp,
            settle_s=settle_s,
            discard_frames=discard_frames,
            n_avg=n_avg,
        )

    def grab_current(self, n_avg: int = 1) -> np.ndarray:
        n = max(1, int(n_avg))
        noise = self._rng.normal(0.0, 1.5 / np.sqrt(float(n)), size=self._last_frame.shape)
        return np.clip(np.round(self._last_frame.astype(np.float64) + noise), 0, FULL_SCALE).astype(np.uint16)

    def tune_exposure_and_grab(
        self,
        test_gray_u16: np.ndarray,
        *,
        settle_s: float = 0.0,
        discard_frames: int = 0,
        target_lo: int = 1200,
        target_hi: int = 3000,
    ) -> tuple[float, np.ndarray]:
        _ = (target_lo, target_hi)
        self._exposure_ms = 3.2
        fr = self.push_and_grab(test_gray_u16, settle_s=settle_s, discard_frames=discard_frames, n_avg=1)
        return self._exposure_ms, fr

    def tune_exposure(
        self, test_gray_u16: np.ndarray, target_lo: int = 1200, target_hi: int = 3000
    ) -> float:
        exp_ms, _ = self.tune_exposure_and_grab(test_gray_u16, target_lo=target_lo, target_hi=target_hi)
        return exp_ms
