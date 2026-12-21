"""SLM 开环整形页的无 Qt 控制器核心（Qt 桌面外壳页 ③）。

为什么单独成模块
----------------
Streamlit 的多 SLM 控制器（:mod:`ao_shaping.gui.slm.multi_slm_controller`）把
设备扫描 / 连接 / 波长 / 模式 / Pattern Shift / 波前矫正 / 三层叠加 / CSV 相位 /
A-B 周期切换 / 保存配置与相位等整条操作链写进了 ``st.session_state`` 与回调里。
Qt 桌面页不能用 Streamlit 会话，但也不该重写这套操作逻辑——本模块把同一套
操作封成可注入替身的控制器对象，设备方法一律复用驱动现有接口。

叠加层为什么临时替换 ``bench_settings.st``
------------------------------------------
三层发送叠加（离焦 / 载波 / 底相位）的真值唯一来源是
:func:`ao_shaping.gui.slm.bench_settings.build_send_overlay`，它按
``st.session_state`` 的约定键名现算 ``PhaseOverlay``。若在桌面端重写一遍读取
逻辑，两边会各自漂移。因此 :meth:`OpenLoopSlmController.apply_overlays` 在锁
保护下把一个短命的 :class:`_SessionStateShim` 包进
``SimpleNamespace(session_state=shim)``，临时替换 ``bench_settings.st`` 后**真正
调用** ``build_send_overlay(prefix, handle)``，并在 ``finally`` 里恢复原对象；
即使构建抛异常也不会把模块级 ``st`` 留在替身状态。

CCD 状态为什么不主动探测
------------------------
Streamlit 的 ``_scan_camera_status`` 会通过大恒 discovery 逐个 ``open_device_by_sn``
再关闭；桌面页的 CCD 句柄是独占资源（由 CCD 实时画面帧源经 ``ccd_lease`` 租用），
为了“刷新状态”去抢一次句柄会与正在采集的帧源冲突。因此缺省扫描返回保守占位
``[{"name": "大恒相机", "status": "未探测"}]``，真实探测注入
``camera_scan_fn``，``ccd_lease`` 的状态由页面只读展示。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.drivers.slm.santec import Santec, VideoMode, describe_santec_error
from ao_shaping.drivers.slm.santec.probe import probe_slm
from ao_shaping.drivers.slm.santec.wavefront_correction import WavefrontCorrection
from ao_shaping.gui.slm import bench_settings
from ao_shaping.gui.utils.phase_overlay import (
    OverlaidSantec,
    apply_overlays_to_handle,
)

__all__ = [
    "DeviceInfo",
    "OpenLoopSlmController",
    "OpenLoopSlmState",
]

#: 模块级锁：``bench_settings.st`` 是进程级单例，多个控制器并发换替身时必须串行。
_ST_SWAP_LOCK = threading.RLock()

#: ``pop`` 默认值哨兵（区分“没有默认值”与默认值为 ``None``）。
_MISSING = object()

def _default_handle_factory(slm_number: int) -> Any:
    """缺省句柄工厂：创建真实的 :class:`Santec` 驱动对象（尚未 open）。"""
    return Santec(slm_number=slm_number)


def _default_camera_scan() -> list[dict[str, Any]]:
    """保守离线占位。真实探测点在 Streamlit ``_scan_camera_status``（大恒 discovery）。

    桌面端不主动打开 CCD 只是为了查状态：相机句柄独占，保存给页面帧源（经
    ``ccd_lease`` 租用）。需要精确状态时注入 ``camera_scan_fn``。
    """
    return [{"name": "大恒相机", "status": "未探测"}]


def _format_error(exc: BaseException) -> str:
    """把驱动/替身异常转成面向操作员的中文说明（带错误码时附处理建议）。"""
    return describe_santec_error(exc)


class _SessionStateShim:
    """``st.session_state`` 的最小替身：仅供 bench_settings 的纯读取函数使用。

    需要的是 ``.get`` / 下标 / ``in`` / ``pop`` 等字典语义。这里不依赖 Streamlit，
    线程内短命存在，生命周期由 :func:`_bench_session_scope` 管理。
    """

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = dict(initial or {})

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def pop(self, key: str, default: Any = _MISSING) -> Any:
        if default is _MISSING:
            return self._data.pop(key)
        return self._data.pop(key, default)

    def setdefault(self, key: str, default: Any = None) -> Any:
        return self._data.setdefault(key, default)

    def keys(self) -> Any:
        return self._data.keys()

    def items(self) -> Any:
        return self._data.items()

    def values(self) -> Any:
        return self._data.values()

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._data.update(*args, **kwargs)

    def clear(self) -> None:
        self._data.clear()

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


@contextmanager
def _bench_session_scope(state_data: dict[str, Any]) -> Iterator[_SessionStateShim]:
    """临时把 ``bench_settings.st`` 换成带 shim ``session_state`` 的命名空间。

    在 ``finally`` 中恢复原对象；内部持模块级锁，多个控制器并发替换时不会互相
    看到对方的替身。
    """
    shim = _SessionStateShim(state_data)
    with _ST_SWAP_LOCK:
        previous = bench_settings.st
        bench_settings.st = SimpleNamespace(session_state=shim)
        try:
            yield shim
        finally:
            bench_settings.st = previous


@dataclass
class DeviceInfo:
    """设备扫描结果（供页面设备下拉框展示）。"""

    number: int
    serial: str = ""
    description: str = ""
    occupied: bool = False


@dataclass
class OpenLoopSlmState:
    """开环整形页的可编辑状态（页面直接改字段，读取用 snapshot()）。"""

    slm_number: int = 1
    handle: Any | None = None
    connected: bool = False
    wavelength: int = 1064
    mode: str = "内存模式"
    panel_size: tuple[int, int] = (1920, 1200)
    bits: int = 10
    shift_x: int = 0
    shift_y: int = 0
    correction_enabled: bool = True
    defocus_enabled: bool = False
    defocus_focal_mm: float = -9999.0  # 哨兵=自动
    defocus_amount: float = 0.0
    #: 最近一次聚焦探测结果（``best_focal_mm`` 供「用推荐值」读取）。
    focus_probe: dict[str, Any] | None = None
    blaze_enabled: bool = False
    blaze_period_px: int = -1
    blaze_direction: str = "vertical"
    pupil_center: str = "960,690"
    overlay_base: bool = False
    base_phase: np.ndarray | None = None
    phase_a: np.ndarray | None = None
    phase_b: np.ndarray | None = None
    toggle_freq_hz: float = 1.0
    toggle_active: bool = False


class OpenLoopSlmController:
    """SLM 开环整形操作控制器（无 Qt / 无 Streamlit 会话，可注入设备替身）。"""

    def __init__(
        self,
        slm_number: int = 1,
        *,
        handle_factory: Callable[[int], Any] | None = None,
        probe_fn: Callable[[int], dict | None] | None = None,
        camera_scan_fn: Callable[[], list[dict]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._state = OpenLoopSlmState(slm_number=int(slm_number))
        self._handle_factory = handle_factory or _default_handle_factory
        self._probe_fn = probe_fn or probe_slm
        self._camera_scan_fn = camera_scan_fn or _default_camera_scan
        self._displayed_memory: int | None = None
        self._correction_path: Path | None = None
        self.on_toggle_error: Callable[[str], None] | None = None
        self._toggle_stop: threading.Event | None = None
        self._toggle_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # 只读视图
    # ------------------------------------------------------------------
    @property
    def state(self) -> OpenLoopSlmState:
        """返回内部状态对象（页面可改字段）；只读读取请用 :meth:`snapshot`。"""
        return self._state

    def snapshot(self) -> dict[str, Any]:
        """线程安全的只读快照：标量字段 + displayed_memory/correction_path。

        数组字段只返回形状/dtype 元信息（不泄漏可变 ndarray 引用）。
        """
        with self._lock:
            s = self._state

            def _array_meta(arr: np.ndarray | None) -> dict[str, Any] | None:
                if arr is None:
                    return None
                return {"shape": tuple(int(v) for v in arr.shape), "dtype": str(arr.dtype)}

            return {
                "slm_number": int(s.slm_number),
                "connected": bool(s.connected),
                "has_handle": s.handle is not None,
                "wavelength": int(s.wavelength),
                "mode": str(s.mode),
                "bits": s.bits,
                "panel_size": (int(s.panel_size[0]), int(s.panel_size[1])),
                "pixel_pitch_um": float(getattr(s.handle, "Pitch_um", 8.0))
                if s.handle is not None
                else 8.0,
                "shift_x": int(s.shift_x),
                "shift_y": int(s.shift_y),
                "correction_enabled": bool(s.correction_enabled),
                "defocus_enabled": bool(s.defocus_enabled),
                "defocus_focal_mm": float(s.defocus_focal_mm),
                "defocus_amount": float(s.defocus_amount),
                "blaze_enabled": bool(s.blaze_enabled),
                "blaze_period_px": int(s.blaze_period_px),
                "blaze_direction": str(s.blaze_direction),
                "pupil_center": str(s.pupil_center),
                "overlay_base": bool(s.overlay_base),
                "base_phase": _array_meta(s.base_phase),
                "phase_a": _array_meta(s.phase_a),
                "phase_b": _array_meta(s.phase_b),
                "toggle_freq_hz": float(s.toggle_freq_hz),
                "toggle_active": bool(s.toggle_active),
                "displayed_memory": self._displayed_memory,
                "correction_path": str(self._correction_path)
                if self._correction_path is not None
                else None,
            }

    # ------------------------------------------------------------------
    # 扫描
    # ------------------------------------------------------------------
    def scan_devices(self, max_slms: int = 8) -> list[DeviceInfo]:
        """扫描 1..max_slms 号 SLM 设备；本控制器本地已连接的槽位直接列出。

        每个设备走注入的 ``probe_fn``（缺省 :func:`probe_slm`）。单个探针失败只
        告警并跳过该槽位，不中断整轮扫描；探针为空即无设备。
        """
        limit = int(max_slms)
        devices: list[DeviceInfo] = []
        with self._lock:
            local_num = int(self._state.slm_number) if self._state.connected else None
            local_handle = self._state.handle
            local_serial = ""
            if local_handle is not None:
                serial = getattr(local_handle, "_serial_number", None) or getattr(
                    local_handle, "serial_number", None
                )
                local_serial = str(serial) if serial else ""
            local_open = local_handle is not None and self._is_open(local_handle)

        for number in range(1, limit + 1):
            if local_num == number:
                devices.append(
                    DeviceInfo(
                        number=number,
                        serial=local_serial,
                        description="已连接",
                        occupied=bool(local_open),
                    )
                )
                continue
            try:
                info = self._probe_fn(number)
            except Exception as exc:  # policy: 单槽位探针失败（SDK 挂起/异常）只跳过该槽，不阻断整表扫描
                logger.warning("探测 SLM {} 失败: {}", number, exc)
                continue
            if not info:
                continue
            occupied = bool(info.get("in_use", False))
            number_out = int(info.get("slm_number", number))
            serial_out = str(info.get("serial") or "")
            description = str(
                info.get("description")
                or info.get("status")
                or ("使用中" if occupied else "未连接")
            )
            devices.append(
                DeviceInfo(
                    number=number_out,
                    serial=serial_out,
                    description=description,
                    occupied=occupied,
                )
            )
        return devices

    def scan_camera_status(self) -> list[dict]:
        """返回相机状态行；缺省保守占位，真实探测注入 ``camera_scan_fn``。

        Qt 侧不主动打开 CCD 探测：相机句柄独占，由实时画面帧源经 ``ccd_lease``
        申请；页面只读展示租约状态，避免为了“刷新状态”抢占正在采集的相机。
        """
        try:
            return list(self._camera_scan_fn())
        except Exception as exc:  # policy: 探测失败不能伪装成“无相机”，中文原因上抛给页面显示
            logger.warning("刷新相机状态失败: {}", exc)
            raise RuntimeError(f"刷新相机状态失败: {_format_error(exc)}") from exc

    # ------------------------------------------------------------------
    # 连接生命周期
    # ------------------------------------------------------------------
    def connect(self) -> str:
        """连接当前 ``state.slm_number`` 的 SLM 并用 ``OverlaidSantec`` 包装。

        重复连接会先停周期切换、尽力关闭旧句柄再新建；打开失败不自动重试，错误
        以中文异常向上抛给页面。成功后把设备解析出的状态同步进 ``state``。
        """
        self.stop_toggle()
        with self._lock:
            number = int(self._state.slm_number)
            old = self._state.handle
            if old is not None:
                if self._is_open(old):
                    try:
                        old.close()
                    except Exception as exc:  # policy: 旧句柄关闭失败不能阻塞重连，本地状态仍清空
                        logger.warning("关闭旧 SLM {} 句柄失败: {}", number, exc)
                self._state.handle = None
                self._state.connected = False
                self._displayed_memory = None
                self._correction_path = None

            raw: Any | None = None
            try:
                raw = self._handle_factory(number)
                raw.open()
            except Exception as exc:  # policy: SDK 连接失败形态多，不自动重试，统一转中文错误抛给页面
                if raw is not None and self._is_open(raw):
                    try:
                        raw.close()
                    except Exception as close_exc:  # policy: 失败后的收尾关闭失败只记日志，不覆盖原始连接错误
                        logger.warning("连接失败后关闭 SLM {} 句柄失败: {}", number, close_exc)
                self._state.handle = None
                self._state.connected = False
                raise self._fail("连接", exc) from exc

            wrapped = OverlaidSantec(raw)
            self._state.handle = wrapped
            self._state.connected = True
            self._displayed_memory = None
            self._correction_path = None
            self._sync_state_from_handle_locked(wrapped)
            try:
                overlay = self._build_overlay_locked(wrapped)
                apply_overlays_to_handle(wrapped, overlay)
            except Exception as exc:  # policy: 叠加层异常不把已成功的硬件连接伪装成失败，但如实记错误并上报
                raise self._fail("连接后应用叠加层", exc) from exc

            serial = getattr(wrapped, "_serial_number", None) or getattr(
                wrapped, "serial_number", None
            )
        logger.info("SLM {} 已连接", number)
        return f"SLM {number} 已连接（序列号: {serial or '未知'}）"

    def disconnect(self) -> str:
        """停止 A/B 周期切换并关闭句柄；幂等，清理本会话叠加/槽位状态。"""
        self.stop_toggle()
        error: BaseException | None = None
        with self._lock:
            number = int(self._state.slm_number)
            handle = self._state.handle
            if handle is not None and self._is_open(handle):
                try:
                    handle.close()
                except Exception as exc:  # policy: 无论 close 是否成功都必须清空本地句柄/状态，错误在清理后上报
                    error = exc
                    logger.exception("SLM {} 断开失败: {}", number, exc)
            self._state.handle = None
            self._state.connected = False
            self._state.toggle_active = False
            self._state.phase_a = None
            self._state.phase_b = None
            self._state.base_phase = None
            self._state.overlay_base = False
            self._toggle_stop = None
            self._toggle_thread = None
            self._displayed_memory = None
            self._correction_path = None
        if error is not None:
            raise RuntimeError(
                f"SLM {int(self._state.slm_number)} 断开失败: {_format_error(error)}"
            ) from error
        logger.info("SLM {} 已断开", int(self._state.slm_number))
        return f"SLM {int(self._state.slm_number)} 已断开"

    # ------------------------------------------------------------------
    # 基础操作
    # ------------------------------------------------------------------
    def set_wavelength(self, wavelength_nm: int) -> str:
        """设置工作波长（nm）并同步到 ``state.wavelength``。"""
        try:
            target = int(wavelength_nm)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"波长无效: {wavelength_nm!r}") from exc
        with self._lock:
            handle = self._require_handle_locked("设置波长")
            try:
                handle.set_wavelength(target)
            except Exception as exc:  # policy: 驱动拒绝时必须把设备错误原文上抛，不能显示未生效的波长
                raise self._fail("设置波长", exc) from exc
            self._state.wavelength = target
        return f"SLM {int(self._state.slm_number)} 波长设置为 {target} nm"

    def set_mode(self, mode_label: str) -> str:
        """仅支持内存模式，视频模式在驱动中对应 DVI。"""
        label = str(mode_label).strip()
        if label != "内存模式":
            raise ValueError(f"不支持的显示模式: {mode_label!r}（仅支持内存模式）")
        mode = VideoMode.Memory
        with self._lock:
            handle = self._require_handle_locked("设置模式")
            try:
                handle._set_memory_mode(mode)
            except Exception as exc:  # policy: 模式写入失败原文上抛，避免界面显示未生效的模式
                raise self._fail("设置模式", exc) from exc
            self._state.mode = label
        return f"SLM {int(self._state.slm_number)} 模式设置为 {label}"

    def apply_shift(self, shift_x: int, shift_y: int) -> str:
        """应用 Pattern Shift：先停周期切换，再委托驱动 ``apply_shift(x, y)``。"""
        try:
            sx, sy = int(shift_x), int(shift_y)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"平移量无效: shift_x={shift_x!r}, shift_y={shift_y!r}") from exc
        self.stop_toggle()
        with self._lock:
            handle = self._require_handle_locked("应用平移")
            try:
                shifted = handle.apply_shift(
                    sx, sy, wait_time_s=0.3, save_config=True
                )
            except Exception as exc:  # policy: 平移失败必须报错，不能让界面以为已写入设备
                raise self._fail("应用平移", exc) from exc
            self._state.shift_x = sx
            self._state.shift_y = sy
        number = int(self._state.slm_number)
        if shifted is not None:
            return f"SLM {number} 平移已应用并自动下发: shift_x={sx}, shift_y={sy}"
        return (
            f"SLM {number} 平移参数已更新: shift_x={sx}, shift_y={sy}"
            "（当前没有缓存的相位可自动下发；请先生成或捕获一个相位图案）"
        )

    # ------------------------------------------------------------------
    # 波前矫正
    # ------------------------------------------------------------------
    def load_correction_csv(self, path: str | Path) -> str:
        """把矫正 CSV 交给驱动加载；成功返回确认串，失败上抛中文异常。"""
        if not str(path).strip():
            raise ValueError("请先选择矫正 CSV 文件")
        csv_path = Path(path)
        with self._lock:
            handle = self._require_handle_locked("加载矫正 CSV")
            try:
                ok = bool(handle.load_correction_from_csv(path))
            except Exception as exc:  # policy: 矫正文件解析/IO 错误需带中文上下文上报，不能静默忽略
                raise self._fail("加载矫正 CSV", exc) from exc
            if not ok:
                self._state.correction_enabled = False
                self._correction_path = None
                logger.warning("SLM {} 矫正文件加载失败: {}", self._state.slm_number, csv_path)
                raise RuntimeError(f"矫正文件加载失败: {csv_path}")
            self._state.correction_enabled = True
            self._correction_path = csv_path
        return f"矫正已应用: {csv_path.name}"

    def set_correction(self, enabled: bool) -> str:
        """启用/禁用波前误差矫正叠加（与 Streamlit ``toggle_correction`` 同语义）。

        启用时从设备配置重新加载矫正数据；禁用时清空驱动矫正对象。
        """
        want = bool(enabled)
        with self._lock:
            handle = self._require_handle_locked("切换波前矫正")
            try:
                if want:
                    config = handle.load_config()
                    handle._load_correction(config)
                    correction = getattr(handle, "_correction", None)
                    valid = bool(getattr(correction, "is_valid", False))
                    self._state.correction_enabled = True
                    if valid:
                        csv_path = getattr(correction, "csv_path", None)
                        if csv_path is not None:
                            self._correction_path = Path(csv_path)
                        name = (
                            Path(csv_path).name
                            if csv_path is not None
                            else (self._correction_path.name if self._correction_path else "未知")
                        )
                        message = f"SLM {int(self._state.slm_number)} 矫正已启用: {name}"
                    else:
                        self._correction_path = None
                        message = (
                            f"SLM {int(self._state.slm_number)} 矫正已启用，但未找到有效矫正文件"
                        )
                else:
                    handle._correction = WavefrontCorrection()
                    self._state.correction_enabled = False
                    self._correction_path = None
                    message = f"SLM {int(self._state.slm_number)} 矫正已禁用"
            except Exception as exc:  # policy: 配置读取/矫正加载失败上抛中文错误，界面不显示假启用状态
                raise self._fail("切换波前矫正", exc) from exc
        return message

    def clear_correction(self) -> str:
        """复用禁用路径清空矫正，驱动传入 None 会重新加载当前文件。"""
        self.set_correction(False)
        return f"SLM {int(self._state.slm_number)} 矫正已清除"

    def recommended_defocus_focal(self) -> float:
        """聚焦探测推荐的离焦焦距 (mm)；0 表示没有可用推荐值。"""
        prefix = f"slm{int(self._state.slm_number)}"
        with self._lock:
            state_data = self._state_session_keys_locked()
        with _bench_session_scope(state_data):
            return float(bench_settings.bench_defocus_focal_auto(prefix))

    # ------------------------------------------------------------------
    # 发送叠加层
    # ------------------------------------------------------------------
    def apply_overlays(self) -> str:
        """从 bench_settings 真值现算三层叠加并应用到句柄（单一分发点）。"""
        with self._lock:
            handle = self._require_handle_locked("应用叠加")
            try:
                overlay = self._build_overlay_locked(handle)
            except Exception as exc:  # policy: 叠加构建意外错误需带中文上下文上报（层内可降级错误 build_send_overlay 已自降级）
                raise self._fail("应用叠加", exc) from exc
            apply_overlays_to_handle(handle, overlay)
        number = int(self._state.slm_number)
        if overlay is None or bool(getattr(overlay, "empty", False)):
            return f"SLM {number} 叠加层已更新（当前无叠加）"
        return f"SLM {number} 叠加层已应用"

    def send_phase(self, phase_rad: np.ndarray) -> str:
        """将弧度相位（未含叠加）在控制器锁内转灰度并下发当前 SLM 句柄。

        顺序：require handle → apply_overlays（构建并套用当前叠加层）→
        ``handle.create_phase_from_array(phase_rad)`` 转 uint16 灰度 →
        ``handle.display_data(gray)``。调用方传入已生成、形状匹配面板的弧度
        相位；未连接时抛中文 ``RuntimeError``，其他失败经 ``_fail`` 转中文异常。

        为什么不采用 PatternHelper 转灰度后直接 ``display_data``：
        ``OverlaidSantec`` 只拦截 ``create_phase_from_array`` 与
        ``display_phase``；``display_data`` 直接透传裸驱动，而代理路径上驱动
        槽已被 ``apply_overlays_to_handle`` 清零。因此先 ``apply_overlays``
        再调 ``display_data`` 不会带上叠加层。必须经句柄的
        ``create_phase_from_array`` 完成「代理层叠加 + 驱动矫正/LUT/平移/灰度
        转换」，再把生成的 uint16 灰度交给 ``display_data``。
        """
        with self._lock:
            handle = self._require_handle_locked("生成并下发相位")
            try:
                phase = np.asarray(phase_rad, dtype=np.float64)
                if phase.ndim != 2:
                    raise ValueError(
                        f"相位必须是二维数组，收到形状 {tuple(phase.shape)}"
                    )
                self.apply_overlays()
                gray = handle.create_phase_from_array(phase)
                handle.display_data(gray)
            except Exception as exc:  # policy: 生成/转换/下发失败统一带中文上下文上报，界面不得显示已下发
                raise self._fail("生成并下发相位", exc) from exc
        return f"相位已生成并下发到 SLM {int(self._state.slm_number)}"

    def capture_base_phase(self) -> str:
        """把当前显示相位（灰度）保存为底相位，并同步叠加层。"""
        with self._lock:
            self._require_handle_locked("保存当前显示相位为底相位")
            try:
                phase, source = self.read_displayed_phase()
            except Exception as exc:  # policy: 回读失败需带操作上下文上报
                raise self._fail("保存当前显示相位为底相位", exc) from exc
            if phase is None:
                raise RuntimeError(
                    f"SLM {int(self._state.slm_number)} 无法获取当前显示相位，"
                    "请先显示一个相位图案"
                )
            self._state.base_phase = np.asarray(phase, dtype=np.uint16).copy()
            self.apply_overlays()
            shape = tuple(int(v) for v in self._state.base_phase.shape)
        return f"底相位已保存 ({shape}, 来源: {source})"

    def clear_base_phase(self) -> str:
        """清除底相位并关闭「叠加底相位」；已连接时同步叠加层（幂等）。"""
        with self._lock:
            self._state.base_phase = None
            self._state.overlay_base = False
            if self._state.connected and self._state.handle is not None:
                self.apply_overlays()
        return f"SLM {int(self._state.slm_number)} 底相位已清除"

    # ------------------------------------------------------------------
    # CSV 相位 / 预览 / 保存
    # ------------------------------------------------------------------
    def load_csv_phase(self, path: str | Path) -> str:
        """按 Streamlit 顺序加载 CSV 相位：灰度→弧度→display_phase，再同步叠加层。"""
        if not str(path).strip():
            raise ValueError("请先选择相位 CSV 文件")
        csv_path = Path(path)
        self.stop_toggle()
        with self._lock:
            handle = self._require_handle_locked("加载 CSV 相位")
            try:
                handle.load_gray_from_csv(path)
                phase_rad = Santec.csv_to_phase(path)
                handle.display_phase(phase_rad)
                slot = self._refresh_displayed_memory_locked(handle)
                self.apply_overlays()
            except Exception as exc:  # policy: CSV 格式/尺寸/下发失败统一转中文错误并保留原显示相位
                raise self._fail("加载 CSV 相位", exc) from exc
        logger.debug("SLM {} 已加载相位 CSV: {}", int(self._state.slm_number), csv_path)
        return f"相位已从 CSV 加载并显示到内存槽 {slot}"

    def read_displayed_phase(self) -> tuple[np.ndarray | None, str]:
        """读取当前显示相位灰度与说明文字（返回副本，避免外部改驱动缓存）。"""
        with self._lock:
            handle = self._require_handle_locked("读取当前显示相位")
            try:
                phase, source = handle.get_displayed_phase()
            except Exception as exc:  # policy: 读取失败原文上抛给页面显示，不伪造相位
                raise self._fail("读取当前显示相位", exc) from exc
            self._refresh_displayed_memory_locked(handle)
        if phase is None:
            return None, str(source) if source else "未获取到当前显示相位"
        return np.array(phase, copy=True), str(source)

    def save_config(self) -> str:
        """把界面平移值先同步到设备（如有差异）再保存设备配置。"""
        with self._lock:
            handle = self._require_handle_locked("保存配置")
            try:
                dev_sx = getattr(handle, "shift_x", None)
                dev_sy = getattr(handle, "shift_y", None)
                set_shift = getattr(handle, "set_shift", None)
                if (
                    isinstance(dev_sx, (int, np.integer))
                    and isinstance(dev_sy, (int, np.integer))
                    and callable(set_shift)
                ):
                    ui_sx, ui_sy = int(self._state.shift_x), int(self._state.shift_y)
                    if (ui_sx, ui_sy) != (int(dev_sx), int(dev_sy)):
                        set_shift(shift_x=ui_sx, shift_y=ui_sy)
                handle.save_config()
            except Exception as exc:  # policy: 写配置被固件/只读状态拒绝时必须上报，不能让界面误以为已持久化
                raise self._fail("保存配置", exc) from exc
            serial = getattr(handle, "_serial_number", None) or getattr(
                handle, "serial_number", None
            )
        return f"SLM {int(self._state.slm_number)} 配置已保存（序列号: {serial or '未知'}）"

    def refresh_config(self) -> dict[str, Any]:
        """读取设备当前配置（与 Streamlit「刷新配置」同语义，不改设备状态）。"""
        with self._lock:
            handle = self._require_handle_locked("刷新配置")
            try:
                config = handle.load_config()
            except Exception as exc:  # policy: 读取配置失败如实上报，不返回空字典伪造成功
                raise self._fail("刷新配置", exc) from exc
            self._sync_state_from_handle_locked(handle)
        return dict(config) if isinstance(config, dict) else {"config": config}

    def save_phase_csv(self, path: str | Path) -> str:
        """把当前显示灰度相位换算成弧度制 CSV 保存（复用 Santec.save_phase_to_csv）。"""
        if not str(path).strip():
            raise ValueError("请先选择保存路径")
        save_path = Path(path)
        with self._lock:
            handle = self._require_handle_locked("保存相位 CSV")
            try:
                phase, _source = handle.get_displayed_phase()
                if phase is None:
                    raise RuntimeError("无法获取当前显示的相位数据")
                max_gray = float(Santec.encoding_max_grayscale())
                phase_rad = (
                    np.asarray(phase, dtype=np.float64) / max_gray * 2.0 * np.pi
                )
                Santec.save_phase_to_csv(phase_rad, path)
                self._refresh_displayed_memory_locked(handle)
            except Exception as exc:  # policy: 磁盘写入/相位缺失必须上报，相位仍保持显示
                raise self._fail("保存相位 CSV", exc) from exc
        return f"SLM {int(self._state.slm_number)} 相位已保存到 {save_path}"

    # ------------------------------------------------------------------
    # A/B 周期切换
    # ------------------------------------------------------------------
    def set_toggle_phase(self, slot: str, phase: np.ndarray | None) -> str:
        """设置周期切换槽位 A/B 的相位；``phase=None`` 表示全 0 灰度相位。"""
        if not isinstance(slot, str) or slot.strip().upper() not in ("A", "B"):
            raise ValueError(f"切换相位槽位必须是 'A' 或 'B'，收到 {slot!r}")
        slot_key = slot.strip().upper()
        with self._lock:
            if phase is None:
                height = int(self._state.panel_size[1])
                width = int(self._state.panel_size[0])
                arr = np.zeros((height, width), dtype=np.uint16)
                message = f"相位 {slot_key} 已设为全0相位 ({height}×{width})"
            else:
                try:
                    arr = np.array(phase, dtype=np.uint16, copy=True)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"相位 {slot_key} 数据无效: {exc}") from exc
                if arr.ndim != 2:
                    raise ValueError(f"相位 {slot_key} 必须是二维灰度数组，形状 {arr.shape}")
                message = f"相位 {slot_key} 已设置 ({arr.shape})"
            if slot_key == "A":
                self._state.phase_a = arr
            else:
                self._state.phase_b = arr
        return message

    def start_toggle(self) -> str:
        """启动后台线程在相位 A/B 间按 ``toggle_freq_hz`` 周期切换显示。"""
        self.stop_toggle()
        with self._lock:
            handle = self._require_handle_locked("开始周期切换")
            phase_a = self._state.phase_a
            phase_b = self._state.phase_b
            if phase_a is None or phase_b is None:
                raise RuntimeError(
                    "请先设置相位 A 和相位 B（可用「设为相位 A/B」或「置全 0」）"
                )
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._toggle_loop,
                args=(
                    handle,
                    np.array(phase_a, dtype=np.uint16, copy=True),
                    np.array(phase_b, dtype=np.uint16, copy=True),
                    stop_event,
                ),
                name=f"slm{int(self._state.slm_number)}-toggle",
                daemon=True,
            )
            try:
                thread.start()
            except Exception as exc:  # policy: 线程无法启动属于系统资源错误，必须上报而不是显示已开始
                raise self._fail("开始周期切换", exc) from exc
            self._toggle_stop = stop_event
            self._toggle_thread = thread
            self._state.toggle_active = True
        return "周期切换已开始"

    def stop_toggle(self) -> str:
        """停止周期切换线程（有界等待 2 s）；幂等。"""
        with self._lock:
            stop_event = self._toggle_stop
            thread = self._toggle_thread
            self._toggle_stop = None
            self._toggle_thread = None
            self._state.toggle_active = False
        if stop_event is not None:
            stop_event.set()
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=2.0)
            if thread.is_alive():
                logger.warning(
                    "SLM {} 周期切换线程在 2 秒内未退出", int(self._state.slm_number)
                )
        return f"SLM {int(self._state.slm_number)} 周期切换已停止"

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------
    @staticmethod
    def _is_open(handle: Any) -> bool:
        """句柄是否处于打开状态；未暴露 ``is_open`` 的替身按打开处理。"""
        value = getattr(handle, "is_open", None)
        if value is None:
            return True
        return bool(value)

    def _require_handle_locked(self, action: str) -> Any:
        """取已连接且打开的句柄，否则抛中文 RuntimeError。"""
        number = int(self._state.slm_number)
        handle = self._state.handle
        if handle is None or not self._state.connected:
            raise RuntimeError(f"SLM {number} 未连接，无法{action}；请先连接设备")
        if not self._is_open(handle):
            raise RuntimeError(f"SLM {number} 连接已关闭，无法{action}；请重新连接")
        return handle

    def _fail(self, action: str, exc: BaseException) -> RuntimeError:
        """记录并构造统一的中文操作失败异常。"""
        number = int(self._state.slm_number)
        logger.exception("SLM {} {}失败: {}", number, action, exc)
        return RuntimeError(f"SLM {number} {action}失败: {_format_error(exc)}")

    def _refresh_displayed_memory_locked(self, handle: Any) -> int | None:
        """读取当前显示内存槽并缓存到 snapshot；无槽/读取失败保留或置 None。"""
        try:
            slot = handle.get_displayed_memory_number()
        except Exception as exc:  # policy: 非内存模式无显示槽或 SDK 报错是正常态，不应打断主流程
            logger.debug("SLM {} 读取当前显示内存槽失败: {}", self._state.slm_number, exc)
            return self._displayed_memory
        if slot is None:
            self._displayed_memory = None
        else:
            try:
                self._displayed_memory = int(slot)
            except (TypeError, ValueError):
                self._displayed_memory = None
        return self._displayed_memory

    def _sync_state_from_handle_locked(self, handle: Any) -> None:
        """把打开后的设备解析状态同步到 ``state``（参考 _sync_slm_session_state）。"""
        state = self._state
        wavelength = getattr(handle, "wavelength", None)
        if wavelength is not None:
            try:
                state.wavelength = int(wavelength)
            except (TypeError, ValueError):
                logger.warning("SLM {} 波长值无效: {!r}", state.slm_number, wavelength)
        state.bits = int(getattr(handle, "Gray_Scale_bits", 10))
        panel = getattr(handle, "Panel_Res", None)
        if isinstance(panel, (tuple, list)) and len(panel) >= 2:
            try:
                state.panel_size = (int(panel[0]), int(panel[1]))
            except (TypeError, ValueError):
                logger.warning("SLM {} 面板分辨率无效: {!r}", state.slm_number, panel)
        video_mode = getattr(handle, "video_mode", None)
        if video_mode is not None:
            try:
                state.mode = (
                    "内存模式" if int(video_mode) == int(VideoMode.Memory) else "视频模式"
                )
            except (TypeError, ValueError):
                logger.warning("SLM {} 显示模式值无效: {!r}", state.slm_number, video_mode)
        sx = getattr(handle, "_shift_x", None)
        if sx is None:
            sx = getattr(handle, "shift_x", None)
        if isinstance(sx, (int, np.integer)):
            state.shift_x = int(sx)
        sy = getattr(handle, "_shift_y", None)
        if sy is None:
            sy = getattr(handle, "shift_y", None)
        if isinstance(sy, (int, np.integer)):
            state.shift_y = int(sy)
        corr_path = getattr(handle, "correction_csv_path", None)
        if corr_path is None:
            corr = getattr(handle, "_correction", None)
            corr_path = getattr(corr, "csv_path", None)
        if corr_path is not None:
            self._correction_path = Path(corr_path)
        corr_enabled = getattr(handle, "correction_enabled", None)
        if isinstance(corr_enabled, bool):
            state.correction_enabled = corr_enabled
        if not state.correction_enabled:
            self._correction_path = None

    def _state_session_keys_locked(self) -> dict[str, Any]:
        """把当前状态映射成 bench_settings 约定的 session_state 键值。"""
        state = self._state
        prefix = f"slm{int(state.slm_number)}"
        return {
            prefix: state.handle,
            f"{prefix}_connected": bool(state.connected),
            f"{prefix}_wavelength": int(state.wavelength),
            f"{prefix}_video_mode": str(state.mode),
            f"{prefix}_shift_x": int(state.shift_x),
            f"{prefix}_shift_y": int(state.shift_y),
            f"{prefix}_width": int(state.panel_size[0]),
            f"{prefix}_height": int(state.panel_size[1]),
            f"{prefix}_pupil_center": str(state.pupil_center),
            f"{prefix}_bench_pupil_center": str(state.pupil_center),
            f"{prefix}_defocus_enabled": bool(state.defocus_enabled),
            f"{prefix}_defocus_focal": float(state.defocus_focal_mm),
            f"{prefix}_defocus_amount": float(state.defocus_amount),
            f"{prefix}_bench_focus_probe": dict(state.focus_probe or {}),
            f"{prefix}_blaze_enabled": bool(state.blaze_enabled),
            "bench_blaze_period_px": int(state.blaze_period_px),
            "bench_blaze_direction": str(state.blaze_direction),
            f"{prefix}_base_phase": state.base_phase,
            f"{prefix}_overlay_base": bool(state.overlay_base),
        }

    def _build_overlay_locked(self, handle: Any) -> Any:
        """临时替换 bench_settings.st 后真正调用 build_send_overlay。"""
        prefix = f"slm{int(self._state.slm_number)}"
        with _bench_session_scope(self._state_session_keys_locked()):
            return bench_settings.build_send_overlay(prefix, handle)

    def _toggle_loop(
        self,
        handle: Any,
        phase_a: np.ndarray,
        phase_b: np.ndarray,
        stop_event: threading.Event,
    ) -> None:
        """周期切换后台循环（不触碰 session/state 以外 io；每拍拿控制器锁）。"""
        slots = (3, 4)
        t0 = time.monotonic()
        while not stop_event.is_set():
            with self._lock:
                freq = float(self._state.toggle_freq_hz or 0.0)
            if freq <= 0:
                stop_event.wait(0.05)
                continue

            elapsed = time.monotonic() - t0
            use_phase_a = int(elapsed * 2.0 * freq) % 2 == 0
            target_phase = phase_a if use_phase_a else phase_b
            slot = slots[0] if use_phase_a else slots[1]

            try:
                with self._lock:
                    if stop_event.is_set():
                        break
                    if self._is_open(handle):
                        try:
                            current_slot = handle.get_displayed_memory_number()
                        except Exception as exc:  # policy: 非内存模式/无显示槽时读槽报错是正常态，按无当前槽继续
                            logger.debug(
                                "SLM {} 周期切换读取当前内存槽失败: {}",
                                self._state.slm_number,
                                exc,
                            )
                            current_slot = None
                        if slot == current_slot:
                            alt = [s for s in range(2, 126) if s != current_slot]
                            slot = int(np.random.choice(alt))
                        handle.display_data(target_phase, memory_number=slot)
                        self._displayed_memory = int(slot)
            except Exception as exc:  # policy: 写入失败立即停止，不自动重试
                message = f"SLM {self._state.slm_number} 周期切换已停止，写入失败: {exc}"
                logger.error(message)
                with self._lock:
                    stop_event.set()
                    if self._toggle_stop is stop_event:
                        self._state.toggle_active = False
                        if self.on_toggle_error is not None:
                            self.on_toggle_error(message)
                return
            stop_event.wait(max(0.01, 1.0 / (2.0 * freq)))
