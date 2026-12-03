"""Santec 空间光调制器驱动模块

提供对Santec系列空间光调制器(SLM-200/SLM-300 等)的控制接口，
支持相位图显示、波长设置、内存模式等功能。

🔴 **采集实验开始前必须断言驱动板健康** (2026-10-22 实测确认的静默失效)
--------------------------------------------------------------------------
Santec 控制器上有驱动板 (Drive board) 与选板 (Option board) 两块板, 各有一个
ID, 二者属于**同一台**设备。只有驱动板应答才说明面板驱动链路在线 ——
2026-10-22 15:33 的实验里驱动板不应答、只剩选板应答, 驱动**静默回退**到选板
ID 当设备身份, 于是整轮实验在面板根本不调制 (离焦响应落在噪声级) 的状态下跑
完, 数据全无效却没有任何报错, 还被误读成光路故障。

因此本模块提供:
  - :meth:`Santec.serial_source` —— 区分身份来源 (``driveboard`` /
    ``driveboard_readsd`` / ``optionboard_fallback`` / ``None``);
  - :meth:`Santec.check_drive_board` —— 只读健康检查 (不改设备状态);
  - :meth:`Santec.require_drive_board` —— **显式断言**, 采集实验开始前调用,
    驱动板不应答时抛 :class:`SLMDriveBoardError`;
  - :meth:`Santec.open` 本身**不抛** (保守策略: 不打断既有流程), 只记录
    warning 级日志与可查询的健康状态 (:meth:`Santec.drive_board_status`)。

智能体 Wiki: docs/slm-200/agent_wiki.md
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Self

import numpy as np
import numpy.typing as npt
from loguru import logger
from retrying import retry
from scipy import ndimage

from ao_shaping.drivers.slm.santec.constants import (
    FLAGS_RATE120,
    GRAYSCALE_MAX,
    GRAYSCALE_MIN,
    MAX_MEM_SLOTS,
    MEMORY_MODE_INTERNAL,
    MEMORY_NUMBER_MAX,
    MEMORY_NUMBER_MIN,
    SLM_OK,
    WAVELENGTH_MAX,
    WAVELENGTH_MIN,
    VideoMode,
    get_slm_error_message,
)
from ao_shaping.drivers.slm.santec.slm200_constants import (
    GRAY_SCALE_BITS,
    MAX_PIXEL_FLIP_TIME_MS,
    PANEL_RES,
    PANEL_SIZE_MM,
    PITCH_UM,
    PIXEL_SIZE_UM,
    RESPONSE_TIME_MS,
    get_max_grayscale,
)
from ao_shaping.drivers.slm.santec.wavefront_correction import WavefrontCorrection
from ao_shaping.utils.io import paths
from ao_shaping.utils.io.device_config import ConfigHandler, DeviceParam, param
from ao_shaping.utils.io.file import ROOT_DIR as PROJECT_ROOT
from ao_shaping.utils.slm.gray_scale import resolve_max_grayscale
from ao_shaping.utils.slm.slm_lut import require_validated_lut

# ── 两个"灰度"的区别 (2026-11-04 定案, 2026-11-12 更新) ────────────────────
#
# 1. ``MAX_GRAYSCALE_VALUE`` = 1023 —— 面板**灰度满量程** (10 bit), 也是**硬件
#    常量**: 用于灰阶钳制、CSV 导入导出契约与设备诊断换算。它不是编码标度。
#    **2π 编码标度** (弧度 → 灰度 ``gray = phase / 2π * scale``) 现在**用户可配**:
#    配置文件 ``[slm] two_pi_grayscale`` (缺省 1023), 唯一解析入口是
#    :func:`ao_shaping.utils.slm.gray_scale.resolve_max_grayscale` ——
#    :meth:`Santec.create_phase_from_array`、:meth:`Santec.encoding_max_grayscale`、
#    ``phase_to_slm_grayscale``、GUI 预览/保存、波前矫正与 CSV 导入导出一律走它。
#    发送路径不按波长改写这个标度。
#
# 2. ``self._max_gray`` —— 设备相位表回报的**物理 2π 灰度**, 只作诊断:
#    ``SLM_Ctrl_ReadWL`` 回报"满量程 (1023) 处能到多少相位" (单位 0.01π,
#    200 = 2.00π), 于是 ``_max_gray = 1023 * 2 / phase_pi``。本机 1064 nm
#    回报 phase=206 ⇒ 2.06π ⇒ ``_max_gray = 993``。设备侧**不可写小**:
#    请求 196/200 都会被设备吸附成 **206** (手册 ``docs/slm-200/dev.md``
#    §3.2.4: "Set phase 2.00π ⇒ calculation result 2.01π"), 实测确认;
#    只有**调大**会被接受 (206→214, 220→224)。它用于日志、上报与翻转等待
#    估算, **不参与**弧度→灰度编码。
#
# 口径代价 (留档, 见
# ``report/slm/diffraction_efficiency/hw_blaze_20261023/report.md``):
#   * 按 1023 编码时, _max_gray=993 的面板实际给出 2.06π, 即整体相位标度
#     **+3% 过调制**; 实测零级地板在 phase ≥ 2.06π 处**饱和于 2.86%**, 再加大
#     phase 无收益 (在焦, P=32, 瞳面掩膜 600 module; ff ≈ 0.854, η±1_max ≈ 97.1%);
#   * 该过调制是**有意的**: 与官方软件 / 矫正 CSV 的 1023 满量程约定一致,
#     避免导入导出与预览出现 1023/993 ≈ 1.03× 的往返缩放差;
#   * ``SLM_Ctrl_WriteGS`` **不是**灰阶上限/增益 —— gs 900…1023 全段效率平坦
#     (它只是"全屏均匀相位", 手册 §3.2.7; 下发内存图案即覆盖)。
#   * 若用户把 ``two_pi_grayscale`` 配成 993 (与物理 2π 对齐), 上述过调制消失,
#     但导出 CSV / 矫正偏移的 1023 口径会引入 ≈1.03× 缩放差 —— 所以**默认 1023**,
#     改小属高级调优, 需自行权衡 (见 :mod:`ao_shaping.utils.slm.gray_scale`)。
#
# 复核脚本 (都在 ``scripts/slm/``):
#   * ``probe_wl_phase_vs_efficiency.py`` —— 扫 ``WriteWL`` 的 phase (= 2π 灰度旋钮),
#     给出"地板饱和 ⇒ ff"与"设备吸附/不能调低"的证据;
#   * ``probe_gs_ceiling_vs_efficiency.py`` —— 证否 ``WriteGS`` 是灰阶增益;
#   * ``calib_geometry_from_orders.py`` —— 单帧 ±1 落点实测 Kx/Ky/零级中心;
#   * ``gen_diffraction_efficiency_hw_report.py`` —— 离线重渲染上述报告。
# 契约测试: ``tests/ao_shaping/tools/slm/test_slm_diffraction_efficiency.py``。

# LCOS 像素翻转时序常量
# 0→2π（满相位量程，_max_gray 灰度）翻转耗时至多 200ms（厂商规格）。
# display_data 的自动等待按最大灰度变化 / 满量程 正比线性估算。
MAX_PIXEL_FLIP_TIME_S = MAX_PIXEL_FLIP_TIME_MS / 1000.0

# ── SLM 内存槽轮换常量 ──────────────────────────────────────────────────────
# 连续写入必须指向不同槽位: 固件对"正在显示的同一槽位"的 display_memory
# 是 no-op, LCOS 面板不会刷新。推荐在 [SLOT_MIN, SLOT_MAX] 内随机选槽,
# 排除当前显示槽 (首次调用时通过 get_displayed_memory_number() 读取,
# 跨进程重启仍有效)。原 ``utils/slm_slot`` 模块已合并到此处。
SLOT_MIN: int = 2
SLOT_MAX: int = 125

# ── 设备身份来源 (canonical identity source) ───────────────────────────────
# Santec SLM-200 控制器上有驱动板 (Drive board) 与选板 (Option board) 两块板,
# 各自带一个 ID —— 二者是**同一台**设备的两个 ID, 但只有驱动板负责给 LCOS
# 面板施加驱动电压。
#
# SDK 语义 (docs/slm-200/SLMFuncDLL_Programmer's_Guide(v2.5).md §3.2.41-3.2.43):
#   - ``SLM_Ctrl_ReadSDO``: 一次读两块板的 ID, **两块都成功才返回 SLM_OK**;
#   - ``SLM_Ctrl_ReadSD``: 只读驱动板 ID;
#   - ``SLM_Ctrl_ReadSO``: 只读选板 ID。
# 于是 "ReadSDO 失败 + ReadSD 失败 + ReadSO 成功" 就是**驱动板不应答**的
# 确证 (2026-10-22 15:33 实测: 此时面板完全不调制, 而驱动此前会静默把选板
# ID 当设备身份, 整轮实验数据无效且无任何报错)。
SERIAL_SOURCE_DRIVEBOARD = "driveboard"
SERIAL_SOURCE_DRIVEBOARD_READSD = "driveboard_readsd"
SERIAL_SOURCE_OPTIONBOARD_FALLBACK = "optionboard_fallback"

SerialSource = Literal["driveboard", "driveboard_readsd", "optionboard_fallback"]

#: 视为 canonical 身份的来源 (驱动板 ID 确实读到了)。
CANONICAL_SERIAL_SOURCES: tuple[SerialSource, ...] = (
    SERIAL_SOURCE_DRIVEBOARD,
    SERIAL_SOURCE_DRIVEBOARD_READSD,
)


def apply_lut_remap(
    gray: npt.NDArray[np.number], lut: npt.NDArray[np.uint16]
) -> npt.NDArray[np.float64]:
    """把相位→灰度补偿查找表应用到灰度数组上。

    将每个像素的理想灰度值 (0..1023) 经 inverse_gray LUT 映射, 得到能产生
    预期相位的矫正后灰度值。

    LUT 索引使用的截断方式与 ``create_phase_from_array`` 末尾最终的
    ``astype(np.uint16)`` 转换相同, 因此恒等 LUT 是真正的 no-op。

    Args:
        gray: 灰度数组 (float 或 int), 取值 0..1023。
        lut: 反查灰度表 (uint16, 长度 ≥ 1024)。

    Returns:
        矫正后的灰度数组, shape 与 *gray* 相同, dtype float64。
    """
    idx = np.clip(gray.astype(np.int64), 0, lut.size - 1)
    return lut[idx].astype(np.float64)


# ── SLM 内存槽轮换 (驱动层唯一实现) ──────────────────────────────────────────
def read_current_slot(slm: Any) -> int | None:
    """读取当前显示的内存槽, 不把错误当作致命问题。

    ``set_grayscale`` 模式下无内存槽显示, ``SLM_Ctrl_ReadDS`` 返回错误码 1
    是正常行为, 此处一并吞掉, 返回 ``None`` 由调用方回退。
    """
    try:
        value = slm.get_displayed_memory_number()
    except Exception:  # 入参 slm 是任意 SLM 实现 (含仿真/模拟对象), 各家抛的异常不同; 不支持内存槽是正常行为
        return None
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def choose_slot(
    last_slot: int | None,
    slot_min: int = SLOT_MIN,
    slot_max: int = SLOT_MAX,
    choice: Callable[[list[int]], int] = random.choice,
) -> int:
    """选择一个与 ``last_slot`` 不同的槽位。"""
    if slot_min > slot_max:
        raise ValueError("slot_min must be less than or equal to slot_max")
    candidates = [slot for slot in range(slot_min, slot_max + 1) if slot != last_slot]
    if not candidates:
        raise ValueError("no available SLM memory slots")
    return int(choice(candidates))


class SlotRotator:
    """在一次采集会话内把写入轮换到不同的 SLM 内存槽。

    包装一个活的 SLM (鸭子类型: 暴露 ``get_displayed_memory_number``、
    带 ``memory_number`` 关键字参数的 ``display_data`` / ``display_phase``)。
    """

    def __init__(
        self,
        slm: Any,
        slot_min: int = SLOT_MIN,
        slot_max: int = SLOT_MAX,
        *,
        initial_slot: int | None = None,
        choice: Callable[[list[int]], int] = random.choice,
    ) -> None:
        current = read_current_slot(slm)
        self.last_slot = initial_slot if current is None else current
        self.slot_min = slot_min
        self.slot_max = slot_max
        self.choice = choice

    def next_slot(self) -> int:
        self.last_slot = choose_slot(
            self.last_slot,
            self.slot_min,
            self.slot_max,
            choice=self.choice,
        )
        return self.last_slot

    def display_data(self, slm: Any, phase_gray: Any, wait_time_s: float) -> int:
        slot = self.next_slot()
        # 等待由本类统一负责: 内层传 wait_time_s=0 抑制其自动估算 + sleep,
        # 避免与下方 time.sleep(wait_time_s) 形成双重等待。
        slm.display_data(phase_gray, memory_number=slot, wait_time_s=0)
        time.sleep(wait_time_s)
        return slot

    def display_phase(self, slm: Any, phase_rad: Any, wait_time_s: float) -> int:
        slot = self.next_slot()
        # 等待透传到 driver（由驱动统一负责），本类不再额外 sleep，避免双重等待。
        slm.display_phase(phase_rad, memory_number=slot, wait_time_s=wait_time_s)
        return slot


# 配置目录: 默认走统一解析器 (<锚定目录>/data/slm_configs 或 SLM_CONFIG_DIR 环境
# 变量或 [paths] slm_config_dir); 测试可 monkeypatch 模块常量覆盖为临时目录。
_SLM_CONFIG_DIR = PROJECT_ROOT / "data" / "slm_configs"
_DEFAULT_SLM_CONFIG_DIR = _SLM_CONFIG_DIR


def _config_dir() -> Path:
    """SLM 配置目录: 模块常量 (测试可覆盖) 优先, 否则走统一解析器。

    解析器优先级: 环境变量 ``SLM_CONFIG_DIR`` → 配置文件 ``[paths] slm_config_dir``
    → 默认 ``<锚定目录>/data/slm_configs``。import 期不读盘, 调用时才解析。
    """
    if _SLM_CONFIG_DIR is not _DEFAULT_SLM_CONFIG_DIR:
        return _SLM_CONFIG_DIR
    return paths.device_config_dir("slm")


# ── SLM 配置参数 dataclass ──────────────────────────────


def _to_int_or_none(v: Any) -> int | None:
    """把值转换为 int; 若为 None 或空则返回 None。"""
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


@dataclass
class SLMParams(DeviceParam):
    """SLM 设备参数（加载/检查/应用均基于此 dataclass）。

    字段定义同时充当:
      - :attr:`config_key` — JSON 配置文件的 key
      - :attr:`attr` — 设备实例的属性名
      - :attr:`cast` — 从 JSON 读入时的类型转换
    """

    wavelength: int | None = param(default=None, cast=_to_int_or_none)
    shift_x: int = param(default=0, attr="_shift_x")
    shift_y: int = param(default=0, attr="_shift_y")
    use_120hz: bool = param(default=False, cast=bool, attr="_use_120hz")


# 模块级单例，所有 Santec 实例共用
SLM_CONFIG = ConfigHandler(_config_dir, "slm", SLMParams)


class SantecError(Exception):
    """Santec SLM-X00 驱动错误

    包含错误码和可读错误消息，便于调试。

    Attributes:
        code: SLM SDK返回的错误码
        message: 人类可读的错误消息
    """

    def __init__(self, message: str = "", code: int | None = None):
        self.code = code
        if code is not None:
            error_detail = get_slm_error_message(code)
            full_message = (
                f"{message} (错误码: {code}, {error_detail})"
                if message
                else f"错误码: {code}, {error_detail}"
            )
            super().__init__(full_message)
        else:
            super().__init__(message)


class SLMDriveBoardError(SantecError):
    """驱动板 (Drive board) 不应答 —— 面板很可能不调制。

    抛出时机: :meth:`Santec.require_drive_board` 的显式断言失败 (采集实验
    开始前调用)。继承 :class:`SantecError`, 因此既有的
    ``except SantecError`` 仍然兜得住。

    含义 (2026-10-22 实测确认):
      Santec 控制器上驱动板与选板各有一个 ID, 二者属于同一台设备。读不到驱动
      板 ID 而只读到选板 ID ⇒ 驱动板不应答 ⇒ 面板不调制 ⇒ 下发的相位不产生
      任何远场变化, 采集到的是未调制的整束光。此时数据无效, 且现象 (光斑不
      响应、光路"看起来"正常) 极易被误读成光路故障。

    处置: 给 SLM 控制器**物理断电重置**后再采集 (USB 句柄被抢占中途掉线的
    常规处置, 见 ``drivers/slm/AGENTS.md``)。
    """


@dataclass(frozen=True)
class DriveBoardStatus:
    """驱动板健康检查结果 (只读)。

    Attributes:
        ok: 驱动板 ID 是否可读 (True = 面板驱动链路在线)。
        drive_board_id: 读到的驱动板 ID; 不可读时为 None。
        option_board_id: 读到的选板 ID (仅在驱动板不可读时用于诊断)。
        source: 身份来源, 与 :meth:`Santec.serial_source` 同义。
        detail: 人类可读的判定说明。
    """

    ok: bool
    drive_board_id: str | None = None
    option_board_id: str | None = None
    source: SerialSource | None = None
    detail: str = ""

    def __bool__(self) -> bool:
        """``bool(status)`` 等价于 ``status.ok``。"""
        return self.ok


def _is_retryable_santec_error(exception) -> bool:
    """判断某个异常对 SLM 操作是否可重试。

    SantecError 视为可重试, 因为它通常意味着 USB 的瞬时问题, 重试可能成功。
    """
    return isinstance(exception, SantecError)


class Santec:
    """Santec SLM-200 空间光调制器驱动类

    提供对SLM-200系列空间光调制器的完整控制，包括：
    - 设备连接与断开
    - 波长和相位范围设置
    - 相位图显示（内存模式）
    - 灰度级控制

    Attributes:
        slm_number: SLM设备编号（1-8）
        wavelength: 当前工作波长（nm）
        is_open: 设备是否已连接

    Example:
        >>> with Santec(slm_number=1) as slm:
        ...     slm.set_wavelength(1064)  # 1064nm, 0~2π相位
        ...     phase_data = np.zeros((1080, 1920), dtype=np.uint16)
        ...     slm._write_phase(phase_data, memory_number=1)
        ...     slm._display_memory(1)

    硬件规格与实验经验（2026-09 实测确认）:
      - 面板: 1920×1200, 像素间距 8µm（PITCH_UM）· 有效口径 7.8µm
        （PIXEL_SIZE_UM；两者相差 0.2µm 是真实器件几何，见 slm200_constants）。
        GS/相位网格以 PITCH_UM=8µm 作为 SLM 平面采样间距。
      - 像素翻转时序: LCOS 像素 0→2π 满量程翻转耗时至多 200ms
        （``MAX_PIXEL_FLIP_TIME_MS``）。``display_data()`` 在等待时间未指定或为负时，
        按相邻两帧最大灰度变化相对满量程的正比自动等待（首帧保守取最大值）。
      - 内存模式（Memory）: 对同一 slot 连续 ``display_memory`` 是 no-op —— 当目标 slot
        已在显示时设备不刷新 LCOS 面板，屏幕保留上一相位。连续写入必须轮换不同 slot
        （如 ``itertools.cycle([3,4,5])``），或直接使用 ``display_data()``（内置 127 槽轮换）。
      - 平场相位（及任何直接灰度图案）必须以原值 uint16 灰度写入
        （``np.full((h, w), gray, dtype=np.uint16)``），禁止经 ``create_phase_from_array()``
        —— 该函数按弧度处理输入（mod 2π），会把 uint16 灰度值静默损坏。
      - 振幅耦合: 1064nm 下不同平场灰度值产生不同相机亮度，周期 ≈2π ≈993 灰度
        （见 ``scripts/slm/validate_flat_phase_gray.py``）。
      - 像素标定（GS 方形整形）: SLM→相机物理距离约 1000mm，但实测
        k = SLM 网格边长 / 相机亮区宽度 ≈ 0.414（每 SLM 8µm 像素 ≈ 2.417 相机像素，
        等效成像距离 ≈115mm）—— 光路中存在成像元件或非标称傅里叶配置。光路调整后
        必须重新标定（``gs-square --pixel-scale`` 自动标定模式）。
    """

    # 从常量模块导入硬件参数
    Pixel_Size_um = PIXEL_SIZE_UM
    Pitch_um = PITCH_UM
    Panel_Size_mm = PANEL_SIZE_MM
    Panel_Res = PANEL_RES
    Response_time_ms = RESPONSE_TIME_MS
    Gray_Scale_bits = GRAY_SCALE_BITS
    MAX_GRAYSCALE_VALUE = get_max_grayscale()

    @classmethod
    def encoding_max_grayscale(cls) -> int:
        """2π 对应**编码**灰度 (弧度 → 灰度 ``gray = phase/2π × scale``)。

        该标度**用户可配**: 配置文件 ``[slm] two_pi_grayscale`` (缺省 1023),
        经 :func:`ao_shaping.utils.slm.gray_scale.resolve_max_grayscale` 解析。
        与 :attr:`MAX_GRAYSCALE_VALUE` (硬件满量程常量) 不同 —— 后者只作灰阶
        钳制 / CSV 契约 / 诊断, 不是编码标度。

        Returns:
            实际用于编码的灰度标度 (``1..65535``)。
        """
        return resolve_max_grayscale()

    # 厂商随仓库分发的出厂矫正 CSV —— 属于**另一块面板** (序列号 240236000006)
    # 在 **520nm** 下测得，与本机面板 (22030108 @1064nm) 不匹配。套用会把一片
    # 无关波前叠加到面板上（零级从 ~14px 弥散成 ~68px 弥散晕），因此**不再自动
    # 兜底**：只有配置显式给出 ``correction_enabled=true`` 且
    # ``use_vendor_default_correction=true`` 时才使用。
    VENDOR_DEFAULT_CORRECTION_CSV = (
        PROJECT_ROOT
        / "data"
        / "calibration"
        / "Wavefront_correction_Data_240236000006(520nm).csv"
    )
    MAX_PIXEL_FLIP_TIME_MS = MAX_PIXEL_FLIP_TIME_MS  # 像素全量翻转(0→2π)最大耗时 (ms)
    MAX_PIXEL_FLIP_TIME_S = MAX_PIXEL_FLIP_TIME_S  # 同上，单位秒
    # 发送管线的两个叠加层都是可选修正项：未设置即"无叠加"，是正常状态而非缺失标定。
    # 类级默认与 __init__ 的取值一致，使 create_phase_from_array 的 `is not None` 判定
    # 对任何实例都成立（含不经 __init__ 构造的跨平台纯数学实例）。
    _phase_overlay: npt.NDArray[np.floating] | None = None
    _base_phase: npt.NDArray[np.uint16] | None = None

    @classmethod
    def from_params(cls, params: Any, **overrides: Any) -> Self:
        """由驱动参数对象构造 Santec SLM。"""
        wavelength = getattr(
            params, "slm_wavelength", getattr(params, "wavelength", None)
        )
        kwargs = {
            "slm_number": getattr(params, "slm_number", 1),
            "use_120hz": getattr(params, "use_120hz", False),
            "wavelength": None if wavelength == 0 else wavelength,
            "video_mode": getattr(params, "video_mode", VideoMode.Memory),
            "shift_x": getattr(params, "shift_x", None),
            "shift_y": getattr(params, "shift_y", None),
            "correction_csv_path": getattr(params, "correction_csv_path", None),
        }
        kwargs.update(overrides)
        if kwargs["wavelength"] == 0:
            kwargs["wavelength"] = None
        return cls(**kwargs)

    def __init__(
        self,
        slm_number: int = 1,
        use_120hz: bool = False,
        wavelength: int | None = None,
        video_mode: int | VideoMode = VideoMode.Memory,
        shift_x: int | None = None,
        shift_y: int | None = None,
        correction_csv_path: str | Path | None = None,
    ):
        """初始化SLM驱动

        Args:
            slm_number: SLM设备编号（1-8），默认为1
            use_120hz: 是否使用120Hz刷新率，默认为False
            wavelength: 工作波长（nm），默认为None；
                设为None则在open()时从配置文件或设备读取
            video_mode: 视频模式 (0=内存模式, 1=DVI模式)，默认为0
            shift_x: X方向平移像素数（正=右，负=左），设为None从配置文件加载
            shift_y: Y方向平移像素数（正=下，负=上），设为None从配置文件加载
            correction_csv_path: 误差矫正CSV文件路径，默认为None；
                若提供则在create_phase_from_array时自动叠加矫正。
                ⚠️ 厂商随仓库分发的
                Wavefront_correction_Data_240236000006(520nm).csv 属于别的面板/波长，
                不会被自动套用（需 ``correction_enabled=true`` 且
                ``use_vendor_default_correction=true`` 显式 opt-in）
        """
        # 参数验证仅在设备控制函数中进行，此处不重复验证
        self.slm_number = slm_number
        self._use_120hz = use_120hz
        self.flags = FLAGS_RATE120 if use_120hz else 0
        self.video_mode = video_mode if isinstance(video_mode, int) else int(video_mode)
        self.is_open = False
        self._max_gray = self.MAX_GRAYSCALE_VALUE
        self._memory_phase_cache: dict[int, npt.NDArray[np.uint16]] = {}
        self._displayed_memory_number: int | None = None
        self._displayed_phase_cache: npt.NDArray[np.uint16] | None = None
        # open() 读取的每序列号配置快照; 调用方复用它, 不再二次读盘。
        self._loaded_config: dict[str, Any] | None = None

        # 保存init参数，用于open()中优先级判断
        # 与 ConfigHandler 兼容的字典形式
        self._init_values: dict[str, Any] = {
            "wavelength": wavelength,
            "_shift_x": shift_x,
            "_shift_y": shift_y,
            "_use_120hz": use_120hz,
        }

        # 实际运行时值（立即生效，供属性和测试使用）
        self.wavelength: int | None = wavelength
        self._shift_x: int = shift_x if shift_x is not None else 0
        self._shift_y: int = shift_y if shift_y is not None else 0

        self._current_memory_slot = 1

        # 设备序列号（open后获取）
        self._serial_number: str | None = None
        # 身份来源 (最近一次板 ID 读取的结果): "driveboard" /
        # "driveboard_readsd" / "optionboard_fallback" / None
        self._serial_source: SerialSource | None = None
        # 最近一次驱动板健康检查结果 (open() 或 check_drive_board() 之后)
        self._drive_board_status: DriveBoardStatus | None = None

        # 波前误差矫正工具（从CSV加载，在create_phase_from_array中叠加）
        # 文件有效性由 WavefrontCorrection.__init__ 内部判断
        self._correction = WavefrontCorrection(correction_csv_path)

        # 发送管线叠加层（T4 长期配置），由 create_phase_from_array 统一叠加，
        # 使所有发送路径（优化器 / GUI 一键下发 / CSV / 周期切换）自动一致。分两种
        # 空间，物理上不同，故分开存、按各自空间叠加：
        #  - _phase_overlay: 弧度制相位叠加（离焦），在 弧度→灰度 之前加到输入相位上；
        #  - _base_phase: 灰度制叠加（底相位），在 矫正/LUT 之后、mod 之前叠加。
        self._phase_overlay: npt.NDArray[np.floating] | None = None
        self._base_phase: npt.NDArray[np.uint16] | None = None

        # 相位→灰度补偿查找表（load_lut 加载，create_phase_from_array 中应用）
        self._lut: npt.NDArray[np.uint16] | None = None
        self._lut_dir: Path | None = None

        # 延迟导入SLM SDK
        try:
            import ao_shaping.drivers.slm.santec._slm_win as slm_sdk

            self._slm = slm_sdk
        except ImportError as e:
            raise SantecError(
                f"无法导入SLM SDK (_slm_win): {e}. 请确保已安装Santec SLM驱动程序。"
            ) from e

    def __enter__(self):
        """上下文管理器入口"""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()

    def __repr__(self) -> str:
        """字符串表示"""
        status = "已连接" if self.is_open else "未连接"
        mode_str = "内存模式" if self.video_mode == 0 else "DVI模式"
        return (
            f"Santec("
            f"编号={self.slm_number}, "
            f"状态={status}, "
            f"波长={self.wavelength}nm, "
            f"相位范围=0~2π, "
            f"模式={mode_str}"
            f")"
        )

    @staticmethod
    def shift_phase(phase: npt.NDArray, shift_x: int, shift_y: int) -> npt.NDArray:
        """纯函数: 对相位图施加 X/Y 平移, 空白区域填 0.

        平移数学的唯一实现 (驱动 :meth:`apply_shift` / GUI 预览 / 其他调用方
        共同使用, 保证预览与上屏字节级一致)。shift > 0 向右/下移动
        (scipy.ndimage.shift order=0 最近邻, mode="constant" cval=0 填充),
        shift 约定为 (shift_y, shift_x) —— 注意顺序。

        Args:
            phase: 输入相位图，shape (height, width)
            shift_x: X方向平移像素数（正=右，负=左）
            shift_y: Y方向平移像素数（正=下，负=上）

        Returns:
            平移后的相位图，vacated区域填0，dtype 与输入一致
        """
        if shift_x == 0 and shift_y == 0:
            return phase

        shifted = ndimage.shift(
            phase,
            shift=(shift_y, shift_x),
            order=0,
            mode="constant",
            cval=0,
        )
        return shifted.astype(phase.dtype)

    @property
    def displayed_memory_number(self):
        return self.get_displayed_memory_number()

    @property
    def correction_enabled(self) -> bool:
        """当前是否已加载有效的波前误差矫正数据"""
        return (
            self._correction is not None
            and self._correction.is_valid
            and self._correction.correction_map is not None
        )

    @property
    def correction_csv_path(self) -> Path | None:
        """当前矫正 CSV 文件路径（None 表示未加载）"""
        return self._correction.csv_path if self._correction is not None else None

    @property
    def loaded_config(self) -> dict[str, Any] | None:
        """``open()`` 为本序列号读到的配置文件内容; **从未 open 过**时为 ``None``。

        快照不在 :meth:`close` 时清除, 因此它始终是"本次会话读到的配置", 而不是
        "当前设备状态" (设备状态看 :attr:`wavelength` / ``shift_*`` 等解析后的字段)。

        ``open()`` 已经读过这个文件, 因此需要在打开后立刻取配置的调用方
        (如 GUI 的 ``_sync_slm_session_state``) 直接复用它, 而不是再调一次
        :meth:`load_config` 重读同一份 JSON。
        """
        return self._loaded_config

    # ── LUT (相位→灰度补偿) ─────────────────────

    @property
    def lut(self) -> npt.NDArray[np.uint16] | None:
        """已加载的 inverse_gray 补偿表 (uint16, 长度 ~1024), 无则为 None。"""
        return self._lut

    @property
    def lut_dir(self) -> Path | None:
        """LUT 的加载目录, 无则为 None。"""
        return self._lut_dir

    @property
    def shift_x(self) -> int:
        """X方向平移像素数"""
        return self._shift_x

    @property
    def shift_y(self) -> int:
        """Y方向平移像素数"""
        return self._shift_y

    @property
    def temperature(self):
        """
        读取驱动板与选板 (option board) 的温度。

        Returns
        -------
        (float, float)
            驱动板与选板温度, 单位为摄氏度
        """
        # 注意: Santec 文档建议使用有符号整数, 但头文件请求的是无符号整数。
        drive_temp = ctypes.c_uint32(0)
        option_temp = ctypes.c_uint32(0)

        if (
            res := self._slm.SLM_Ctrl_ReadT(self.slm_number, drive_temp, option_temp)
        ) != SLM_OK:
            raise SantecError(code=res)

        return (drive_temp.value / 10.0, option_temp.value / 10.0)

    @property
    def serial_number(self) -> str | None:
        """SLM 设备标识字符串（driveboard ID / optionboard ID）"""
        return self.get_serial_number()

    @property
    def display_name(self) -> str | None:
        """Display Name（EDID 信息，最长 13 位）"""
        return self.get_display_name()

    @property
    def version(self) -> str | None:
        """版本字符串，格式如 "DLL:2.5.0,Drive:0322,Option:0321,FPGA:0110" """
        return self.get_version()

    @property
    def current_grayscale(self) -> int:
        """当前均匀灰度值（0-1023）"""
        return self.get_current_grayscale()

    # ── open / close ──────────────────────────────────

    def open(self) -> None:
        """打开SLM设备连接

        建立与SLM控制器的通信连接。在调用其他方法前必须先调用此方法。
        打开设备后会自动读取序列号并按优先级加载配置：
          1. __init__() 显式传入的参数（最高优先级）
          2. JSON配置文件（按序列号匹配，如有）
          3. 设备读取的默认值或代码默认值（最低）

        Raises:
            SantecError: 设备连接失败
        """
        if self.is_open:
            # SDK 可能处于不一致状态 —— 尝试核实并恢复
            try:
                self._check_status()
                logger.warning(f"SLM #{self.slm_number} 已经处于打开状态")
                return
            except SantecError:
                # 设备状态异常，强制复位
                logger.warning(f"SLM #{self.slm_number} 状态异常，尝试复位")
                self.is_open = False
                # 尝试关闭以恢复
                with contextlib.suppress(Exception):
                    self._slm.SLM_Ctrl_Close(self.slm_number)
                time.sleep(0.2)

        # 先尝试关闭（确保干净状态）
        with contextlib.suppress(Exception):
            self._slm.SLM_Ctrl_Close(self.slm_number)
        # 短暂延时, 让 SDK 状态稳定
        time.sleep(0.1)

        # 打开设备
        ret = self._slm.SLM_Ctrl_Open(self.slm_number)
        if ret != SLM_OK:
            raise SantecError(f"无法打开SLM #{self.slm_number}", code=ret)

        self.is_open = True
        logger.info(f"成功打开SLM #{self.slm_number}")

        # 等待设备就绪（参考官方demo，应在读序列号前进行）
        self._wait_for_ready()

        # 读取设备标识信息（参考官方文档 3.2.41-3.2.48）
        try:
            self._serial_number = self.get_serial_number()
            logger.info(f"SLM #{self.slm_number} 标识: {self._serial_number}")
        except SantecError as e:
            logger.warning(f"无法读取SLM标识: {e}")
            self._serial_number = None

        # 记录驱动板健康状态 (只读检查)。open() **不抛异常** —— 保守策略:
        # 驱动板不应答时面板不调制, 但打断既有流程比拿到一条无效数据更糟;
        # 因此这里只记 warning 级日志 + 可查询的状态, 由上层在采集实验开始前
        # 显式调用 require_drive_board() 断言 (2026-10-22 静默失效的修复入口)。
        try:
            self.check_drive_board()
        except Exception as e:  # pragma: no cover - 防御性: 健康检查不应影响打开
            # 保留宽泛捕获: check_drive_board() 一路走到 ctypes SDK 的属性访问
            # (_Sdk 上缺 SLM_Ctrl_ReadSDO 时会抛 AttributeError), 失败类型不可枚举;
            # 这里的契约是"健康检查失败不能打断 open()", 收窄会让 SDK 异常逃出。
            logger.debug(f"SLM #{self.slm_number} 驱动板健康检查失败: {e}")
        if self._drive_board_status is not None and not self._drive_board_status.ok:
            logger.warning(
                f"SLM #{self.slm_number} 驱动板 (Drive board) 应答异常: "
                f"{self._drive_board_status.detail} "
                f"⇒ 面板很可能不调制; 采集实验开始前请调用 require_drive_board() 断言, "
                f"否则数据无效且会被误读成光路故障"
            )

        # 如果 board ID 为空，尝试读取产品序列号作为备用标识
        if not self._serial_number:
            try:
                self._serial_number = self.get_product_serial_number(0)
                if self._serial_number:
                    logger.info(
                        f"SLM #{self.slm_number} 产品序列号(drive):"
                        f" {self._serial_number}"
                    )
            except Exception as e:  # 保留宽泛捕获: 同上的 ctypes SDK 读取
                logger.debug(f"读取产品序列号(drive)失败: {e}")

        if not self._serial_number:
            try:
                self._serial_number = self.get_product_serial_number(1)
                if self._serial_number:
                    logger.info(
                        f"SLM #{self.slm_number} 产品序列号(option):"
                        f" {self._serial_number}"
                    )
            except Exception as e:  # 保留宽泛捕获: 同上的 ctypes SDK 读取
                logger.debug(f"读取产品序列号(option)失败: {e}")

        # 按标识加载配置文件
        config: dict = self.load_config()
        # 缓存本次读取结果: open() 之后再取配置无需二次读盘。
        self._loaded_config = config

        # 应用配置参数（波长、平移、刷新率等）
        self._apply_config_params(config)

        # 加载波前误差矫正数据
        self._load_correction(config)

        # 设置波长（如需要）
        self._setup_wavelength()

        # 设置内存模式
        try:
            self._set_memory_mode(self.video_mode)
        except SantecError as e:
            self.is_open = False
            raise SantecError(f"设置内存模式失败: {e}") from e

    def close(self) -> None:
        """关闭SLM设备连接

        断开与SLM控制器的通信连接，释放资源。
        """
        if not self.is_open:
            return

        # 保存当前配置
        self.save_config()

        ret = self._slm.SLM_Ctrl_Close(self.slm_number)
        if ret == SLM_OK:
            logger.info(f"成功关闭SLM #{self.slm_number}")
        else:
            logger.warning(f"关闭SLM #{self.slm_number}时返回错误码: {ret}")

        self.is_open = False

    def reboot(self) -> None:
        """重新启动SLM设备。

        调用SDK的SLM_Ctrl_Reboot函数复位设备USB/控制器状态。
        当设备因快速连续open/close等操作导致SLM_Ctrl_ReadSD挂起时，
        调用此方法可使设备恢复正常通信。

        Raises:
            SantecError: 重启失败
        """
        ret = self._slm.SLM_Ctrl_Reboot(self.slm_number)
        if ret != SLM_OK:
            raise SantecError(f"SLM #{self.slm_number} 重启失败", code=ret)
        logger.info(f"SLM #{self.slm_number} 已重启")
        # 重启后设备需要重新打开
        self.is_open = False
        # 留出时间让设备在重启后稳定下来
        time.sleep(0.5)

    def set_trigger_output(self, enabled: bool) -> None:
        """开关 SLM 控制器的 trigger output (TTL 触发输出)。

        内部调用 SDK 的 ``SLM_Ctrl_WriteTM(slm_number, onoff)``：
        ``enabled=True`` 写入 1 (打开触发输出)，``False`` 写入 0 (关闭)。
        该方法只改触发输出状态，不触碰 ``display_data()`` 的显示/写入时序。

        Args:
            enabled: 是否打开 trigger output。

        Raises:
            RuntimeError: 设备未打开 (经 :meth:`_ensure_open`)。
            SantecError: SDK 返回非 ``SLM_OK`` 错误码。
        """
        self._ensure_open()
        onoff = 1 if enabled else 0
        ret = self._slm.SLM_Ctrl_WriteTM(self.slm_number, onoff)
        if ret != SLM_OK:
            raise SantecError("设置触发输出失败", code=ret)
        logger.debug("SLM #{} trigger output 已{}", self.slm_number, "打开" if enabled else "关闭")

    def get_serial_number(self, timeout: float = 0.0) -> str | None:
        """读取SLM设备标识。

        参考官方文档与 C++ 样例，依次尝试：
        1. SLM_Ctrl_ReadSDO 读取 Drive board / Option board ID
        2. SLM_Ctrl_ReadSD 读取 Drive board ID
        3. SLM_Ctrl_ReadSO 读取 Option board ID

        ⚠️ 第 3 步是**回退**: 选板 (Option board) ID 不是 canonical 身份 ——
        只读到选板 ID 说明**驱动板不应答**, 面板很可能不调制 (2026-10-22 实测:
        此时整轮实验在面板不调制下跑完, 数据全无效却无任何报错)。因此这里
        额外打 warning 级日志, 并把来源记进 :meth:`serial_source`; 采集实验
        开始前请用 :meth:`require_drive_board` 显式断言。

        Args:
            timeout: 已弃用（保留参数兼容旧调用）。

        Returns:
            设备标识字符串，失败时返回 None
        """
        self._ensure_open()

        serial, source = self._read_identity()
        self._serial_source = source

        if source == SERIAL_SOURCE_OPTIONBOARD_FALLBACK:
            logger.warning(
                f"SLM #{self.slm_number} 驱动板 (Drive board) ID 读不到, "
                f"只拿到选板 (Option board) ID={serial} "
                f"⇒ 面板很可能不可驱动 (不调制), 采集到的数据无效; "
                f"需要给 SLM 控制器物理断电重置"
            )
        elif source is None:
            logger.warning(f"SLM #{self.slm_number} 无法读取设备标识")

        return serial

    def serial_source(self) -> SerialSource | None:
        """返回当前设备身份的来源 (最近一次板 ID 读取的结果)。

        Returns:
            - ``"driveboard"``: ReadSDO 读到驱动板 ID —— canonical 身份;
            - ``"driveboard_readsd"``: ReadSDO 没给出驱动板 ID, 但 ReadSD
              (只读驱动板) 读到 —— 仍是 canonical 身份;
            - ``"optionboard_fallback"``: **只**读到选板 ID —— 非 canonical,
              驱动板多半不应答, 面板很可能不调制;
            - ``None``: 三路都读不到板 ID (尚未 open() 或设备完全无应答)。
        """
        return self._serial_source

    def drive_board_status(self) -> DriveBoardStatus | None:
        """返回最近一次记录的驱动板健康状态。

        记录时机: :meth:`open` 与 :meth:`check_drive_board` 之后。从未检查过时
        返回 None。
        """
        return self._drive_board_status

    def check_drive_board(self) -> DriveBoardStatus:
        """只读健康检查: 驱动板 (Drive board) ID 是否可读。

        只调用三路板 ID 读取接口, 不下发任何显示/配置命令, **不改变设备状态**。

        判定依据 (SDK 语义, docs/slm-200/SLMFuncDLL_Programmer's_Guide(v2.5).md
        §3.2.41-3.2.43): ``SLM_Ctrl_ReadSDO`` 一次读两块板的 ID 且**两块都成功
        才返回 SLM_OK**; ``SLM_Ctrl_ReadSD`` 只读驱动板 ID。因此
        "ReadSDO 失败 + ReadSD 失败" 即可判定**驱动板不应答** (与选板是否应答
        无关), 而选板 ID 仍能读到 (ReadSO 成功) 只是说明 USB 链路没全断。

        Returns:
            DriveBoardStatus: ``ok=True`` 表示驱动板 ID 可读 (面板驱动链路在线)。
        """
        self._ensure_open()

        serial, source = self._read_identity()
        ok = source in CANONICAL_SERIAL_SOURCES
        if ok:
            status = DriveBoardStatus(
                ok=True,
                drive_board_id=serial,
                option_board_id=None,
                source=source,
                detail=f"驱动板 ID 可读: {serial} (来源 {source})",
            )
        else:
            option_id = serial if source == SERIAL_SOURCE_OPTIONBOARD_FALLBACK else None
            if option_id:
                detail = f"驱动板 ID 读不到, 只读到选板 ID={option_id}"
            else:
                detail = "驱动板 ID 与选板 ID 都读不到"
            status = DriveBoardStatus(
                ok=False,
                drive_board_id=None,
                option_board_id=option_id,
                source=source,
                detail=detail,
            )

        self._drive_board_status = status
        return status

    def require_drive_board(self) -> str:
        """显式断言驱动板健康 —— **采集实验开始前**调用。

        与 :meth:`check_drive_board` 的区别: 本方法在失败时**抛异常**, 供上层
        在开始采集前硬拦截 (否则面板不调制, 数据无效, 且极易被误读成光路故障)。

        Returns:
            驱动板 ID 字符串。

        Raises:
            SLMDriveBoardError: 驱动板 ID 读不到 (面板很可能不调制)。
        """
        status = self.check_drive_board()
        if status.ok and status.drive_board_id:
            return status.drive_board_id
        raise SLMDriveBoardError(self._drive_board_error_message(status))

    def _drive_board_error_message(self, status: DriveBoardStatus) -> str:
        """构造驱动板不应答的异常消息 (要点齐全, 便于直接贴进实验记录)。"""
        option_id = status.option_board_id
        if option_id:
            seen = f"只读到选板 (Option board) ID={option_id}"
        else:
            seen = "选板 (Option board) ID 也读不到"
        return (
            f"SLM #{self.slm_number} 驱动板 (Drive board) 不应答: "
            f"驱动板 ID 读不到, {seen} "
            f"⇒ 面板很可能不调制 (未调制的整束光直接打到相机), "
            f"此时采集到的数据无效且会被误读成光路故障; "
            f"需要给 SLM 控制器物理断电重置后再采集"
        )

    def _read_identity(self) -> tuple[str | None, SerialSource | None]:
        """按 SDK 语义依次尝试三路板 ID 读取, 返回 (标识, 来源)。

        回退链 (每一步都留 debug 日志, 便于事后从日志复盘身份来源):
          1. ``SLM_Ctrl_ReadSDO`` —— 一次读驱动板+选板 ID, 全成功才返回 SLM_OK;
          2. ``SLM_Ctrl_ReadSD``  —— 只读驱动板 ID;
          3. ``SLM_Ctrl_ReadSO``  —— 只读选板 ID (**非 canonical**)。

        "ReadSDO 失败 + ReadSD 失败 + ReadSO 成功" 说明**驱动板不应答**:
        此时若静默把选板 ID 当设备身份, 面板其实不调制, 整轮实验数据无效
        (2026-10-22 15:33 实测)。
        """
        drive_id = ctypes.create_string_buffer(16)
        option_id = ctypes.create_string_buffer(16)

        ret = self._slm.SLM_Ctrl_ReadSDO(self.slm_number, drive_id, option_id)
        if ret == SLM_OK:
            serial = drive_id.value.decode("utf-8").strip()
            if serial:
                logger.debug(f"SLM #{self.slm_number} driveboardID: {serial}")
                return serial, SERIAL_SOURCE_DRIVEBOARD
            serial = option_id.value.decode("utf-8").strip()
            if serial:
                logger.debug(f"SLM #{self.slm_number} optionboardID: {serial}")
                return serial, SERIAL_SOURCE_OPTIONBOARD_FALLBACK

        device_id = ctypes.create_string_buffer(16)
        ret = self._slm.SLM_Ctrl_ReadSD(self.slm_number, device_id)
        if ret == SLM_OK:
            serial = device_id.value.decode("utf-8").strip()
            if serial:
                logger.debug(f"SLM #{self.slm_number} driveboardID(ReadSD): {serial}")
                return serial, SERIAL_SOURCE_DRIVEBOARD_READSD

        option_only = ctypes.create_string_buffer(16)
        ret = self._slm.SLM_Ctrl_ReadSO(self.slm_number, option_only)
        if ret == SLM_OK:
            serial = option_only.value.decode("utf-8").strip()
            if serial:
                logger.debug(f"SLM #{self.slm_number} optionboardID(ReadSO): {serial}")
                return serial, SERIAL_SOURCE_OPTIONBOARD_FALLBACK

        return None, None

    def get_product_serial_number(self, board: int = 0) -> str | None:
        """读取产品序列号（标签上的 12 位数字）。

        Args:
            board: 0=驱动板 (Drive board), 1=选板 (Option board)

        Returns:
            12 位产品序列号字符串，失败时返回 None
        """
        self._ensure_open()
        buf = ctypes.create_string_buffer(16)
        ret = self._slm.SLM_Ctrl_ReadPS(self.slm_number, board, buf)
        if ret == SLM_OK:
            serial = buf.value.decode("utf-8").strip()
            if serial:
                return serial
        return None

    def get_lcos_serial_number(self, board: int = 0) -> str | None:
        """读取 LCOS 产品序列号（最长 20 位数字）。

        Args:
            board: 0=驱动板 (Drive board), 1=选板 (Option board)

        Returns:
            LCOS 序列号字符串，失败时返回 None
        """
        self._ensure_open()
        buf = ctypes.create_string_buffer(32)
        ret = self._slm.SLM_Ctrl_ReadLS(self.slm_number, board, buf)
        if ret == SLM_OK:
            serial = buf.value.decode("utf-8").strip()
            if serial:
                return serial
        return None

    def get_display_name(self) -> str | None:
        """读取 Display Name（EDID 信息，最长 13 位）。

        Returns:
            Display Name 字符串，失败时返回 None
        """
        self._ensure_open()
        buf = ctypes.create_string_buffer(16)
        ret = self._slm.SLM_Ctrl_ReadPN(self.slm_number, buf)
        if ret == SLM_OK:
            name = buf.value.decode("utf-8").strip()
            if name:
                return name
        return None

    def get_version(self) -> str | None:
        """读取版本信息。

        Returns:
            版本字符串，格式如 "DLL:2.5.0,Drive:0322,Option:0321,FPGA:0110"
        """
        self._ensure_open()
        buf = ctypes.create_string_buffer(64)
        ret = self._slm.SLM_Ctrl_ReadVR(self.slm_number, buf)
        if ret == SLM_OK:
            version = buf.value.decode("utf-8").strip()
            if version:
                return version
        return None

    def get_device_info(self) -> dict[str, Any]:
        """收集所有可用的设备标识信息。

        ⚠️ ``driveboard_id`` 只在**驱动板确实应答**时才有值; 身份回退到选板
        ID 时它是 None, 选板 ID 记在 ``optionboard_id``, 回退事实记在
        ``serial_source`` (2026-10-22 实测: 把选板 ID 当成 driveboard_id 写进
        实验报告, 会把一台不调样的设备记成正常设备)。

        Returns:
            包含 driveboard_id, optionboard_id, serial_source, identity_id,
            product_serial, lcos_serial, display_name, version 的字典
        """
        info: dict[str, Any] = {}
        try:
            status = self.check_drive_board()
            info["driveboard_id"] = status.drive_board_id
        except (SantecError, RuntimeError) as e:
            logger.debug(f"读取 driveboard_id 失败: {e}")
            info["driveboard_id"] = None

        # 身份来源与当前持有的标识 (可能是回退到选板 ID 的)
        info["serial_source"] = self._serial_source
        info["identity_id"] = self._serial_number

        try:
            info["optionboard_id"] = self._read_option_id()
        except (SantecError, RuntimeError) as e:
            logger.debug(f"读取 optionboard_id 失败: {e}")

        try:
            info["product_serial"] = self.get_product_serial_number(0)
            if not info["product_serial"]:
                info["product_serial"] = self.get_product_serial_number(1)
        except (SantecError, RuntimeError) as e:
            logger.debug(f"读取 product_serial 失败: {e}")

        try:
            info["lcos_serial"] = self.get_lcos_serial_number(0)
            if not info["lcos_serial"]:
                info["lcos_serial"] = self.get_lcos_serial_number(1)
        except (SantecError, RuntimeError) as e:
            logger.debug(f"读取 lcos_serial 失败: {e}")

        try:
            info["display_name"] = self.get_display_name()
        except (SantecError, RuntimeError) as e:
            logger.debug(f"读取 display_name 失败: {e}")

        try:
            info["version"] = self.get_version()
        except (SantecError, RuntimeError) as e:
            logger.debug(f"读取 version 失败: {e}")

        return info

    def get_displayed_memory_number(self) -> int | None:
        """读取当前正在显示的内存编号。"""
        self._ensure_open()
        memory_number = ctypes.c_uint32(0)
        ret = self._slm.SLM_Ctrl_ReadDS(self.slm_number, ctypes.byref(memory_number))
        if ret != SLM_OK:
            raise SantecError("读取当前显示内存失败", code=ret)
        return memory_number.value or None

    def get_current_grayscale(self) -> int:
        """读取当前均匀灰度值。"""
        self._ensure_open()
        gray = ctypes.c_ushort(0)
        ret = self._slm.SLM_Ctrl_ReadGS(self.slm_number, ctypes.byref(gray))
        if ret != SLM_OK:
            raise SantecError("读取当前灰度值失败", code=ret)
        return gray.value

    def get_displayed_phase(self) -> tuple[npt.NDArray[np.uint16] | None, str]:
        """获取当前显示的相位缓存及其来源说明。

        Returns:
            (phase_gray, source) 元组。`phase_gray` 为 uint16 灰度相位图。
        """
        self._ensure_open()

        try:
            memory_number = self.get_displayed_memory_number()
        except SantecError:
            memory_number = self._displayed_memory_number

        if memory_number is not None:
            self._displayed_memory_number = memory_number
            phase = self._memory_phase_cache.get(memory_number)
            if phase is not None:
                self._displayed_phase_cache = phase
                return phase.copy(), f"内存槽 {memory_number}"
            return None, f"内存槽 {memory_number}（未缓存，无法从设备读回整幅相位）"

        if self._displayed_phase_cache is not None:
            return self._displayed_phase_cache.copy(), "直接显示缓存"

        return None, "当前显示相位未缓存，且 SDK 不支持直接读回显存图像"

    def set_wavelength(self, wavelength: int, save_to_device: bool = True) -> None:
        """设置SLM工作波长

        设置SLM的工作波长（固定使用0~2π相位范围）。此操作可能需要约40秒完成。
        通常只需在首次使用或更换波长时调用一次。

        Args:
            wavelength: 工作波长（nm），例如 1064，范围 450-1600
            save_to_device: 是否保存到SLM控制器，默认为True

        Raises:
            SantecError: 设置失败或参数无效
            RuntimeError: 设备未打开
        """
        self._ensure_open()
        wavelength = int(wavelength)
        # 在设备控制函数中进行参数验证
        if not WAVELENGTH_MIN <= wavelength <= WAVELENGTH_MAX:
            raise SantecError(
                f"波长必须在{WAVELENGTH_MIN}-{WAVELENGTH_MAX}nm之间，当前: {wavelength}"
            )

        logger.info(f"设置波长 {wavelength}nm (0~2π相位范围)...")

        # 固定使用 2π 相位范围 (200 = 2*pi)
        phase_range = 200

        # 设置波长和相位范围
        res = self._slm.SLM_Ctrl_WriteWL(self.slm_number, wavelength, phase_range)
        if res != SLM_OK:
            raise SantecError(
                f"设置波长/相位范围失败，输入波长为{wavelength}", code=res
            )

        # 保存到设备
        if save_to_device:
            ret = self._slm.SLM_Ctrl_WriteAW(self.slm_number)
            if ret != SLM_OK:
                raise SantecError("保存波长设置失败", code=ret)

        self.wavelength = wavelength
        self.get_wavelength_info()
        logger.info(
            f"波长设置完成: {wavelength}nm, "
            f"相位范围: 0~2π, "
            f"2π对应灰度值: {self._max_gray}"
        )

    def get_wavelength_info(self) -> tuple[int, int]:
        """获取当前波长设置信息

        Returns:
            (wavelength_nm, max_grayscale_for_2pi) 元组。第二项是**设备物理**
            2π 灰度（诊断/上报用，如 993 @1064 nm）；弧度→灰度编码一律用
            :func:`Santec.encoding_max_grayscale` (配置 ``[slm] two_pi_grayscale``,
            缺省 1023)，不要拿它当编码标度。

        Raises:
            SantecError: 读取失败
            RuntimeError: 设备未打开
        """
        self._ensure_open()

        wavelength = ctypes.c_uint32(0)
        phase = ctypes.c_uint32(0)

        res = self._slm.SLM_Ctrl_ReadWL(
            self.slm_number, ctypes.byref(wavelength), ctypes.byref(phase)
        )
        if res != SLM_OK:
            raise SantecError("读取波长信息失败", code=res)

        wavelength = int(wavelength.value)
        phase_pi = phase.value / 100.0
        if phase_pi <= 0:
            logger.warning(
                f"SLM #{self.slm_number}: SLM_Ctrl_ReadWL returned phase=0;"
                " device wavelength not set"
            )
            # 设备的波长相位表尚未编程。记住这一点, 使 `_setup_wavelength()` 即便
            # 请求波长在数值上相等也强制执行一次 `set_wavelength()` 写入 ——
            # 否则相位表保持未设置, 面板完全不加相位 (CCD 看不到任何变化)。
            self._wavelength_phase_unset = True
            self._max_gray = self.MAX_GRAYSCALE_VALUE
            return (
                self.wavelength if self.wavelength is not None else 1064,
                self._max_gray,
            )
        raw = int(2.0 / phase_pi * self.MAX_GRAYSCALE_VALUE)
        self._max_gray = max(1, min(raw, self.MAX_GRAYSCALE_VALUE))
        self._wavelength_phase_unset = False
        if raw != self._max_gray:
            logger.warning(
                f"SLM #{self.slm_number}: 计算2π灰度值 {raw} 超出硬件范围 "
                f"[1, {self.MAX_GRAYSCALE_VALUE}]，已钳位至 {self._max_gray}"
            )
            logger.info(f"当前波长: {wavelength}nm, 2π对应灰度值: {self._max_gray}")
        else:
            logger.debug(f"当前波长: {wavelength}nm, 2π对应灰度值: {self._max_gray}")

        return wavelength, self._max_gray

    def calibrate_wavelength(
        self, wavelength: int, save_to_device: bool = False
    ) -> tuple[int, int]:
        """自校正波长，正确计算 2π 对应的灰度值并更新内部状态。

        将设备设为指定波长 + 2π 相位范围，从设备读取实际相位响应并
        计算校正后的 2π 灰度值（即 _max_gray）。

        与 :meth:`set_wavelength` 的区别:
          - 默认**不写 EEPROM** (``save_to_device=False``)，
            避免不必要的 ~40 秒 EEPROM 写入
          - 返回校正后的 ``(wavelength_nm, max_grayscale_for_2pi)`` 元组

        Args:
            wavelength: 工作波长（nm），取值范围 450-1600。
            save_to_device: 是否将波长设置保存到 SLM 控制器 EEPROM，
                默认 ``False``。

        Returns:
            校正后的 ``(wavelength_nm, max_grayscale_for_2pi)`` 元组。

        Raises:
            SantecError: 自校正失败（SDK 通信错误、参数无效等）。
            RuntimeError: 设备未打开。
        """
        self._ensure_open()
        wavelength = int(wavelength)
        if not WAVELENGTH_MIN <= wavelength <= WAVELENGTH_MAX:
            raise SantecError(
                f"波长必须在 {WAVELENGTH_MIN}-{WAVELENGTH_MAX}nm 之间，"
                f"当前: {wavelength}"
            )

        logger.info(f"波长自校正: {wavelength}nm (0~2π 相位范围)...")

        # 写入波长 + 2π 相位范围到设备 RAM（200 = 2*pi）
        phase_range = 200
        res = self._slm.SLM_Ctrl_WriteWL(self.slm_number, wavelength, phase_range)
        if res != SLM_OK:
            raise SantecError(
                f"自校正失败: SLM_Ctrl_WriteWL 返回错误 (wavelength={wavelength})",
                code=res,
            )

        # 可选：保存到 EEPROM
        if save_to_device:
            ret = self._slm.SLM_Ctrl_WriteAW(self.slm_number)
            if ret != SLM_OK:
                raise SantecError(
                    "自校正失败: SLM_Ctrl_WriteAW (EEPROM) 返回错误", code=ret
                )

        # 读取设备实际值，计算并校正 _max_gray
        self.wavelength = wavelength
        wavelength_nm, max_gray = self.get_wavelength_info()

        logger.info(f"波长自校正完成: {wavelength_nm}nm, 2π 对应灰度值: {max_gray}")

        return wavelength_nm, max_gray

    def set_grayscale(self, gs: int) -> None:
        """设置SLM灰度值（均匀显示）

        将SLM设置为均匀的灰度值，用于测试或重置。

        Args:
            gs: 灰度值（0-1023）

        Raises:
            RuntimeError: 设备未打开
            ValueError: 灰度值超出范围
        """
        self._ensure_open()

        # 在设备控制函数中进行参数验证
        if not GRAYSCALE_MIN <= gs <= GRAYSCALE_MAX:
            raise ValueError(
                f"灰度值必须在{GRAYSCALE_MIN}-{GRAYSCALE_MAX}之间，当前: {gs}"
            )

        ret = self._slm.SLM_Ctrl_WriteGS(self.slm_number, gs)
        if ret != SLM_OK:
            raise SantecError("设置灰度值失败", code=ret)
        self._displayed_memory_number = None
        self._displayed_phase_cache = np.full(
            (self.Panel_Res[1], self.Panel_Res[0]),
            gs,
            dtype=np.uint16,
        )
        logger.debug(f"SLM #{self.slm_number} 灰度值设置为 {gs}")

    def set_shift(self, shift_x: int, shift_y: int) -> None:
        """设置平移参数

        Args:
            shift_x: X方向平移像素数（正=右，负=左）
            shift_y: Y方向平移像素数（正=下，负=上）
        """
        self._shift_x = shift_x
        self._shift_y = shift_y
        logger.info(
            f"SLM #{self.slm_number} 平移参数已更新:"
            f" shift_x={shift_x}, shift_y={shift_y}"
        )

    @retry(
        stop_max_attempt_number=3,
        wait_fixed=100,
        retry_on_exception=_is_retryable_santec_error,
    )
    def _write_phase(
        self,
        phase: npt.NDArray[np.uint16],
        memory_number: int = 1,
        memory_mode: int = MEMORY_MODE_INTERNAL,
    ) -> None:
        """将相位数据写入SLM内存

        将NumPy数组格式的相位数据写入SLM的指定内存位置。
        数据类型必须是uint16，表示10位灰度值（0-1023）。

        Args:
            phase: 相位数据数组，shape为(height, width)，dtype为uint16
            memory_number: 内存位置编号（1-128），默认为1
            memory_mode: 内存模式，默认为内部内存模式

        Raises:
            SantecError: 写入失败
            ValueError: 数据格式错误
            RuntimeError: 设备未打开
        """
        self._ensure_open()

        if self.video_mode != VideoMode.Memory:
            raise RuntimeError("必须在内存模式下才能写入相位数据")

        # 在设备控制函数中进行参数验证
        if not MEMORY_NUMBER_MIN <= memory_number <= MEMORY_NUMBER_MAX:
            raise ValueError(
                f"内存编号必须在{MEMORY_NUMBER_MIN}-{MEMORY_NUMBER_MAX}"
                f"之间，当前: {memory_number}"
            )

        # 验证数据类型和形状
        if phase.dtype != np.uint16:
            phase = phase.astype(np.uint16)

        if phase.ndim != 2:
            raise ValueError(f"相位数据必须是2D数组，当前维度: {phase.ndim}")

        # 原样写入内存 (raw 路径: 底相位/矫正叠加已在此完成, 不再重复处理)
        self._write_to_memory(phase, memory_number, memory_mode)

    def _display_memory(self, memory_number: int) -> None:
        """显示指定内存中的相位图

        将指定内存位置的相位数据显示到SLM上。

        Args:
            memory_number: 内存位置编号（1-128）

        Raises:
            SantecError: 显示失败
            RuntimeError: 设备未打开
            ValueError: 内存编号无效
        """
        self._ensure_open()

        # 在设备控制函数中进行参数验证
        if not MEMORY_NUMBER_MIN <= memory_number <= MEMORY_NUMBER_MAX:
            raise ValueError(
                f"内存编号必须在{MEMORY_NUMBER_MIN}-{MEMORY_NUMBER_MAX}"
                f"之间，当前: {memory_number}"
            )

        ret = self._slm.SLM_Ctrl_WriteDS(self.slm_number, memory_number)
        if ret != SLM_OK:
            raise SantecError(f"显示内存#{memory_number}失败", code=ret)

        # 固件陷阱: display_memory 对"正在显示的同一槽位"被视为 no-op,
        # LCOS 面板不会刷新——若刚对该槽重写了新相位, 新图案不会上屏。
        if self._displayed_memory_number == memory_number:
            logger.warning(
                f"SLM #{self.slm_number} 连续两次 display_memory 同一内存槽 "
                f"#{memory_number}: 固件视为 no-op, LCOS 面板不会刷新, "
                "新写入的相位不会生效。请轮换到其他槽位"
                "（display_data() 内部已自动轮换 127 个槽位）"
            )

        self._displayed_memory_number = memory_number
        self._displayed_phase_cache = self._memory_phase_cache.get(memory_number)

    def _display_video(self, phase):
        # 验证数据类型和形状
        if phase.dtype != np.uint16:
            raise ValueError(f"相位数据类型必须是uint16，当前: {phase.dtype}")

        if phase.ndim != 2:
            raise ValueError(f"相位数据必须是2D数组，当前维度: {phase.ndim}")

        # 应用平移
        phase = self._apply_shift(phase)

        height, width = phase.shape

        # 创建ctypes指针
        dat = (ctypes.c_ushort * (width * height))()
        ctypes.memmove(dat, phase.ctypes.data, phase.nbytes)

        ret = self._slm.SLM_Disp_Data(self.slm_number, width, height, 0, dat)

        if ret != SLM_OK:
            raise SantecError("显示相位数据失败", code=ret)

        self._displayed_memory_number = None
        self._displayed_phase_cache = phase.copy()
        logger.debug("相位数据显示")

    def _read_displayed_slot_safe(self) -> int | None:
        """尽力读取当前显示的内存槽。

        不可用时返回 ``None`` —— 在 ``set_grayscale`` 模式下读取该槽会抛出错误码 1,
        在那里属于正常现象 (没有内存槽处于显示状态)。
        """
        try:
            slot = self.get_displayed_memory_number()
        except (SantecError, RuntimeError):  # 内存模式之外, 错误码 1 属正常
            return None
        return int(slot) if isinstance(slot, int) else None

    def display_data(
        self,
        phase_gray: npt.NDArray[np.uint16],
        wait_time_s: float | None = None,
        memory_number: int | None = None,
        memory_mode: int = MEMORY_MODE_INTERNAL,
    ) -> int:
        """将相位数据写入内存并显示，等待像素翻转完成。

        ⚠️ **灰度上限是 1023（10-bit）**：2026-10-23 实测，写 1024 会**回绕成 0**
        （灰度 0/1023/1024 三档平场的相机均值 0.20193 / 0.20478 / 0.20201 ——
        1024 与 0 无法区分）。因此本方法在写入前把数组**硬钳到 1023**并记一条
        warning，避免 2π 的像素被悄悄变成 0 相位。码空间的"1024 级"只体现在
        标度上（0…1023 共 1024 个码），不是一个可取的值。

        像素下发后的等待时间语义:
          - ``wait_time_s=None`` 或 ``< 0``: 自动估算。按相邻两帧之间最大灰度变化
            相对 2π 满量程（``_max_gray``）的比例线性推算翻转等待时间
            （上限 ``MAX_PIXEL_FLIP_TIME_S``，见 :meth:`_estimate_pixel_flip_wait`）。
            首帧（无上一帧基准）时保守等待最大翻转时间。
          - ``wait_time_s=0``: 不等待，调用方自行负责时序。
          - ``wait_time_s>0``: 使用给定的固定等待时间（秒）。

        Args:
            phase_gray: 相位灰度数组，shape (h, w)，dtype uint16
            wait_time_s: 显示后的等待时间（秒）；None 或负值表示自动估算
            memory_number: 内存位置编号（1-128）；None 则自动轮换槽位（默认）
            memory_mode: 内存模式，默认为内部内存模式

        Raises:
            SantecError: 写入或显示失败
            RuntimeError: 设备未打开
        """
        self._ensure_open()
        # 1024 会回绕成 0（2026-10-23 实测：灰度 0/1023/1024 平场的相机均值
        # 0.20193 / 0.20478 / 0.20201，1024 与 0 无法区分）⇒ 发送前硬钳到 1023，
        # 绝不把越界码送给面板（否则 2π 的像素会变成 0 相位）。
        phase_gray = np.asarray(phase_gray)
        if phase_gray.size and int(phase_gray.max()) > self.MAX_GRAYSCALE_VALUE:
            logger.warning(
                "display_data: 灰度最大值 {} 超过 10-bit 上限 {}（写 1024 会回绕成 0），已钳位",
                int(phase_gray.max()), self.MAX_GRAYSCALE_VALUE,
            )
            phase_gray = np.minimum(phase_gray, self.MAX_GRAYSCALE_VALUE).astype(np.uint16)
        # 在显示前记录当前已显示相位，用于计算最大灰度变化
        # （display_memory/display_video 会同步更新 _displayed_phase_cache）
        prev_phase = self._displayed_phase_cache

        if self.video_mode == VideoMode.DVI:
            self._display_video(phase_gray)
        elif self.video_mode == VideoMode.Memory:
            if memory_number is not None:
                self._write_phase(phase_gray, memory_number, memory_mode)
                self._display_memory(memory_number)
            else:
                self._current_memory_slot = (
                    self._current_memory_slot + 1
                ) % MAX_MEM_SLOTS
                target_slot = self._current_memory_slot + 1
                # display_memory(slot) 在该槽位已被显示时是固件 NO-OP。
                # `_current_memory_slot` 是进程内计数器 (构造时置为 1, 并非从设备
                # 读取), 所以 open 之后的首次写入可能与面板当前显示的内容撞槽 ——
                # 例如别的进程/GUI 留下的相位 —— 从而静默地什么都不做。跳过当前
                # 显示槽, 保证轮换一定改变它。
                displayed = self._read_displayed_slot_safe()
                if displayed is not None and target_slot == displayed:
                    self._current_memory_slot = (
                        self._current_memory_slot + 1
                    ) % MAX_MEM_SLOTS
                    target_slot = self._current_memory_slot + 1
                self._write_phase(phase_gray, target_slot, memory_mode)
                self._display_memory(target_slot)

        if wait_time_s is None or wait_time_s < 0:
            wait_time_s = self._estimate_pixel_flip_wait(phase_gray, prev_phase)
            logger.debug(
                f"SLM #{self.slm_number} 自动等待 {wait_time_s * 1000:.1f}ms "
                "(按最大灰度变化估算)"
            )

        if wait_time_s > 0:
            time.sleep(wait_time_s)

        return memory_number if memory_number else target_slot

    def display_phase(
        self,
        phase_rad: npt.NDArray[np.floating],
        wait_time_s: float | None = None,
        memory_number: int | None = None,
        memory_mode: int = MEMORY_MODE_INTERNAL,
    ) -> int:
        """在 SLM 上显示弧度制相位矩阵。

        便捷封装: 先经 :meth:`create_phase_from_array` 把弧度相位数组转换为 SLM
        灰度, 再经 :meth:`display_data` 显示。

        Args:
            phase_rad: 弧度制相位数组 (0–2π), shape (height, width)。
            wait_time_s: 显示等待时间 (秒); ``None`` = 自动估算 (默认)。
            memory_number: 内存位置编号（1-128）；None 则自动轮换槽位（默认）
            memory_mode: 内存模式，默认为内部内存模式

        Raises:
            SantecError: 写入或显示失败。
            RuntimeError: 设备未打开。
        """
        phase_gray = self.create_phase_from_array(phase_rad)
        return self.display_data(
            phase_gray,
            wait_time_s=wait_time_s,
            memory_number=memory_number,
            memory_mode=memory_mode,
        )

    @staticmethod
    def load_gray_from_csv(
        filepath: str | Path,
        skiprows: int = 1,
        delimiter: str = ",",
        panel_resolution: tuple[int, int] | None = None,
    ) -> npt.NDArray[np.uint16]:
        """从CSV文件加载灰度数据

        CSV格式:
        - 第1行第1列: "Y/X" (标题), 第1行第2~1921列: 0~1919 (列索引)
        - 第2~1201行第1列: 0~1199 (行索引)
        - 数据区域: 0~2^GRAY_SCALE_BITS-1 之间的整数 (最大1023)
        - 示例文件: C:\\santec\\SLM-200\\Files\\All 1023.csv

        Args:
            filepath: CSV文件路径
            skiprows: 跳过的行数，默认为1（跳过标题行）
            delimiter: 分隔符，默认为逗号
            panel_resolution: 面板分辨率 (宽, 高)，默认取 PANEL_RES

        Returns:
            灰度数据数组，shape=(1200, 1920)，dtype=uint16

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: CSV 格式校验失败（标题、尺寸、值范围）
        """
        if panel_resolution is None:
            panel_resolution = PANEL_RES
        return WavefrontCorrection.load_gray_from_csv(
            filepath,
            skiprows=skiprows,
            delimiter=delimiter,
            panel_resolution=panel_resolution,
        )

    @staticmethod
    def csv_to_phase(
        filepath: str | Path,
        skiprows: int = 1,
        delimiter: str = ",",
    ) -> npt.NDArray[np.float64]:
        """将CSV中的灰度矩阵（0~2^GRAY_SCALE_BITS-1）还原为弧度制相位数组。

        将CSV文件中的原始灰度值（0~1023）按设备常量 :func:`get_max_grayscale`
        转换为弧度制相位（0~2π），然后可用于 :meth:`create_phase_from_array`
        进行最终的相位→灰度转换。

        Args:
            filepath: CSV文件路径
            skiprows: 跳过的行数，默认为1（跳过标题行）
            delimiter: 分隔符，默认为逗号

        Returns:
            弧度制相位数组，dtype=float64，形状与CSV数据一致
        """
        return WavefrontCorrection.csv_to_phase(
            filepath, skiprows=skiprows, delimiter=delimiter
        )

    @staticmethod
    def save_phase_to_csv(
        phase_rad: npt.NDArray[np.floating],
        filepath: str | Path | io.BufferedIOBase | io.TextIOBase,
        delimiter: str = ",",
        panel_resolution: tuple[int, int] | None = None,
    ) -> None:
        """将弧度制相位矩阵导出为带行列索引的 CSV。

        CSV格式与 :meth:`load_gray_from_csv` 保持一致：首行首列为 ``Y/X``，
        首列是行索引，首行其余列是列索引；数据区保存弧度制相位值。

        Args:
            phase_rad: 弧度制相位数组，shape 必须等于 ``PANEL_RES`` 的 ``(高, 宽)``
            filepath: 输出文件路径，或可写入字节/文本的流
            delimiter: CSV 分隔符，默认为逗号
            panel_resolution: 面板分辨率 (宽, 高)，默认取 PANEL_RES

        Raises:
            ValueError: 相位数组维度、尺寸或数值无效
        """
        if panel_resolution is None:
            panel_resolution = PANEL_RES
        WavefrontCorrection.save_phase_to_csv(
            phase_rad,
            filepath,
            delimiter=delimiter,
            panel_resolution=panel_resolution,
        )

    @staticmethod
    def save_gray_to_csv(
        gray: npt.NDArray[np.integer],
        filepath: str | Path | io.BufferedIOBase | io.TextIOBase,
        delimiter: str = ",",
    ) -> None:
        """将灰度矩阵导出为 Santec 校正文件格式的 CSV。

        输出可直接交给 :meth:`load_gray_from_csv` 加载（往返一致），与
        :meth:`save_phase_to_csv` 保留相同的 ``Y/X`` 行列索引布局，但数据区
        保存的是 **原始灰度整数**（0~1023）而非弧度——这是 Santec 校正文件
        （如 ``All 1023.csv``）的格式，与弧度导出互补。

        Args:
            gray: 灰度数组（uint16 或整数 dtype），shape 必须等于
                ``PANEL_RES`` 的 ``(高, 宽)``
            filepath: 输出文件路径，或可写入字节/文本的流
            delimiter: CSV 分隔符，默认为逗号

        Raises:
            ValueError: 灰度数组维度、尺寸、数值类型或取值范围无效
        """
        phase = np.asarray(gray)
        if phase.ndim != 2:
            raise ValueError(f"灰度数据必须是2D数组，当前维度: {phase.ndim}")

        target_h, target_w = PANEL_RES[1], PANEL_RES[0]
        if phase.shape != (target_h, target_w):
            raise ValueError(
                f"灰度尺寸错误: {phase.shape}，应与 SLM 面板分辨率一致 "
                f"({target_h}, {target_w})"
            )
        if not np.issubdtype(phase.dtype, np.integer):
            raise ValueError(f"灰度值必须是整数，当前 dtype: {phase.dtype}")
        if phase.min() < GRAYSCALE_MIN or phase.max() > GRAYSCALE_MAX:
            raise ValueError(
                f"灰度值越界: 范围 [{phase.min()}, {phase.max()}]，"
                f"允许范围 [{GRAYSCALE_MIN}, {GRAYSCALE_MAX}]"
            )

        output = io.StringIO()
        output.write(
            delimiter.join(["Y/X", *(str(index) for index in range(target_w))])
        )
        output.write("\n")

        indexed_gray = np.column_stack(
            (np.arange(target_h, dtype=np.int64), phase.astype(np.int64))
        )
        np.savetxt(
            output,
            indexed_gray,
            delimiter=delimiter,
            fmt=["%d", *["%d"] * target_w],
        )
        content = output.getvalue()

        if isinstance(filepath, (str, Path)):
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        else:
            if isinstance(filepath, io.TextIOBase):
                filepath.write(content)
            else:
                filepath.write(content.encode("utf-8"))

        logger.info(
            f"灰度数据已导出: 形状={phase.shape}, 范围=[{phase.min()}, {phase.max()}]"
        )

    def set_phase_overlay(
        self, phase_rad: npt.NDArray[np.floating] | None
    ) -> None:
        """设置弧度制相位叠加层（离焦等 T4 叠加）。

        在 :meth:`create_phase_from_array` 中、``_resize_to_panel`` 之后、
        弧度→灰度转换之前以弧度加到输入相位上。``None`` 表示清除叠加层。
        形状不匹配时不覆盖（避免静默错位），由调用方保证尺寸。
        """
        if phase_rad is None:
            self._phase_overlay = None
            return
        # 存副本：调用方之后修改输入数组不能静默改变驱动上的叠加层。
        self._phase_overlay = np.array(phase_rad, dtype=np.float64, copy=True)

    def get_phase_overlay(self) -> npt.NDArray[np.floating] | None:
        """返回当前弧度制相位叠加层的副本，无叠加时返回 None。"""
        if self._phase_overlay is None:
            return None
        return self._phase_overlay.copy()

    def set_base_phase(
        self, phase_gray: npt.NDArray[np.uint16] | None
    ) -> None:
        """设置灰度制底相位叠加层。

        在 :meth:`create_phase_from_array` 中、矫正/LUT 之后、最终 ``mod`` 之前
        以灰度叠加。``None`` 表示清除。``phase_gray`` 来自 :meth:`get_displayed_phase`
        （uint16 灰度，2π 满量程对应 ``encoding_max_grayscale()``，
        即配置 ``[slm] two_pi_grayscale``，缺省 1023）。
        """
        if phase_gray is None:
            self._base_phase = None
            return
        # 存副本：调用方之后修改输入数组不能静默改变驱动上的底相位。
        self._base_phase = np.array(phase_gray, dtype=np.uint16, copy=True)

    def get_base_phase(self) -> npt.NDArray[np.uint16] | None:
        """返回当前灰度制底相位的副本，无叠加时返回 None。"""
        if self._base_phase is None:
            return None
        return self._base_phase.copy()

    def create_phase_from_array(
        self, phase_rad: npt.NDArray[np.floating], max_grayscale: int | None = None
    ) -> npt.NDArray[np.uint16]:
        """把弧度制相位值转换为 SLM 灰度值。

        把弧度制相位值 (0-2π) 转换为 SLM 灰度 (0-1023)。

        Args:
            phase_rad: 弧度制相位数组 (0-2π), shape (height, width)。
            max_grayscale: 2π 弧度对应的灰度值。``None`` (默认) 按用户配置
                ``[slm] two_pi_grayscale`` (缺省 1023, 见
                :func:`Santec.encoding_max_grayscale` /
                :mod:`ao_shaping.utils.slm.gray_scale`); 传数字则强制用该标度
                (诊断 / 复现历史数据时用)。设备相位表回报的物理 2π 灰度
                ``_max_gray`` (993 @1064 nm) 只作诊断, **不参与**编码。

        Returns:
            灰度相位数组, dtype=uint16。
        """
        if max_grayscale is None:
            max_grayscale = self.encoding_max_grayscale()

        # 调整矩阵shape为SLM面板分辨率 (height, width)
        # 裁切/补零逻辑唯一实现在 _resize_to_panel → WavefrontCorrection.resize_to_panel
        h, w = phase_rad.shape
        target_h, target_w = self.Panel_Res[1], self.Panel_Res[0]
        if (h, w) != (target_h, target_w):
            if h > target_h or w > target_w:
                logger.info(
                    f"输入相位图尺寸 ({h}, {w}) 超过SLM面板 ({target_h}, {target_w})，"
                    f"将从中心裁切"
                )
            else:
                logger.warning(
                    f"输入相位图尺寸 ({h}, {w}) 小于SLM面板 ({target_h}, {target_w})，"
                    f"将在四周补0"
                )
        phase_rad = self._resize_to_panel(phase_rad)

        # 确保 max_grayscale 有有效值
        assert max_grayscale is not None, "max_grayscale should be calculated"
        np.nan_to_num(phase_rad, copy=False, nan=0)
        # 确保输入是float类型以便计算
        phase_rad = phase_rad.astype(np.float64)

        # 叠加弧度制相位叠加层（离焦等 T4 叠加）：相位空间，先于弧度→灰度转换，
        # 使矫正/LUT/平移照常作用于合成相位。尺寸必须匹配面板，否则告警并跳过
        # （叠加是修正层，不卡核心发送路径）。
        if self._phase_overlay is not None:
            if self._phase_overlay.shape == phase_rad.shape:
                phase_rad = phase_rad + self._phase_overlay
            else:
                logger.warning(
                    f"相位叠加层尺寸 {self._phase_overlay.shape} 与面板 "
                    f"{phase_rad.shape} 不一致，已跳过叠加（请检查离焦/底相位设置）"
                )

        # 将弧度转换为灰度值
        grayscale = phase_rad / (2 * np.pi) * max_grayscale

        # 叠加波前误差矫正（如有）
        if self._correction is not None and self._correction.correction_map is not None:
            grayscale = self._correction.map_error(grayscale, max_grayscale)

        # 应用相位→灰度补偿查找表（如有）
        if self._lut is not None:
            grayscale = apply_lut_remap(grayscale, self._lut)

        # 叠加灰度制底相位（如有）：灰度空间，在矫正/LUT 之后以灰度相加，
        # 与矫正/LUT 解耦（底相位是独立叠加项，不应被 LUT 重映射改变）。
        if self._base_phase is not None:
            if self._base_phase.shape == grayscale.shape:
                grayscale = grayscale + self._base_phase
            else:
                logger.warning(
                    f"底相位尺寸 {self._base_phase.shape} 与面板 "
                    f"{grayscale.shape} 不一致，已跳过叠加（请检查底相位设置）"
                )

        # 应用平移
        grayscale = self._apply_shift(grayscale)

        return np.mod(grayscale, max_grayscale).astype(np.uint16)

    def _config_identity(self) -> str | None:
        """返回用于配置读写的设备键。

        身份来自选板回退时返回 None —— **不按回退 ID 存取配置**:
        选板 ID 与驱动板 ID 是同一台设备的两个 ID, 拿它当配置键会把同一台设备
        拆成两份互不一致的配置 (2026-10-22 实测误建
        ``data/slm_configs/slm/23020027.json``)。驱动板恢复应答后, 配置会回到
        canonical 的驱动板 ID 上。
        """
        if self._serial_source == SERIAL_SOURCE_OPTIONBOARD_FALLBACK:
            return None
        return self._serial_number

    def load_config(self) -> dict:
        """加载当前设备的配置文件

        Returns:
            配置字典；无序列号或文件不存在时返回空字典
        """
        key = self._config_identity()
        if not key:
            if self._serial_source == SERIAL_SOURCE_OPTIONBOARD_FALLBACK:
                logger.warning(
                    f"SLM #{self.slm_number} 身份来自选板 (Option board) ID, "
                    f"跳过配置加载 (不按回退 ID 存取配置)"
                )
            return {}
        return SLM_CONFIG._manager.load_config(key)

    def save_config(self) -> None:
        """将当前参数保存到JSON配置文件

        先加载已有配置（保留额外字段如 correction_csv_path），
        再更新 SLMParams 字段 + max_gray + video_mode。
        同时记录矫正文件的启用状态与当前生效路径，使下次启动时
        保持与上次一致的矫正行为。
        """
        serial = self._config_identity()
        if not serial:
            if self._serial_source == SERIAL_SOURCE_OPTIONBOARD_FALLBACK:
                logger.warning(
                    f"SLM #{self.slm_number} 身份来自选板 (Option board) ID, "
                    f"跳过配置保存 (不按回退 ID 建配置)"
                )
            else:
                logger.warning("未获取到序列号，跳过配置保存")
            return

        # 从现有配置文件加载（保留 correction_csv_path 等额外字段）
        config = SLM_CONFIG._manager.load_config(serial)
        # 覆盖 SLMParams 已注册字段
        config.update(SLM_CONFIG.collect(self))
        # 覆盖额外字段
        config["max_gray"] = self._max_gray
        config["video_mode"] = self.video_mode
        # 记录矫正文件启用状态与当前生效路径，
        # 使下次 open() 时保持与上次一致的矫正行为。
        config["correction_enabled"] = self._correction.is_valid
        config["correction_csv_path"] = (
            str(self._correction.csv_path)
            if self._correction.is_valid and self._correction.csv_path is not None
            else None
        )

        SLM_CONFIG._manager.save_config(serial, config)
        config_file = SLM_CONFIG._manager._get_config_file(serial)
        logger.info(f"SLM配置已保存: {config_file}")

    def apply_shift(
        self,
        shift_x: int,
        shift_y: int,
        *,
        wait_time_s: float = 0.3,
        save_config: bool = True,
    ) -> npt.NDArray[np.uint16] | None:
        """应用平移并自动重绘当前显示的相位 (绝对定位, 不累积).

        与多SLM控制器 "应用平移" 按钮一致的高层接口, 供任意调用方复用:

        1. 更新平移参数 (:meth:`set_shift`)。
        2. 读取当前显示的相位 (:meth:`get_displayed_phase`)。
        3. 有缓存相位时: 先反移旧偏移再施加新偏移 —— 绝对定位, 不累积
           (缓存相位可能已内含旧偏移); 经 :meth:`_write_to_memory` 原样写入
            轮换内存槽 (缓存相位已含矫正/底相位, raw 写入避免 :meth:`_write_phase`
            二次叠加), 然后 :meth:`_display_memory` 并等待 ``wait_time_s`` 秒。
        4. ``save_config=True`` 时保存配置 (失败仅告警, 不中断平移流程)。
        5. 返回重绘后的相位数组; 无缓存相位返回 None; 移位未变化则跳过重写。

        Args:
            shift_x: X方向平移像素数（正=右，负=左）
            shift_y: Y方向平移像素数（正=下，负=上）
            wait_time_s: 写入后等待时间(秒), <=0 不等待
            save_config: 是否保存平移配置到配置文件

        Returns:
            重绘后的相位数组 (vacated 区域填 0);
            无缓存相位时返回 None; DVI 模式/移位未变化时返回当前缓存相位
        """
        self._ensure_open()
        old_sx, old_sy = self._shift_x, self._shift_y
        self.set_shift(int(shift_x), int(shift_y))

        if self.video_mode != VideoMode.Memory:
            # DVI 模式下相位在每次显示时由 display_video 自动平移, 无需重写缓存
            current, _ = self.get_displayed_phase()
            self._save_config_after_shift(save_config)
            logger.info(
                f"SLM #{self.slm_number} DVI 模式: 平移参数已更新, "
                f"shift_x={shift_x}, shift_y={shift_y} (下次显示时自动生效)"
            )
            return current

        current_phase, source = self.get_displayed_phase()
        if current_phase is None:
            self._save_config_after_shift(save_config)
            logger.info(
                f"SLM #{self.slm_number} 无缓存相位, 仅更新平移参数: "
                f"shift_x={shift_x}, shift_y={shift_y}"
            )
            return None

        if int(shift_x) == old_sx and int(shift_y) == old_sy:
            self._save_config_after_shift(save_config)
            logger.debug(f"SLM #{self.slm_number} 平移参数未变化, 跳过重写")
            return current_phase

        # 绝对定位: 先反移旧偏移, 再施加新偏移 (显示相位可能已内含旧偏移)
        unshifted = self.shift_phase(current_phase, -old_sx, -old_sy)
        shifted = self.shift_phase(unshifted, int(shift_x), int(shift_y))

        mem_slot = self._pick_next_memory_slot()
        self._write_to_memory(shifted, mem_slot)
        self._display_memory(mem_slot)
        if wait_time_s > 0:
            time.sleep(wait_time_s)

        self._save_config_after_shift(save_config)
        logger.info(
            f"SLM #{self.slm_number} 平移已应用并下发 (槽 {mem_slot}): "
            f"shift_x={shift_x}, shift_y={shift_y} (来源: {source})"
        )
        return shifted

    def load_correction_from_csv(
        self,
        csv_path: str | Path | None = None,
    ) -> bool:
        """运行时重新加载波前误差矫正 CSV 文件。

        Args:
            csv_path: 矫正 CSV 文件路径。为 None 时使用当前已加载的路径重新计算，
                或清空矫正（当前路径无效时）。

        Returns:
            True 表示已成功加载并计算矫正映射，False 表示未加载有效矫正。
        """
        if csv_path is not None:
            resolved = WavefrontCorrection.resolve(
                explicit_path=csv_path,
                config=None,
                panel_resolution=self.Panel_Res,
            )
        else:
            current = self.correction_csv_path
            resolved = WavefrontCorrection.resolve(
                explicit_path=current if current is not None else "",
                config=None,
                panel_resolution=self.Panel_Res,
            )

        if resolved is not None:
            self._correction = resolved
            logger.info(
                f"SLM #{self.slm_number} 矫正数据已重新加载: {resolved.csv_path.name}"
            )
            return True

        self._correction = WavefrontCorrection()
        logger.info(f"SLM #{self.slm_number} 已清除矫正数据")
        return False

    def _lut_table_or_none(self, table: np.ndarray, *, source: str) -> np.ndarray | None:
        """校验加载到的 inverse_gray 补偿表，不合格就拒绝采用。

        LUT 会作用于每一帧相位的**每个像素**：一张长度不足、形状不符、或灰度越出面板
        满量程的表，绝不能在实验上以"远场不对"的形式被发现。此处统一按
        ``MAX_GRAYSCALE_VALUE``（面板 10 bit 满量程，与波长无关；随波长变的 2π 灰度是
        ``self._max_gray``）判定，长度下限取其 +1（即灰度索引个数）。
        """
        if table.ndim != 1 or table.size < self.MAX_GRAYSCALE_VALUE + 1:
            logger.warning(
                f"SLM #{self.slm_number} {source} 形状无效 "
                f"(ndim={table.ndim}, size={table.size})，保持当前状态"
            )
            return None

        lut = table.astype(np.uint16)
        if int(lut.max()) > self.MAX_GRAYSCALE_VALUE:
            logger.warning(
                f"SLM #{self.slm_number} {source} 灰度越界 "
                f"(max={int(lut.max())}，面板满量程 0..{self.MAX_GRAYSCALE_VALUE})，"
                f"保持当前状态"
            )
            return None
        return lut

    def load_lut(self, lut_dir: str | Path | None) -> None:
        """从 LUT 目录加载相位→灰度补偿表。

        该目录必须同时包含:

        1. ``lut.npz`` (首选) 或 ``lut_inverse.csv``, 即
           ``ao_shaping.utils.slm.slm_lut.save_lut()`` 的产物;
        2. ``meta.json`` 元数据, 且 ``status == "validated"`` —— 由
           ``ao_shaping.utils.slm.slm_lut.save_serial_lut()`` 按 SLM 序列号
           归档 (``data/calib/lut/<slm_serial>/``)。

        **信任闸门**: 缺 ``meta.json`` 或 status 为 ``provisional`` (测得但未验证)
        的 LUT 一律拒绝, 并抛出
        :class:`ao_shaping.utils.slm.slm_lut.LutTrustError` —— 未经验证的相位反演绝不
        能以"日志里一条 warning"的形式混进生产显示路径, 那正是本次棋盘格标定
        (0 级谷底 ~0.47 不响应) 要求收口的东西。目录不存在仍按原约定: 记 warning
        并保持当前状态。

        Args:
            lut_dir: LUT 目录路径。``None`` 表示清除已加载的 LUT。
                目录缺失或格式错误时记录一条告警, 并保持原状态不变。

        Raises:
            ao_shaping.utils.slm.slm_lut.LutTrustError: 目录存在但不可信 (缺元数据 /
                status 不是 ``validated`` / 序列号与目录不匹配)。
        """
        if lut_dir is None:
            self._lut = None
            self._lut_dir = None
            logger.info(f"SLM #{self.slm_number} LUT 已清除")
            return

        lut_path = Path(lut_dir)

        if not lut_path.is_dir():
            logger.warning(
                f"SLM #{self.slm_number} LUT 目录不存在: {lut_path}，保持当前状态"
            )
            return

        # 先过信任闸门, 再读任何表数据: 表本身格式对不对与它可不可信是两件事。
        meta = require_validated_lut(lut_path)
        logger.info(
            f"SLM #{self.slm_number} LUT 信任闸门通过: {lut_path} "
            f"(serial={meta['serial']}, status={meta['status']}, "
            f"created_utc={meta['created_utc']}, source={meta['source']})"
        )

        # 优先尝试 npz
        npz_file = lut_path / "lut.npz"
        if npz_file.is_file():
            try:
                data = np.load(str(npz_file), allow_pickle=False)
                if "inverse_gray" not in data:
                    logger.warning(
                        f"SLM #{self.slm_number} lut.npz 缺少 'inverse_gray' 键，"
                        f"可用键: {list(data.keys())}，保持当前状态"
                    )
                    return
                inverse_gray = np.asarray(data["inverse_gray"])
            except (OSError, ValueError) as e:
                logger.warning(
                    f"SLM #{self.slm_number} 读取 lut.npz 失败: {e}，保持当前状态"
                )
                return

            lut = self._lut_table_or_none(inverse_gray, source="lut.npz")
            if lut is None:
                return

            self._lut = lut
            self._lut_dir = lut_path
            logger.info(
                f"SLM #{self.slm_number} LUT 已从 {npz_file} 加载 "
                f"(len={self._lut.size})"
            )
            return

        # 回退路径: lut_inverse.csv
        csv_file = lut_path / "lut_inverse.csv"
        if csv_file.is_file():
            try:
                raw = np.genfromtxt(
                    str(csv_file), delimiter=",", dtype=np.uint16, skip_header=1
                )
                if raw.ndim == 2 and raw.shape[1] >= 2:
                    inverse_gray = raw[:, 1]  # 第二列: 灰度
                elif raw.ndim == 1:
                    inverse_gray = raw
                else:
                    logger.warning(
                        f"SLM #{self.slm_number} lut_inverse.csv 列数无效 "
                        f"(shape={raw.shape})，保持当前状态"
                    )
                    return
            except (OSError, ValueError) as e:
                logger.warning(
                    f"SLM #{self.slm_number} 读取 lut_inverse.csv 失败: {e}，"
                    f"保持当前状态"
                )
                return

            lut = self._lut_table_or_none(inverse_gray, source="lut_inverse.csv")
            if lut is None:
                return

            self._lut = lut
            self._lut_dir = lut_path
            logger.info(
                f"SLM #{self.slm_number} LUT 已从 {csv_file} 加载 "
                f"(len={self._lut.size})"
            )
            return

        logger.warning(
            f"SLM #{self.slm_number} LUT 目录中未找到 lut.npz 或 "
            f"lut_inverse.csv，保持当前状态"
        )

    # ── open() 拆分子方法 ────────────────────────────

    def _apply_config_params(self, config: dict) -> None:
        """应用配置参数（open() 子步骤，委托至 ConfigHandler）

        参数优先级（由 ConfigHandler.resolve 保证）:
          1. __init__ 显式参数 (_init_values)
          2. JSON 配置文件 (序列号匹配)
          3. SLMParams 字段默认值

        Args:
            config: 从 load_config() 获取的配置字典
        """
        params = SLM_CONFIG.apply_from_config(
            self,
            config,
            init_values=self._init_values,
        )
        self.flags = FLAGS_RATE120 if self._use_120hz else 0

        logger.info(
            f"SLM #{self.slm_number} 参数: "
            f"wavelength={params.wavelength}, "
            f"shift_x={params.shift_x}, shift_y={params.shift_y}, "
            f"use_120hz={params.use_120hz}"
        )

    def _apply_shift(self, phase: npt.NDArray) -> npt.NDArray:
        """应用当前 shift 参数到相位图 (委托 :meth:`shift_phase`)"""
        return self.shift_phase(phase, self._shift_x, self._shift_y)

    def _check_status(self) -> bool:
        """检查SLM设备状态

        Raises:
            SantecError: 设备状态异常
        """
        ret = self._slm.SLM_Ctrl_ReadSU(self.slm_number)
        if ret != SLM_OK:
            raise SantecError(f"SLM #{self.slm_number} 状态异常", code=ret)
        logger.debug(f"SLM #{self.slm_number} 状态正常")
        return True

    def _ensure_open(self) -> None:
        """确保设备已打开

        Raises:
            RuntimeError: 设备未打开
        """
        if not self.is_open:
            raise RuntimeError("SLM设备未打开，请先调用open()方法")

    def _estimate_pixel_flip_wait(
        self,
        new_phase: npt.NDArray[np.number],
        prev_phase: npt.NDArray[np.number] | None,
    ) -> float:
        """按最大灰度变化估算 LCOS 像素翻转等待时间。

        Santec SLM-200 的 LCOS 像素从 0 翻转到 2π（满量程 ``_max_gray`` 灰度）
        耗时至多 ``MAX_PIXEL_FLIP_TIME_MS`` 毫秒（厂商规格）。等待时间线性正比:

            wait = max_gray_change / _max_gray × MAX_PIXEL_FLIP_TIME_S

        相邻帧灰度不变（最大变化为 0）时返回 0，不引入多余延时；
        无上一帧基准（首帧/状态未知）时保守返回最大翻转时间。

        Args:
            new_phase: 即将显示的灰度相位图 (uint16)
            prev_phase: 当前已显示的灰度相位图；None 表示无基准

        Returns:
            估算等待时间（秒），取值 [0, MAX_PIXEL_FLIP_TIME_S]
        """
        if prev_phase is None:
            return self.MAX_PIXEL_FLIP_TIME_S

        max_change = int(
            np.abs(new_phase.astype(np.int32) - prev_phase.astype(np.int32)).max()
        )
        if max_change <= 0:
            return 0.0

        gray_full = self._max_gray if self._max_gray else GRAYSCALE_MAX
        return min(
            self.MAX_PIXEL_FLIP_TIME_S,
            self.MAX_PIXEL_FLIP_TIME_S * max_change / gray_full,
        )

    def _load_correction(self, config: dict) -> None:
        """加载波前误差矫正数据（委托至 WavefrontCorrection.resolve）

        启用状态由配置文件中的 ``correction_enabled`` 决定，三档语义:

        - 显式 **False** ⇒ **不加载任何矫正**（保持与上次关闭时一致）;
        - 显式 **True** ⇒ 按 resolve 优先级加载:
          ``__init__`` 显式路径 → 配置文件 ``correction_csv_path`` →
          厂商默认 CSV（**仅当** ``use_vendor_default_correction: true`` opt-in）;
        - **未记录**（键缺失或值为 null）⇒
          - **不加载厂商默认 CSV**（本次修复的核心，绝不能回退）;
          - 但**显式路径仍然加载**：构造参数 ``correction_csv_path`` 与配置里的
            ``correction_csv_path``（两者都表示「有人明确指定了文件」），
            取第一个存在的;
          - 两者都没有 ⇒ 空实例（is_valid=False）+ warning。

        ⚠️ 厂商随仓库分发的矫正 CSV
        ``Wavefront_correction_Data_240236000006(520nm).csv`` 是**另一块面板**
        (序列号 240236000006) 在 **520nm** 下测得的，与本机面板
        (22030108 @1064nm) 不匹配。自动套用会把一片无关波前叠加到面板上，
        实测零级从 ~14px 弥散成 ~68px 弥散晕、峰值只剩 33/255。
        因此它**不再自动兜底**，只有显式 opt-in 时才会被使用。

        Args:
            config: 从 load_config() 获取的配置字典
        """
        enabled = self._parse_correction_enabled(config)

        if enabled is False:
            # 显式关闭 ⇒ 任何路径都不加载（显式路径也不例外）。
            self._correction = WavefrontCorrection()  # 空实例（is_valid=False）
            logger.info(f"SLM #{self.slm_number} 矫正已禁用（配置文件记录）")
            return

        # 厂商默认 CSV 只在「显式 True + 显式 opt-in」时才可能生效。
        default_path = None
        if enabled is True and self._parse_vendor_default_optin(config):
            default_path = self.VENDOR_DEFAULT_CORRECTION_CSV
            logger.warning(
                f"SLM #{self.slm_number} 显式启用厂商默认矫正 CSV: "
                f"{self.VENDOR_DEFAULT_CORRECTION_CSV.name} —— "
                f"该文件是面板 240236000006 在 520nm 下测得的, "
                f"与本面板/当前工作波长不匹配时会把无关波前叠加到面板上"
            )

        resolved = WavefrontCorrection.resolve(
            explicit_path=self._correction.csv_path
            if self._correction.is_valid
            else None,
            config=config,
            panel_resolution=self.Panel_Res,
            default_path=default_path,
        )
        if resolved is not None:
            self._correction = resolved
            if enabled is None:
                # 未记录启用状态, 但有人明确指定了文件 ⇒ 按显式路径加载。
                logger.info(
                    f"SLM #{self.slm_number} 已加载矫正数据: "
                    f"{resolved.csv_path.name}"
                    f"（配置未记录矫正启用状态, 按显式路径加载）"
                )
            else:
                logger.info(
                    f"SLM #{self.slm_number} 已加载矫正数据: {resolved.csv_path.name}"
                )
        else:
            self._correction = WavefrontCorrection()  # 空实例（is_valid=False）
            if enabled is None:
                logger.warning(
                    f"SLM #{self.slm_number} 配置未记录矫正启用状态 ⇒ 视为不启用, "
                    f"厂商默认矫正 CSV 属于别的面板/波长, 不会自动套用; "
                    f"如需启用请在配置里写 correction_enabled=true "
                    f"并给出 correction_csv_path"
                )
            else:
                logger.info(f"SLM #{self.slm_number} 未加载矫正数据")

    @staticmethod
    def _parse_correction_enabled(config: dict) -> bool | None:
        """解析配置里的矫正启用状态。

        Args:
            config: 配置字典

        Returns:
            True/False 表示显式记录的启用状态；**None 表示未记录**
            (键缺失或值为 null)，调用方须按「未记录」处理：不套用厂商默认
            CSV，但显式路径仍然加载。
        """
        if not isinstance(config, dict):
            return None
        raw = config.get("correction_enabled", None)
        if raw is None:
            return None
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)

    @staticmethod
    def _parse_vendor_default_optin(config: dict) -> bool:
        """解析是否显式 opt-in 使用厂商默认矫正 CSV (默认 False)。

        Args:
            config: 配置字典

        Returns:
            True 表示配置里写了 ``use_vendor_default_correction: true``
        """
        if not isinstance(config, dict):
            return False
        raw = config.get("use_vendor_default_correction", False)
        if raw is None:
            return False
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)

    def _pick_next_memory_slot(self) -> int:
        """选取下一个内存槽 (2..125, 排除当前显示槽).

        Santec 固件对 "正在显示的同一槽位" 的 ``display_memory`` 视为 no-op,
        LCOS 面板不会刷新 —— 每次平移重写必须换槽。与多SLM控制器 GUI 周期切换
        ``_toggle_phases_task`` 同策略 (随机槽 2..125), 跨进程亦不冲突。

        Returns:
            下一个可用的内存槽编号
        """
        last_slot: int | None = None
        try:
            last_slot = self.get_displayed_memory_number()
        except SantecError:
            # set_grayscale 模式下无内存槽显示, 报错码 1 是正常行为
            last_slot = None
        if last_slot is None:
            last_slot = self._displayed_memory_number
        candidates = [s for s in range(2, 126) if s != last_slot]
        return int(np.random.choice(candidates))

    def _read_option_id(self) -> str | None:
        """读取 Option board ID（内部辅助方法）。"""
        buf = ctypes.create_string_buffer(16)
        ret = self._slm.SLM_Ctrl_ReadSO(self.slm_number, buf)
        if ret == SLM_OK:
            return buf.value.decode("utf-8").strip() or None
        return None

    def _resize_to_panel(self, data: npt.NDArray) -> npt.NDArray[np.float64]:
        """将数组裁切或补零至SLM面板分辨率（委托至 WavefrontCorrection）

        若输入尺寸超过面板分辨率，从中心裁切；
        若不足，则居中补零。

        Args:
            data: 输入数组，shape为(height, width)

        Returns:
            调整后的数组，shape为(Panel_Res[1], Panel_Res[0])，dtype float64
        """
        return WavefrontCorrection.resize_to_panel(data, self.Panel_Res)

    def _save_config_after_shift(self, save_config: bool) -> None:
        """保存平移配置 (失败仅记录告警, 不中断平移流程).

        与多SLM控制器 ``save_config`` 调用的一致语义: 配置保存是 best-effort,
        文件/配置错误不应阻断平移下发。
        """
        if not save_config:
            return
        try:
            self.save_config()
        except (OSError, ValueError) as e:
            logger.warning(f"SLM #{self.slm_number} 保存平移配置失败: {e}")

    def _set_memory_mode(self, mode: int | VideoMode) -> None:
        """设置SLM工作模式

        Args:
            mode: 内存模式 (0=内部内存, 1=DVI)，支持int或VideoMode枚举

        Raises:
            SantecError: 模式设置失败
        """
        # 转换为int以兼容SDK
        mode_int = int(mode)

        ret = self._slm.SLM_Ctrl_WriteVI(self.slm_number, mode_int)
        if ret != SLM_OK:
            raise SantecError("设置内存模式失败", code=ret)

        # 验证设置
        dat32 = ctypes.c_uint32(0)
        self._slm.SLM_Ctrl_ReadVI(self.slm_number, dat32)
        if dat32.value != mode_int:
            raise SantecError("内存模式设置验证失败")

        mode_str = "内部内存" if mode_int == MEMORY_MODE_INTERNAL else "DVI"
        logger.info(f"SLM #{self.slm_number} 已设置为{mode_str}模式")

    def _setup_wavelength(self) -> None:
        """设置工作波长（open() 子步骤）"""
        if self.wavelength is None or self.wavelength < 450 or self.wavelength >1600:
            self.wavelength, self._max_gray = self.get_wavelength_info()
        else:
            device_wavelength, device_max_gray = self.get_wavelength_info()
            # 波长数值相等并不充分: 若设备相位表未设置 (SLM_Ctrl_ReadWL 返回 phase=0),
            # 面板不会施加任何相位, 故强制执行写入。
            if device_wavelength == self.wavelength and not getattr(
                self, "_wavelength_phase_unset", False
            ):
                logger.info(
                    f"SLM #{self.slm_number} 波长与设备当前值相同，跳过设置 "
                    f"(wavelength={self.wavelength})"
                )
                self._max_gray = device_max_gray
            else:
                logger.info(
                    f"SLM #{self.slm_number} 设备相位表未设置(或波长不同)，"
                    f"强制写入波长 {self.wavelength}nm 以编程相位表"
                )
                self.set_wavelength(self.wavelength, save_to_device=True)

    def _wait_for_ready(self, max_retries: int = 10, retry_delay: float = 0.1) -> bool:
        """等待设备就绪（参考官方demo）

        Args:
            max_retries: 最大重试次数，默认10次 (~1s)
            retry_delay: 重试间隔秒数，默认0.1秒

        Returns:
            设备就绪则返回 True

        Raises:
            SantecError: 设备始终未就绪
        """
        for attempt in range(max_retries):
            try:
                self._check_status()
                if attempt > 0:
                    logger.info(f"SLM #{self.slm_number} 在 {attempt + 1} 次尝试后就绪")
                return True
            except SantecError:
                if attempt < max_retries - 1:
                    logger.debug(f"等待设备就绪... ({attempt + 1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    logger.error(
                        f"SLM #{self.slm_number} 在 {max_retries} 次尝试后仍未就绪"
                    )
                    raise
        return False

    def _write_to_memory(
        self,
        phase: npt.NDArray[np.uint16],
        memory_number: int,
        memory_mode: int = MEMORY_MODE_INTERNAL,
    ) -> None:
        """将灰度相位数据原样写入 SLM 内存 (不叠加底相位/矫正/平移).

        底层 raw 写入路径: 不做任何相位叠加处理, 直接写字节到内存槽并更新
        ``_memory_phase_cache``。用于缓存相位已包含矫正/底相位、需要绕过
        ``write_phase`` 自动叠加的场景 (如平移后的相位重写), 避免二次叠加。

        Args:
            phase: 相位灰度数组, shape (height, width), dtype uint16
            memory_number: 内存位置编号（1-128）
            memory_mode: 内存模式，默认为内部内存模式

        Raises:
            SantecError: 写入失败
            ValueError: 数据格式错误
            RuntimeError: 设备未打开
        """
        self._ensure_open()

        # 在设备控制函数中进行参数验证
        if not MEMORY_NUMBER_MIN <= memory_number <= MEMORY_NUMBER_MAX:
            raise ValueError(
                f"内存编号必须在{MEMORY_NUMBER_MIN}-{MEMORY_NUMBER_MAX}"
                f"之间，当前: {memory_number}"
            )

        # 验证数据类型和形状
        if phase.dtype != np.uint16:
            phase = phase.astype(np.uint16)

        if phase.ndim != 2:
            raise ValueError(f"相位数据必须是2D数组，当前维度: {phase.ndim}")

        # §12.16.5 / §12.16.7 连续性门禁: 下面的 ctypes.memmove 按物理内存布局
        # 复制字节。若 phase 非 C-contiguous (例如 H 光栅是 F-contiguous (2,2400)),
        # 送屏字节流即列主序, 而面板按行主序解释 → 图案被转置 (128px 周期变
        # ~80px、轴由列变行), 与 S1d 指纹一致。写入前强制 C 连续, 使送屏字节流
        # == 逻辑 C 序 (即 digest() 的定义)。C-contiguous 输入 (B/A/flat) 零改动。
        phase = np.ascontiguousarray(phase)

        height, width = phase.shape

        # 创建ctypes指针
        dat = (ctypes.c_ushort * (width * height))()
        ctypes.memmove(dat, phase.ctypes.data, phase.nbytes)

        # 写入SLM内存
        ret = self._slm.SLM_Ctrl_WriteMI(
            self.slm_number, memory_number, width, height, memory_mode, dat
        )

        if ret != SLM_OK:
            raise SantecError(f"写入相位数据到内存#{memory_number}失败", code=ret)

        self._memory_phase_cache[memory_number] = phase.copy()
        logger.debug(f"相位数据已写入SLM #{self.slm_number} 内存#{memory_number}")


def test():
    with Santec(slm_number=1, wavelength=1064) as slm:
        phase_data = np.zeros((1080, 1920), dtype=np.uint16)
        slm._write_phase(phase_data, memory_number=1)
        slm._display_memory(1)


if __name__ == "__main__":
    test()
