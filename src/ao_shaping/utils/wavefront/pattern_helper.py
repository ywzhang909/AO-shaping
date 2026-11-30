# Pattern Helper - 光学相位图案生成工具
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ao_shaping.utils.slm.gray_scale import resolve_max_grayscale
from ao_shaping.utils.wavefront.phase_unwrap import (
    PhaseUnwrapper,
    UnwrapStrategy,
    unwrap_phase,
)
from ao_shaping.utils.wavefront.zernike_calc import ZernikeGenerator

if TYPE_CHECKING:  # pragma: no cover
    # 仅类型标注用 (避免 utils 叶子层在运行期依赖 algorithm 包)。
    # 运行期使用全部走函数内延迟导入 (见各 get_optimizer / detect_jumps 等)。
    from aotools.turbulence.infinitephasescreen import PhaseScreenKolmogorov

    from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

UNWRAP_STRATEGY = "iterative"
WRAP_STRATEGY = "hybrid"


class PhaseWrapOptimizerHelper:
    _instance: PhaseWrapOptimizer | None = None

    @classmethod
    def get_optimizer(
        cls,
        slm_height: int = 1600,
        slm_width: int = 2560,
        strategy: str = WRAP_STRATEGY,
    ) -> PhaseWrapOptimizer:
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        if (
            cls._instance is None
            or cls._instance.slm_height != slm_height
            or cls._instance.slm_width != slm_width
        ):
            cls._instance = PhaseWrapOptimizer(
                slm_height=slm_height, slm_width=slm_width, oversample=2
            )
        return cls._instance

    @classmethod
    def set_strategy(cls, strategy: str):
        global WRAP_STRATEGY
        WRAP_STRATEGY = strategy

    @classmethod
    def wrap(
        cls, phase_unwrapped: np.ndarray, strategy: str | None = None
    ) -> np.ndarray:
        s = strategy or WRAP_STRATEGY
        optimizer = cls.get_optimizer(
            phase_unwrapped.shape[0], phase_unwrapped.shape[1], s
        )
        return optimizer.optimize(phase_unwrapped, strategy=s)

    @classmethod
    def min_jump_wrap(cls, phase_unwrapped: np.ndarray) -> np.ndarray:
        optimizer = cls.get_optimizer(
            phase_unwrapped.shape[0], phase_unwrapped.shape[1]
        )
        return optimizer.min_jump_wrap(phase_unwrapped)

    @classmethod
    def error_diffusion_wrap(
        cls, phase_unwrapped: np.ndarray, quantization_levels: int = 256
    ) -> np.ndarray:
        optimizer = cls.get_optimizer(
            phase_unwrapped.shape[0], phase_unwrapped.shape[1]
        )
        return optimizer.error_diffusion_wrap(phase_unwrapped, quantization_levels)

    @classmethod
    def oversample_smooth(
        cls, phase_unwrapped: np.ndarray, sigma_pixels: float = 0.8
    ) -> np.ndarray:
        optimizer = cls.get_optimizer(
            phase_unwrapped.shape[0], phase_unwrapped.shape[1]
        )
        return optimizer.oversample_smooth(phase_unwrapped, sigma_pixels)

    @classmethod
    def detect_jumps(
        cls, wrapped_phase: np.ndarray, threshold: float = 0.5 * np.pi
    ) -> np.ndarray:
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        return PhaseWrapOptimizer.detect_jumps(wrapped_phase, threshold)

    @classmethod
    def calculate_efficiency(cls, phase: np.ndarray) -> float:
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        return PhaseWrapOptimizer.calculate_diffraction_efficiency(phase)


class PhaseUnwrapperHelper:
    _instance: PhaseUnwrapper | None = None

    @classmethod
    def get_unwrapper(
        cls, resolution: tuple[int, int], strategy: str = UNWRAP_STRATEGY
    ) -> PhaseUnwrapper:
        if cls._instance is None or cls._instance.resolution != resolution:
            strategy_enum = (
                UnwrapStrategy[strategy.upper()]
                if strategy.upper() in [e.name for e in UnwrapStrategy]
                else UnwrapStrategy.ITERATIVE
            )
            cls._instance = PhaseUnwrapper(
                resolution=resolution, strategy=strategy_enum
            )
        return cls._instance

    @classmethod
    def set_strategy(cls, strategy: str):
        global UNWRAP_STRATEGY
        UNWRAP_STRATEGY = strategy
        if cls._instance is not None:
            strategy_enum = (
                UnwrapStrategy[strategy.upper()]
                if strategy.upper() in [e.name for e in UnwrapStrategy]
                else UnwrapStrategy.ITERATIVE
            )
            cls._instance.strategy = strategy_enum

    @classmethod
    def unwrap(cls, wrapped: np.ndarray, strategy: str | None = None) -> np.ndarray:
        s = strategy or UNWRAP_STRATEGY
        unwrapper = cls.get_unwrapper(wrapped.shape, s)
        return unwrapper.unwrap(wrapped)

    @classmethod
    def unwrap_fast(cls, wrapped: np.ndarray) -> np.ndarray:
        unwrapper = cls.get_unwrapper(wrapped.shape, "iterative")
        return unwrapper.unwrap_fast(wrapped)


def calc_blazed_grating_period(
    angle_deg: float,
    wavelength_nm: float,
    pixel_pitch_um: float,
) -> float:
    """Calculate blazed grating period (pixels) from first-order diffraction angle.

    Uses the grating equation: d * sin(θ) = λ
        where d  = grating period (same unit as λ)
              θ  = diffraction angle
              λ  = wavelength

    Args:
        angle_deg: Desired first-order diffraction angle in degrees.
        wavelength_nm: Wavelength in nanometers.
        pixel_pitch_um: SLM pixel pitch in micrometers.

    Returns:
        Grating period in pixels (always ≥ 1.0).
    """
    theta_rad = np.radians(angle_deg)
    d_um = (wavelength_nm / 1000.0) / np.sin(theta_rad)  # λ nm → μm
    return max(1.0, d_um / pixel_pitch_um)


class PatternHelper:
    """光学相位图案生成工具类。

    提供多种光学相位图案的生成方法，用于SLM（空间光调制器）等显示设备。

    用法示例:
    ```python
    from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

    ph = PatternHelper(resolution=(256, 256), bits=10)

    # 生成棋盘格图案
    checker = ph.generate_checkerboard(period=32)

    # 生成Zernike模式
    zernike = ph.generate_zernike(n=4, m=0, amplitude=1.0)

    # 生成聚焦透镜
    focus = ph.generate_focus(focal_length=0.5, wavelength=532e-9, pixel_size=8e-6)
    ```

    属性:
        x, y: 1D坐标 (中心为0)
        xx, yy: 2D网格坐标
        R: 径向距离
        Theta: 角向坐标
        mask: 圆形光阑掩模
        pixel_x, pixel_y: 像素坐标

    图案类型:
        - checkerboard: 棋盘格
        - binary_grating: 二值光栅
        - microlens_array: 微透镜阵列
        - turbulence: 湍流相位屏
        - zernike: Zernike模式
        - focus: 聚焦透镜
        - dammann: Dammann光栅
        - linear_grating: 线性光栅
        - circular_grating: 圆形光栅
        - lens: 透镜模式
        - hologram: 全息图
        - vortex: 涡旋相位
    """

    def __init__(
        self,
        resolution: tuple[int, int],
        bits: int = 10,
        max_grayscale: int | None = None,
    ) -> None:
        """构造 PatternHelper。

        Args:
            resolution: ``(width, height)``。
            bits: 输出位深, 仅在既没有显式 ``max_grayscale`` 也没有配置
                ``[slm] two_pi_grayscale`` 时决定编码标度 ``2**bits-1``
                (默认 10 ⇒ 1023)。位深 10 是标准 SLM 口径, 走配置。
            max_grayscale: 显式 2π 编码标度; 高于配置与 ``bits`` 的优先级
                (诊断 / 复现历史数据用)。
        """
        self.resolution = resolution
        self.bits = bits
        height, width = resolution[1], resolution[0]
        # 2π 编码标度 (弧度→灰度): 显式 > 配置 ([slm] two_pi_grayscale) >
        # ``2**bits-1``。10 bit (默认) 一律走配置 (缺省 1023), 保证与
        # 驱动 ``create_phase_from_array`` 的默认值一致。
        if max_grayscale is not None:
            self._max_val = resolve_max_grayscale(max_grayscale)
        elif bits == 10:
            self._max_val = resolve_max_grayscale()
        else:
            self._max_val = 2**bits - 1
        self._height = height
        self._width = width

        # Cached coordinate arrays (lazy-computed)
        self._x: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._xx: np.ndarray | None = None
        self._yy: np.ndarray | None = None
        self._R: np.ndarray | None = None
        self._Theta: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._pixel_x: np.ndarray | None = None
        self._pixel_y: np.ndarray | None = None

        # Turbulence screen (lazy-initialized)
        self._turbulence_screen: PhaseScreenKolmogorov | None = None

        # Zernike generators (lazy-cached per (radius, n_orders)).
        # Radius acts as the rebuild key: a radius change clears all
        # previously cached generators so the old basis (~500 MB ZZ at
        # full panel resolution) is released; same-radius / different-
        # orders generators are retained ("其余复用").
        #
        # 验证记录 (2026-09-15):
        #   同 radius 多次生成 → dict 只含 (radius, n_orders) 组合 (复用, 不重建);
        #   radius 变 → dict 清空重建 (旧 generator/基底释放); 半径回退到旧值
        #   同样重建 (语义: radius 变即完全重建)。测试锚点见
        #   tests/ao_shaping/utils/test_pattern_helper.py:
        #   test_radius_change_clears_generators / test_same_radius_reuses_generators。
        self._zernike_generators: dict[tuple[float, int], ZernikeGenerator] = {}
        self._zernike_radius: float | None = None  # last active radius

    @property
    def x(self) -> np.ndarray:
        """1D x coordinates (centered at 0)."""
        if self._x is None:
            self._x = np.arange(self._width, dtype=np.float64) - self._width // 2
        return self._x

    @property
    def y(self) -> np.ndarray:
        """1D y coordinates (centered at 0)."""
        if self._y is None:
            self._y = np.arange(self._height, dtype=np.float64) - self._height // 2
        return self._y

    @property
    def xx(self) -> np.ndarray:
        """2D meshgrid x coordinates."""
        if self._xx is None:
            self._xx, self._yy = np.meshgrid(self.x, self.y)
        return self._xx

    @property
    def yy(self) -> np.ndarray:
        """2D meshgrid y coordinates."""
        if self._yy is None:
            self._xx, self._yy = np.meshgrid(self.x, self.y)
        return self._yy

    @property
    def R(self) -> np.ndarray:
        """Radial distance from center."""
        if self._R is None:
            self._R = np.sqrt(self.xx**2 + self.yy**2)
        return self._R

    @property
    def Theta(self) -> np.ndarray:
        """Azimuthal angle from center."""
        if self._Theta is None:
            self._Theta = np.arctan2(self.yy, self.xx)
        return self._Theta

    @property
    def mask(self) -> np.ndarray:
        """Circular pupil mask (R <= 1.0)."""
        if self._mask is None:
            radius = min(self._height, self._width) / 2
            self._mask = (self.R <= radius).astype(np.float64)
        return self._mask

    @property
    def pixel_x(self) -> np.ndarray:
        """Pixel x coordinates (centered at 0, in pixel units)."""
        if self._pixel_x is None:
            self._pixel_x = np.arange(self._width, dtype=np.float64) - self._width / 2
        return self._pixel_x

    @property
    def pixel_y(self) -> np.ndarray:
        """Pixel y coordinates (centered at 0, in pixel units)."""
        if self._pixel_y is None:
            self._pixel_y = np.arange(self._height, dtype=np.float64) - self._height / 2
        return self._pixel_y

    def init_turbulence_screen(
        self,
        r0: float,
        L0: float,
        pixel_scale: float,
        random_seed: int | None = None,
    ) -> None:
        """初始化湍流相屏成员变量。

        Args:
            r0: Fried参数 (米)
            L0: 外尺度 (米)
            pixel_scale: 每个像素的物理尺寸 (米)
            random_seed: 随机种子（可选）
        """
        # ``aotools`` is an OPTIONAL dependency: imported here, not at module
        # scope, so that ``import ao_shaping.utils`` works on a machine that does
        # not have it. Only actually building a Kolmogorov screen needs it.
        from aotools.turbulence.infinitephasescreen import PhaseScreenKolmogorov

        self._turbulence_screen = PhaseScreenKolmogorov(
            nx_size=self._height,
            pixel_scale=pixel_scale,
            r0=r0,
            L0=L0,
            random_seed=random_seed,
        )

    def generate_checkerboard(self, period: int = 100) -> np.ndarray:
        """生成棋盘格二值相位图案 (0/π 弧度)。

        Args:
            period: 棋盘格周期（像素）

        Returns:
            2D float64 数组 (弧度), 二值 0/π。相位→灰度转换由
            ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        y = np.arange(self._height) // period
        x = np.arange(self._width) // period
        X, Y = np.meshgrid(x, y)

        checker = (X + Y) % 2
        return (checker * np.pi).astype(np.float64)

    def generate_binary_grating(
        self, a: int = 2, b: int = 3, direction: str = "horizontal"
    ) -> np.ndarray:
        """生成二值光栅相位图案 (0/π 弧度)。

        Args:
            a: 明条纹宽度
            b: 暗条纹宽度
            direction: "horizontal" 或 "vertical"

        Returns:
            2D float64 数组 (弧度), 二值 0/π。相位→灰度转换由
            ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        height, width = self._height, self._width

        if direction == "horizontal":
            y = np.arange(height)
            grating = np.where(y % (a + b) < b, 0.0, np.pi)
            img = np.tile(grating[:, np.newaxis], (1, width))
        else:
            x = np.arange(width)
            grating = np.where(x % (a + b) < b, 0.0, np.pi)
            img = np.tile(grating[np.newaxis, :], (height, 1))

        return img.astype(np.float64)

    def generate_microlens_array(
        self,
        lens_size: int = 200,
        focal_length: float = 0.1,
        wavelength: float = 532e-9,
        pixel_size: float = 8e-6,
    ) -> np.ndarray:
        """生成微透镜阵列。

        Args:
            lens_size: 单个透镜尺寸（像素）
            focal_length: 焦距 (m)
            wavelength: 波长 (m)
            pixel_size: 像素大小 (m)

        Returns:
            微透镜阵列相位 (float64, 弧度, 未包裹)。相位→灰度转换由
            ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        height, width = self._height, self._width

        x = (np.arange(lens_size, dtype=np.float64) - lens_size / 2) * pixel_size
        y = (np.arange(lens_size, dtype=np.float64) - lens_size / 2) * pixel_size
        X, Y = np.meshgrid(x, y)
        r2 = X**2 + Y**2

        k = 2 * np.pi / wavelength
        phase = k * (focal_length - np.sqrt(r2 + focal_length**2))

        n_y = height // lens_size + 1
        n_x = width // lens_size + 1

        array = np.tile(phase, (n_y, n_x))

        return array[:height, :width]

    def generate_turbulence_screen(self) -> np.ndarray:
        """生成湍流相位屏（通过add_row()迭代生成）。

        调用前必须先调用 init_turbulence_screen() 初始化湍流屏。

        Returns:
            湍流相位屏 (float64, 弧度, 未包裹)。相位→灰度转换由
            ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。

        Raises:
            RuntimeError: 如果湍流屏未初始化
        """
        if self._turbulence_screen is None:
            raise RuntimeError(
                "Turbulence screen not initialized. "
                "Call init_turbulence_screen() first with r0, L0, and pixel_scale."
            )

        height, width = self._height, self._width

        # Call add_row() to generate new phase and get updated screen
        self._turbulence_screen.add_row()

        # Get phase from .scrn property (in radians) — 原始相位直接返回
        phase_screen = self._turbulence_screen.scrn

        # Extract region matching our resolution
        phase_cropped = phase_screen[:height, :width]

        # 不包裹、不归一化: 保留真实的 r0/Cn2-dependent 幅度。
        # (min-max normalization will re-scale every screen to full contrast,
        #  destroying the physical turbulence strength — same bug class as
        #  `_zernike_to_uint16` before the 2026-09 fix.)
        return np.asarray(phase_cropped, dtype=np.float64)

    def _get_zernike_generator(
        self,
        radius: float | None,
        n_orders: int = 6,
    ) -> ZernikeGenerator:
        """Get (and lazily cache) a ZernikeGenerator for the given aperture.

        Generators are keyed by ``(radius, n_orders)`` and reused across calls,
        so the expensive ``RZern`` cart + coordinate grid is built only once per
        aperture instead of on every generation.

        Radius is the **rebuild key**: when the radius changes, all previously
        cached generators (and their underlying basis matrices) are released and
        rebuilt from scratch (完全重建); same-radius generators with different
        n_orders are still retained (其余复用).
        """
        if radius is None:
            radius = min(self._height, self._width) / 2
        radius = float(radius)

        # Radius changed → clear old generators (release old basis memory)
        if radius != self._zernike_radius:
            self._zernike_generators.clear()
            self._zernike_radius = radius

        key = (radius, n_orders)
        gen = self._zernike_generators.get(key)
        if gen is None:
            gen = ZernikeGenerator(
                resolution=(self._width, self._height),
                radius=radius,
                n_orders=n_orders,
            )
            self._zernike_generators[key] = gen
        return gen

    def generate_zernike(
        self,
        n: int,
        m: int,
        amplitude: float = 1.0,
        radius: float | None = None,
    ) -> np.ndarray:
        """Generate a single Zernike mode phase in **radians** (float64, 未包裹).

        相位→灰度转换是 SLM 驱动的职责 (``slm.create_phase_from_array()`` 或
        通用 :meth:`to_uint16`), PatternHelper 只生成相位 —— 2026-09 移除
        ``_zernike_to_uint16`` (原实现做 min-max 归一化, 抹掉系数绝对幅度)。

        Returns:
            2D float64 array in radians (not mod-2π wrapped), zero outside the
            circular aperture.
        """
        gen = self._get_zernike_generator(radius)
        gen.set_bits(self.bits)
        phase = gen.generate(n, m, amplitude)
        phase = np.nan_to_num(phase, nan=0.0)
        # 孔径外置 0 弧度 (与旧灰度行为一致: 孔外汇出)
        phase = np.where(gen.mask.astype(bool), phase, 0.0)
        return phase

    def generate_zernike_polynomial(
        self,
        coefficients: dict[tuple[int, int], float] | None = None,
        radius: float | None = None,
        n_max: int | None = None,
    ) -> np.ndarray:
        """Generate Zernike polynomial phase in **radians** (float64, 未包裹).

        绝对系数幅度保留 (不做 mod-2π 包裹, 孔径外置 0)。相位→灰度转换必须由
        SLM 驱动 ``slm.create_phase_from_array()`` 完成 (2π = max_grayscale +
        波前校正 + LUT), 不在本工具内做 —— 2026-09 移除
        ``generate_zernike_polynomial_phase`` (冗余) 与 ``_zernike_to_uint16``
        (min-max 归一化抹掉系数幅度)。

        ⚠️ **本方法不是弧度相位的唯一入口**。Zernike 纯数学在仓库里只有两层,
        `zernike_utils` (API) → `zernike_calc` (引擎); 新代码请直接用
        :func:`ao_shaping.utils.wavefront.zernike_utils.generate_zernike_phase`。
        本方法是面板尺寸/孔径/位深相关的**便捷封装**, 内部委托 canonical
        ``ZernikeGenerator.generate_polynomial``(引擎层), 不重实现任何 Zernike
        数学 —— 但它**不得**被当成"唯一入口", 也不得在此继续堆叠 Zernike 数学。

        Args:
            coefficients: ``{(n, m): amplitude}`` dictionary.
            radius: Aperture radius in pixels (default: half the short side).
            n_max: Maximum radial order (default: 6).

        Returns:
            2D float64 array in radians (not mod-2π wrapped), zero outside the
            circular aperture.
        """
        gen = self._get_zernike_generator(radius, n_orders=n_max or 6)
        gen.set_bits(self.bits)

        if coefficients is None:
            coefficients = {}
        if not coefficients:
            return np.zeros((self._height, self._width), dtype=np.float64)

        phase = gen.generate_polynomial(coefficients)
        phase = np.nan_to_num(phase, nan=0.0)
        # 孔径外置 0 弧度 → create_phase_from_array 输出灰度 0 (与旧行为一致)
        # 只返回原本的相位 (不包裹到 [0, 2π) — SLM 驱动负责 mod-2π)
        phase = np.where(gen.mask.astype(bool), phase, 0.0)
        return phase

    def generate_probe_phase(
        self,
        coefficients: dict[tuple[int, int], float] | None = None,
        bias_rad: float = 0.0,
        radius: float | None = None,
        n_max: int | None = None,
    ) -> np.ndarray:
        """Generate a **probe phase** template for HMWS modal sensing.

        探测相位 = 若干 Zernike 模式的叠加 + 一个可选的常数偏置阶跃 ``bias_rad``
        (全孔径常数, 可为负/0)。这是给"随后在焦面收 5 帧做 HMWS 五点估计"的探测
        模板 —— PatternHelper 只生成相位, 不负责收图(/焦面强度)或做估计。

        与 :meth:`generate_zernike_polynomial` 一致:

        * Zernike 数学**完全委托** canonical ``ZernikeGenerator.generate_polynomial``
          (zernike_usage 红线 1, 不自写/不重复)。
        * 返回 **raw 未包裹弧度 float64** (绝不 mod-2π、绝不 min-max 归一化 ——
          红线 2/3; mod-2π 是 SLM 驱动 ``create_phase_from_array`` 的唯一职责)。
        * 孔径外置 0 弧度 (与 ``generate_zernike`` 一致)。

        Args:
            coefficients: ``{(n, m): amplitude}`` (弧度), 各模式按其系数生成后相加。
            bias_rad: 叠加到整体上的常数偏置 (全孔径常数, 可为负/0), 弧度。
            radius: 孔径半径 (像素), 默认短边一半。
            n_max: 最大径向阶数, 默认 6。

        Returns:
            2D float64 未包裹弧度相位 (孔径外为 0)。
        """
        coeffs = coefficients or {}
        gen = self._get_zernike_generator(radius, n_orders=n_max or 6)
        gen.set_bits(self.bits)

        if not coeffs and bias_rad == 0.0:
            return np.zeros((self._height, self._width), dtype=np.float64)

        if coeffs:
            phase = gen.generate_polynomial(coeffs)
            phase = np.nan_to_num(phase, nan=0.0)
        else:
            phase = np.zeros((self._height, self._width), dtype=np.float64)

        if bias_rad != 0.0:
            phase = phase + bias_rad

        # 孔径外置 0 弧度 (与 generate_zernike_polynomial 一致)。
        return np.where(gen.mask.astype(bool), phase, 0.0)

    def to_uint16(self, phase_radians: np.ndarray) -> np.ndarray:
        """将弧度相位转换为uint16格式 (委托至 phase_display.phase_to_slm_grayscale)。

        Args:
            phase_radians: 弧度相位数组

        Returns:
            uint16格式相位数组 (0 到 2^bits-1)
        """
        from ao_shaping.utils.slm.phase_display import phase_to_slm_grayscale

        return phase_to_slm_grayscale(phase_radians, max_grayscale=self._max_val)

    def generate_focus(
        self,
        focal_length: float,
        wavelength: float = 532e-9,
        pixel_size: float = 8e-6,
        lens_radius: float | None = None,
    ) -> np.ndarray:
        """生成聚焦图案（透镜相位）。

        Args:
            focal_length: 焦距 (m)
            wavelength: 波长 (m)
            pixel_size: 像素大小 (m)
            lens_radius: 透镜半径（像素），默认 min(height, width)/2

        Returns:
            聚焦相位 (float64, 弧度, 未包裹)，超出透镜半径的区域置为0。
            相位→灰度转换由 ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        R2 = self.xx**2 + self.yy**2
        phase = (np.pi / wavelength / focal_length) * (R2 * pixel_size**2)

        # 应用透镜半径掩模
        if lens_radius is not None:
            # 创建圆形掩模 (R <= lens_radius)
            mask = self.R <= lens_radius
            phase = phase * mask.astype(np.float64)

        return phase

    def generate_dammann_grating(
        self, order: int = 3, fill_factor: float = 0.5
    ) -> np.ndarray:
        """生成Dammann光栅二值相位图案 (0/π 弧度)。

        Args:
            order: 衍射级次数量 (通常 2, 3, 4)
            fill_factor: 填充因子 (0.0 到 1.0)

        Returns:
            Dammann光栅相位 (float64, 弧度), 二值 0/π。相位→灰度转换由
            ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        height, width = self.resolution[1], self.resolution[0]

        if order <= 0:
            order = 1

        elem_width = width // order
        elem_height = height // order

        img = np.zeros((height, width), dtype=np.float64)

        for i in range(order):
            for j in range(order):
                y_start = i * elem_height
                y_end = min((i + 1) * elem_height, height)
                x_start = j * elem_width
                x_end = min((j + 1) * elem_width, width)

                if (i + j) % 2 == 0:
                    img[y_start:y_end, x_start:x_end] = np.pi
                else:
                    img[y_start:y_end, x_start:x_end] = 0.0

        return img

    def linear_grating(
        self,
        period: float,
        phase_range: float = 2 * np.pi,
        direction: str = "vertical",
    ) -> np.ndarray:
        """生成线性（闪耀）光栅相位。

        Args:
            period: 光栅周期
            phase_range: 最大相位范围 (弧度)
            direction: 光栅方向，"vertical"（竖条纹）或 "horizontal"（横条纹）

        Returns:
            线性光栅相位 (float64, 弧度, 未包裹)。相位→灰度转换由
            ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        if direction == "horizontal":
            phase = (self.yy / period) * phase_range
        else:
            phase = (self.xx / period) * phase_range

        return phase

    def circular_grating(
        self,
        radius: float,
        phase_range: float = 2 * np.pi,
    ) -> np.ndarray:
        """生成圆形（径向）光栅相位。

        Args:
            radius: 光栅半径
            phase_range: 最大相位范围

        Returns:
            圆形光栅相位 (float64, 弧度, 未包裹)。相位→灰度转换由
            ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        rr = np.sqrt(self.xx**2 + self.yy**2)
        phase = (rr / radius) * phase_range

        return phase

    def lens(
        self,
        focal_length: float,
        wavelength: float = 532e-9,
        pixel_size: float = 8e-6,
        lens_radius: float | None = None,
    ) -> np.ndarray:
        """生成透镜相位模式。

        Args:
            focal_length: 焦距 (m)
            wavelength: 波长 (m)
            pixel_size: 像素大小 (m)
            lens_radius: 透镜半径（像素），默认 min(height, width)/2

        Returns:
            透镜相位 (float64, 弧度, 未包裹)，超出透镜半径的区域置为0。
            相位→灰度转换由 ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        xx = self.pixel_x * pixel_size
        yy = self.pixel_y * pixel_size
        xx, yy = np.meshgrid(xx, yy)
        r2 = xx**2 + yy**2
        k = 2 * np.pi / wavelength
        phase = k * (focal_length - np.sqrt(r2 + focal_length**2))

        # 应用透镜半径掩模
        if lens_radius is not None:
            # 创建圆形掩模 (R <= lens_radius * pixel_size)
            mask = np.sqrt(xx**2 + yy**2) <= (lens_radius * pixel_size)
            phase = phase * mask.astype(np.float64)

        return phase

    def hologram(
        self,
        period: float,
        phase_range: float = 2 * np.pi,
        direction: str = "vertical",
    ) -> np.ndarray:
        """生成全息图（线性光栅的别名）。

        Args:
            period: 光栅周期 (像素)
            phase_range: 最大相位范围 (弧度)
            direction: 光栅方向，"vertical"（竖条纹）或 "horizontal"（横条纹）

        Returns:
            相位图案 (float64, 弧度, 未包裹)
        """
        return self.linear_grating(
            period=period, phase_range=phase_range, direction=direction
        )

    def generate_vortex(
        self,
        topological_charge: int = 1,
        wavelength: float = 532e-9,
        pixel_size: float = 8e-6,
    ) -> np.ndarray:
        """生成涡旋相位（螺旋相位）。

        生成具有拓扑荷的涡旋相位，位移与角度Theta成正比：phi = l * Theta

        Args:
            topological_charge: 拓扑荷 (l)，可以是正负整数
            wavelength: 波长 (m)
            pixel_size: 像素大小 (m)

        Returns:
            涡旋相位 (float64, 弧度, 未包裹), 范围 [-|l|π, |l|π]。
            相位→灰度转换由 ``slm.create_phase_from_array()`` 或 :meth:`to_uint16` 完成。
        """
        # 涡旋相位：phi = l * theta，其中theta是角坐标
        return topological_charge * self.Theta

    def dammann_grating(
        self,
        width: int,
        height: int,
        order: int = 3,
        phase_range: float = 2 * np.pi,
    ) -> np.ndarray:
        """生成Dammann光栅相位图案。

        Args:
            width: 宽度
            height: 高度
            order: 衍射级次
            phase_range: 相位范围 (保留参数, 兼容调用方)

        Returns:
            相位图案 (float64, 弧度, 未包裹)
        """
        if order <= 1:
            order = 2

        period_x = width // order
        period_y = height // order

        phase_x = (self.xx // period_x) % 2 * np.pi
        phase_y = (self.yy // period_y) % 2 * np.pi

        return phase_x + phase_y

    def unwrap_phase(
        self, wrapped: np.ndarray, strategy: str | None = None
    ) -> np.ndarray:
        """解包相位（将包裹相位转换为连续相位）。

        Args:
            wrapped: 包裹相位 [0, 2π)
            strategy: 解包策略 ("goldstein", "quality_guided", "iterative",
                "least_squares", "region_growing", "simple", "fast",
                "wls"/"weighted_least_squares", "unwrap2", "one_d"/"1d",
                "herraez")

        Returns:
            连续相位 (弧度)
        """
        if wrapped.shape != self.resolution:
            resolution = tuple(wrapped.shape)
        else:
            resolution = self.resolution
        s = strategy if strategy is not None else UNWRAP_STRATEGY
        return unwrap_phase(wrapped, strategy=s, resolution=resolution)

    def wrap_phase(
        self, phase_unwrapped: np.ndarray, strategy: str = WRAP_STRATEGY
    ) -> np.ndarray:
        """包裹相位（将连续相位转换为2π范围内的包裹相位）。

        使用 PhaseWrapOptimizer 进行包裹优化，减少2π跳变产生的高频衍射误差。

        Args:
            phase_unwrapped: 连续相位 (弧度)
            strategy: 包裹策略 ("min_jump", "error_diffusion", "oversample", "repair", "hybrid")

        Returns:
            包裹相位 [0, 2π)
        """
        return PhaseWrapOptimizerHelper.wrap(phase_unwrapped, strategy=strategy)

    def wrap_phase_min_jump(self, phase_unwrapped: np.ndarray) -> np.ndarray:
        """最小跳变包裹。

        Args:
            phase_unwrapped: 连续相位

        Returns:
            包裹相位
        """
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        optimizer = PhaseWrapOptimizer(slm_height=self._height, slm_width=self._width)
        return optimizer.min_jump_wrap(phase_unwrapped)

    def wrap_phase_error_diffusion(
        self, phase_unwrapped: np.ndarray, quantization_levels: int = 256
    ) -> np.ndarray:
        """误差扩散包裹。

        Args:
            phase_unwrapped: 连续相位
            quantization_levels: 量化级数

        Returns:
            包裹相位
        """
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        optimizer = PhaseWrapOptimizer(slm_height=self._height, slm_width=self._width)
        return optimizer.error_diffusion_wrap(phase_unwrapped, quantization_levels)

    def wrap_phase_oversample(
        self, phase_unwrapped: np.ndarray, sigma_pixels: float = 0.8
    ) -> np.ndarray:
        """过采样平滑包裹。

        Args:
            phase_unwrapped: 连续相位
            sigma_pixels: 高斯平滑 sigma

        Returns:
            包裹相位
        """
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        optimizer = PhaseWrapOptimizer(
            slm_height=self._height, slm_width=self._width, oversample=2
        )
        return optimizer.oversample_smooth(phase_unwrapped, sigma_pixels)

    def detect_phase_jumps(
        self, wrapped_phase: np.ndarray, threshold: float = 0.5 * np.pi
    ) -> np.ndarray:
        """检测相位跳变位置。

        Args:
            wrapped_phase: 包裹相位
            threshold: 跳变检测阈值

        Returns:
            布尔掩模，True表示跳变边缘
        """
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        return PhaseWrapOptimizer.detect_jumps(wrapped_phase, threshold)

    def calculate_diffraction_efficiency(self, phase: np.ndarray) -> float:
        """计算衍射效率估计。

        Args:
            phase: 相位图

        Returns:
            衍射效率 [0, 1]
        """
        from ao_shaping.algorithm.signal_processing.phase_wrap import PhaseWrapOptimizer

        return PhaseWrapOptimizer.calculate_diffraction_efficiency(phase)
