"""两路远场光斑合束的离线仿真（线 B）。

本模块用「仿真相机 + 简化物理预测模型」评估两路独立受大气弱湍流抖动的远场光斑
在快反镜（FSM）闭环控制下能否合束，并扫描 CCD 探测速率 × FSM 控制速率，
以及对比不同质心算法 / 整定公式 / 优化搜索的速度与收敛耗时。

物理假设（全部在报告中写明，不得用解析公式反推实测值）:

- **湍流相位屏**：复用 :func:`ao_shaping.drivers.sim.beam_backend.turbulence_phase`
  （FFT 谱 Kolmogorov / von Karman，单层薄屏）。只支持方形网格；numpy 分支缺
  次谐波 / 低频补偿，实测 σ 低于同 r0 的解析 von Karman 方差，故本模块一律
  引用**实测** jitter σ。
- **波前倾斜 → 质心抖动**：对相位屏中央圆盘（直径 ``disc_fraction`` × 屏宽）做
  最小二乘线性拟合 ``φ ≈ a·x + b·y + c``，得到 tip/tilt 斜率 ``(a, b)``（rad/px）。
  波前倾斜（rad）取 ``(a, b) × disc_radius_px``，焦面质心位移（px）等于
  倾斜 × ``k_tilt_px_per_rad``（标定常数，非解析推导）。
- **时间相关性**：湍流质心抖动为离散 OU（Ornstein-Uhlenbeck）过程，
  自相关时间 ``turbulence_decorrelation_s``（真实大气去相关时间 ~10–50 ms，
  默认 1.0 s 以保证在默认 100 Hz 控制率下可控）；稳态方差由相位屏瞬时倾斜
  决定（与 ``τ_c`` 无关），``α = dt/τ_c``，``α→1`` 退化为白噪声。
- **FSM 动力学**：命令 → 实际位置为一阶滞后（时间常数 ``tau_fsm_s``）叠加
  纯传输延迟 ``fsm_delay_s``（给阶跃响应提供非零死区 θ，供 FOPDT 拟合），
  输出限幅 ``command_limit`` 并按 ``_POSITION_STEP`` 量化（仿真内部抽象单位，详见该常量注释）。
- **合束判据**：稳态（后 50% 时长）真值残差 RMS ``< combining_tolerance_px`` 视为
  通过。误差定义 ``e = (B − refB) − (A − refA)``，与 :mod:`control` 一致。

本模块只做离线计算，不访问任何硬件；全程用 :class:`SimulatedCamera`（无硬件）
与 :class:`SimFsm`（快反动力学假体）替代实验系统。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from loguru import logger

from ao_shaping.drivers.sim.beam_backend import (
    BeamSimConfig,
    make_beam_config,
    turbulence_phase,
)
from ao_shaping.tools.dual_spot_fsm._logging import (
    configure_logging as configure_logging,
)
from ao_shaping.tools.dual_spot_fsm.camera import SimulatedCamera
from ao_shaping.tools.dual_spot_fsm.control import ControlWorker
from ao_shaping.tools.dual_spot_fsm.processing import process_frame
from ao_shaping.tools.dual_spot_fsm.tuning import (
    TUNING_METHODS,
    PidTuning,
    tune_from_step_response,
)
from ao_shaping.tools.dual_spot_fsm.types import ControlSample, Point

#: 日志级别环境变量名（与 ``_logging.ENV_VAR`` 一致，入口脚本使用）。
LOG_LEVEL_ENV = "DUAL_SPOT_FSM_LOG_LEVEL"

#: 仿真内部命令量化步长。仿真使用抽象控制单位（非驱动协议 urad 口径），
#: 与 ``k_plant_px_per_command`` / ``command_limit`` 配套；单独改口径会破坏 PID 标定。
_POSITION_STEP = 0.05


@dataclass
class CombiningSimConfig:
    """合束仿真的全部物理与数值参数。

    参数:
        width / height: 仿真相机画面尺寸（像素）。
        spot_sigma_px: 高斯光斑 σ（像素）。
        peak_intensity: 光斑峰值灰度（0~255）。
        noise_std: 相机读出噪声标准差（灰度）；0 表示无噪声。
        threshold: 质心阈值（0~255 标度）。
        ref_a / ref_b: 两路参考（目标合束）位置；``None`` 取画面中心。
        cn2: 大气折射率结构常数（湍流强度旋钮）。
        turbulence_decorrelation_s: 湍流质心抖动时间相关长度（秒）。
        k_tilt_px_per_rad: 波前倾斜（rad）→ 焦面质心位移（px）标定常数
            （标定值，非解析推导；默认 20 px/rad，配合默认 cn2 给出
            数 px 量级的开环抖动）。
        n_grid: 相位屏网格（方形，像素）。
        aperture_size: 相位屏口径（米）。
        wavelength: 波长（米）。
        l_max / l_min: 湍流外 / 内尺度（米）。
        propagation_distance: 薄屏传播距离（米）。
        disc_fraction: 相位屏中央圆盘直径占屏宽比例（提取倾斜的瞳面口径）。
        k_plant_px_per_command: FSM 命令（仿真抽象单位）→ 焦面质心位移（px）增益
            （默认 -0.05 → 满行程 ±50 px，落在 200 px 画面内）。
        tau_fsm_s: FSM 一阶滞后时间常数（秒；默认 50 ms，在 100 Hz 控制率下
            约 5 个控制步，保证 FOPDT 拟合可分辨）。
        fsm_delay_s: FSM 命令传输 / 执行纯延迟（秒），给 FOPDT 拟合提供
            非零 θ（默认 50 ms，在 100 Hz 控制率下约 5 个控制步）。
        combining_tolerance_px: 合束判据容差（稳态真值残差 RMS，px）。
        command_limit: FSM 命令限幅（±，仿真抽象单位；默认 ±1000）。
        control_rate_hz: FSM 控制回路速率（Hz）。
        camera_rate_hz: CCD 探测速率（Hz）。
        duration_s: 仿真时长（秒）。
        seed: 随机种子（湍流 A / 湍流 B / 相机噪声各自派生独立流）。
    """

    width: int = 200
    height: int = 200
    spot_sigma_px: float = 4.0
    peak_intensity: float = 220.0
    noise_std: float = 2.0
    threshold: int = 10
    ref_a: Point | None = None
    ref_b: Point | None = None

    cn2: float = 1e-13
    turbulence_decorrelation_s: float = 1.0
    k_tilt_px_per_rad: float = 20.0
    n_grid: int = 64
    aperture_size: float = 0.05
    wavelength: float = 532e-9
    l_max: float = 10.0
    l_min: float = 1e-4
    propagation_distance: float = 1.0
    disc_fraction: float = 0.9

    k_plant_px_per_command: float = -0.05
    tau_fsm_s: float = 0.05
    fsm_delay_s: float = 0.05
    combining_tolerance_px: float = 1.0
    command_limit: float = 1000.0

    control_rate_hz: float = 100.0
    camera_rate_hz: float = 50.0
    duration_s: float = 2.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"画面尺寸必须为正 (width={self.width}, height={self.height})")
        if self.control_rate_hz <= 0:
            raise ValueError(f"control_rate_hz 必须为正 ({self.control_rate_hz})")
        if self.camera_rate_hz <= 0:
            raise ValueError(f"camera_rate_hz 必须为正 ({self.camera_rate_hz})")
        if self.duration_s <= 0:
            raise ValueError(f"duration_s 必须为正 ({self.duration_s})")
        if self.n_grid <= 4:
            raise ValueError(f"n_grid 必须 > 4 ({self.n_grid})")
        if self.disc_fraction <= 0.0 or self.disc_fraction > 1.0:
            raise ValueError(f"disc_fraction 必须在 (0, 1] ({self.disc_fraction})")
        if self.fsm_delay_s < 0.0:
            raise ValueError(f"fsm_delay_s 不能为负 ({self.fsm_delay_s})")
        if self.combining_tolerance_px <= 0.0:
            raise ValueError(
                f"combining_tolerance_px 必须为正 ({self.combining_tolerance_px})"
            )
        # 参考位置缺省取画面中心。
        center: Point = ((self.width - 1) / 2.0, (self.height - 1) / 2.0)
        if self.ref_a is None:
            self.ref_a = center
        if self.ref_b is None:
            self.ref_b = center

    @property
    def beam_config(self) -> BeamSimConfig:
        """构造 ``turbulence_phase`` 所需的 ``BeamSimConfig``。"""
        return make_beam_config(
            n_grid=self.n_grid,
            aperture_size=self.aperture_size,
            wavelength=self.wavelength,
            cn2=self.cn2,
            l_max=self.l_max,
            l_min=self.l_min,
            propagation_distance=self.propagation_distance,
        )


@dataclass
class RunResult:
    """一次闭环 / 开环运行的结果统计。

    属性:
        residual_true: 真值差分误差序列 ``(ex, ey)``。
        residual_measured: 测量（质心）差分误差序列。
        command: FSM 命令序列。
        actual: FSM 实际位置序列。
        pos_a / pos_b: 两路真值光斑位置序列。
        centroid_a / centroid_b: 两路测量质心序列。
        time: 各控制步时间（秒）。
        steady_rms: 后 ``steady_fraction`` 时长内真值残差 RMS（px）。
        settling_time: 首次进入容差带且其后一直保持在带内的时刻（秒）。
        overshoot: 进入容差带后真值残差最大超调（px）。
        command_rms: 命令 RMS。
        passes: ``steady_rms < combining_tolerance_px``。
    """

    residual_true: np.ndarray
    residual_measured: np.ndarray
    command: np.ndarray
    actual: np.ndarray
    pos_a: np.ndarray
    pos_b: np.ndarray
    centroid_a: np.ndarray
    centroid_b: np.ndarray
    time: np.ndarray
    steady_rms: float
    settling_time: float
    overshoot: float
    command_rms: float
    passes: bool

    def summary(self) -> dict[str, float | bool]:
        """转为 JSON 友好字典。"""
        return {
            "steady_rms": float(self.steady_rms),
            "settling_time": float(self.settling_time),
            "overshoot": float(self.overshoot),
            "command_rms": float(self.command_rms),
            "passes": bool(self.passes),
        }


@dataclass
class StepResponseResult:
    """开环阶跃响应（供 FOPDT 拟合与整定）。

    属性:
        times: 采样时刻（秒）。
        response: 焦点 B 相对参考的位移（px）。
        step_time: 阶跃施加时刻（秒）。
        step_size: 命令阶跃幅值。
    """

    times: np.ndarray
    response: np.ndarray
    step_time: float
    step_size: float


class SimFsm:
    """快反镜假体：命令 → 实际的一阶滞后 + 限幅 + 量化（离线用）。

    实现 :class:`Fsm` 被 :class:`ControlWorker` 用到的接口
    （``is_open`` / ``send`` / ``receive`` / ``close``），并把发送即积分
    一阶滞后，使 ``actual`` 追踪 ``command``，时间常数 ``tau``。
    """

    def __init__(
        self,
        *,
        dt: float,
        tau: float,
        command_limit: float = 1000.0,
        initial: Point = (0.0, 0.0),
    ) -> None:
        if dt <= 0.0:
            raise ValueError(f"dt 必须为正 ({dt})")
        if tau <= 0.0:
            raise ValueError(f"tau 必须为正 ({tau})")
        self._dt = float(dt)
        self._tau = float(tau)
        self._limit = float(command_limit)
        self._command = (0.0, 0.0)
        self._actual = (float(initial[0]), float(initial[1]))
        self._open = True
        self.sent_count = 0
        # 纯传输延迟队列（keep-alive 时间戳，单位秒）。
        self._delay_s = 0.0
        self._delay_queue: list[tuple[float, Point]] = []

    def set_transport_delay(self, delay_s: float) -> None:
        """设置命令传输 / 执行纯延迟（秒）；``0`` 关闭。中途更新会清空队列。"""
        if delay_s < 0.0:
            raise ValueError(f"delay_s 不能为负 ({delay_s})")
        self._delay_s = float(delay_s)
        self._delay_queue.clear()
        logger.debug("SimFsm 传输延迟设为 {:.3f}s", self._delay_s)

    @property
    def _now(self) -> float:
        """仿真时钟（秒）：由发送次数 × dt 推得，避免依赖真实时钟。"""
        return self.sent_count * self._dt

    def _clamp(self, value: float) -> float:
        """命令限幅。"""
        return min(self._limit, max(-self._limit, value))

    def send(self, x: float, y: float) -> bool:
        """发送命令（进入延迟队列），并按步长推进实际位置，返回是否成功。

        实际位置 = 最新已到期命令经一阶滞后积分的量化结果；未到期的新命令
        只入队不生效。
        """
        self.sent_count += 1
        now = self._now
        self._delay_queue.append((now, (self._clamp(float(x)), self._clamp(float(y)))))
        target = self._command
        while self._delay_queue and self._delay_queue[0][0] <= now - self._delay_s:
            _, target = self._delay_queue.pop(0)
        # 一阶滞后推进到目标命令（以最新到期命令为准）。
        self._command = target
        alpha = min(1.0, self._dt / self._tau)
        ax = self._actual[0] + alpha * (self._command[0] - self._actual[0])
        ay = self._actual[1] + alpha * (self._command[1] - self._actual[1])
        # 按仿真内部步长量化（抽象控制单位）。
        self._actual = (
            round(ax / _POSITION_STEP) * _POSITION_STEP,
            round(ay / _POSITION_STEP) * _POSITION_STEP,
        )
        logger.debug(
            "SimFsm send #{} -> command=({:.2f},{:.2f}) actual=({:.2f},{:.2f})",
            self.sent_count, self._command[0], self._command[1],
            self._actual[0], self._actual[1],
        )
        return True

    def is_open(self) -> bool:
        """串口是否打开（仿真中恒为 True，``close`` 后为 False）。"""
        return self._open

    def receive(self) -> list[Point]:
        """返回最近实际位置（供兼容 ``Fsm`` 接口）。"""
        return [self._actual]

    def close(self) -> None:
        """关闭串口。"""
        self._open = False

    @property
    def actual(self) -> Point:
        """当前实际位置。"""
        return self._actual

    @property
    def command(self) -> Point:
        """当前命令。"""
        return self._command


class TurbulenceModel:
    """单路湍流质心抖动：相位屏 → 波前倾斜（圆盘最小二乘）→ EMA 时间相关。

    每步抽取一张独立相位屏（white-in-time 瞬时倾斜），再经 EMA 低通得到
    观测倾斜，相关时间为 ``decorrelation_s``。
    """

    def __init__(
        self,
        cfg: CombiningSimConfig,
        *,
        rng: np.random.Generator,
        name: str,
    ) -> None:
        self._cfg = cfg
        self._rng = rng
        self._name = name
        self._prev: Point = (0.0, 0.0)
        n = cfg.n_grid
        # 中央圆盘掩模（直径 disc_fraction × 屏宽）。
        radius = max(1.0, cfg.disc_fraction * (n / 2.0))
        yy, xx = np.mgrid[0:n, 0:n]
        cx = cy = (n - 1) / 2.0
        self._mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
        self._radius_px = radius
        # 圆盘上的坐标（像素，中心为原点）。
        self._px = xx[self._mask] - cx
        self._py = yy[self._mask] - cy
        self._n_pts = int(self._mask.sum())
        # 最小二乘正规方程（x, y, 1 基）预分解，避免每步重复求逆。
        a_mat = np.column_stack([self._px, self._py, np.ones(self._n_pts)])
        self._lsq = np.linalg.pinv(a_mat)
        logger.debug("TurbulenceModel[{}] 圆盘半径={:.1f}px 采样点={}",
                     name, radius, self._n_pts)

    def _instant_tilt(self) -> Point:
        """抽一张相位屏，返回圆盘最小二乘 tip/tilt 斜率 (a, b)（rad/px）。"""
        cfg = self._cfg
        phase = turbulence_phase(
            cfg.beam_config,
            cn2=cfg.cn2,
            l_max=cfg.l_max,
            l_min=cfg.l_min,
            propagation_distance=cfg.propagation_distance,
            rng=self._rng,
        )
        # 圆盘内线性拟合 φ ≈ a·x + b·y + c；最小二乘系数由 pinv 给出。
        phi = phase[self._mask]
        coef = self._lsq @ phi  # (a, b, c)
        return (float(coef[0]), float(coef[1]))

    def next(self, dt_s: float) -> Point:
        """返回本步观测倾斜对应的焦面质心位移（px），已做 OU 时间相关。

        离散 OU 更新 ``obs = (1-α)·prev + sqrt(α(2-α))·inst``，其中
        ``α = dt/τ_c``：稳态方差 = 相位屏瞬时倾斜方差（由 cn2 与 k_tilt 决定，
        与 τ_c 无关），自相关时间 = ``τ_c``。``α→1`` 退化为白噪声
        （无时间相关），``α→0`` 为慢漂移（强相关）。
        """
        cfg = self._cfg
        a, b = self._instant_tilt()
        # 波前倾斜（rad）= 斜率（rad/px）× 圆盘半径（px）。
        tilt_rad = (a * self._radius_px, b * self._radius_px)
        inst = (
            tilt_rad[0] * cfg.k_tilt_px_per_rad,
            tilt_rad[1] * cfg.k_tilt_px_per_rad,
        )
        alpha = min(1.0, dt_s / cfg.turbulence_decorrelation_s)
        c = float(np.sqrt(alpha * (2.0 - alpha))) if alpha > 0.0 else 0.0
        obs = (
            (1.0 - alpha) * self._prev[0] + c * inst[0],
            (1.0 - alpha) * self._prev[1] + c * inst[1],
        )
        self._prev = obs
        logger.debug(
            "TurbulenceModel[{}] inst=({:.3f},{:.3f}) obs=({:.3f},{:.3f}) "
            "alpha={:.3f} c={:.3f}",
            self._name, inst[0], inst[1], obs[0], obs[1], alpha, c,
        )
        return obs


class DualSpotCombiningSim:
    """两路光斑合束离线仿真器。

    路 A 不受控，路 B 聚焦前由 FSM 控制。误差 ``e = (B − refB) − (A − refA)``。
    仿真循环：每控制步更新湍流抖动与 FSM 实际，按 CCD 速率采样帧并算质心，
    再按 FSM 控制速率驱动增量式 PID。
    """

    def __init__(self, cfg: CombiningSimConfig) -> None:
        self.cfg = cfg
        # 湍流 RNG 用独立种子，避免与相机噪声流（default_rng(seed)）重合。
        self._rng = np.random.default_rng(cfg.seed + 1000)
        self._cam_a = SimulatedCamera(
            cam_id=0,
            width=cfg.width,
            height=cfg.height,
            spot=cfg.ref_a,
            spot_sigma_px=cfg.spot_sigma_px,
            peak_intensity=cfg.peak_intensity,
            motion=(0.0, 0.0),
            noise_std=cfg.noise_std,
            seed=cfg.seed,
        )
        self._cam_b = SimulatedCamera(
            cam_id=1,
            width=cfg.width,
            height=cfg.height,
            spot=cfg.ref_b,
            spot_sigma_px=cfg.spot_sigma_px,
            peak_intensity=cfg.peak_intensity,
            motion=(0.0, 0.0),
            noise_std=cfg.noise_std,
            seed=cfg.seed + 1,
        )
        self._cam_a.open()
        self._cam_b.open()
        # 两路各自独立的湍流模型（共享一个 rng，顺序抽取 → 独立）。
        self._turb_a = TurbulenceModel(cfg, rng=self._rng, name="A")
        self._turb_b = TurbulenceModel(cfg, rng=self._rng, name="B")
        # 预计算质心 ROI 附近阈值处理所需的网格（供渲染加速）。
        logger.info(
            "DualSpotCombiningSim: 画面 {}x{} control={}Hz camera={}Hz "
            "cn2={:.3e} decorr={:.3f}s k_tilt={}px/rad k_plant={}px/cmd "
            "fsm_delay={:.3f}s tol={}px",
            cfg.width, cfg.height, cfg.control_rate_hz, cfg.camera_rate_hz,
            cfg.cn2, cfg.turbulence_decorrelation_s,
            cfg.k_tilt_px_per_rad, cfg.k_plant_px_per_command,
            cfg.fsm_delay_s, cfg.combining_tolerance_px,
        )

    @property
    def _control_dt(self) -> float:
        """控制步长（秒），实时取自 ``cfg``（速率扫描时随 ``cfg`` 变化）。"""
        return 1.0 / self.cfg.control_rate_hz

    @property
    def _camera_dt(self) -> float:
        """相机帧周期（秒），实时取自 ``cfg``。"""
        return 1.0 / self.cfg.camera_rate_hz

    # ---- 相机与质心 --------------------------------------------------------
    def _render_and_centroid(self, cam: SimulatedCamera, pos: Point) -> Point:
        """把光斑放到 ``pos``，采集一帧并算质心。"""
        cam.spot = pos
        image = cam.get_numpy_image(n_sample=1, skip_first=False)
        result = process_frame(image, None, self.cfg.threshold)
        if not result.valid:
            logger.warning("质心无效 (cam#{}), 位置={}", cam.cam_id, pos)
            return pos
        return result.centroid

    def _make_worker(self) -> ControlWorker:
        """构造带 ``SimFsm`` 的增量式 PID 闭环工作器（未启动）。"""
        fsm = SimFsm(
            dt=self._control_dt,
            tau=self.cfg.tau_fsm_s,
            command_limit=self.cfg.command_limit,
        )
        fsm.set_transport_delay(self.cfg.fsm_delay_s)
        return ControlWorker(fsm=fsm, cameras=2, error_limit=None)

    # ---- 开环阶跃响应（用于整定）------------------------------------------
    def step_response(
        self,
        *,
        step_size: float,
        step_time: float,
        duration_s: float | None = None,
        quiet_turbulence: bool = True,
    ) -> StepResponseResult:
        """开环阶跃响应（默认关闭湍流以拟合纯 FOPDT 对象）。

        给 FSM 命令在 ``step_time`` 施加 ``step_size`` 阶跃，记录路 B 光斑
        相对参考的位移。返回给 :func:`fit_fopdt_detailed` /
        :func:`tune_from_step_response`。

        符号约定：``control.py`` 的误差为 ``e = (B − refB) − (A − refA)``
        （输出−目标），与整定公式（ZN/CC/AMIGO）的标准约定（目标−输出）
        相差一个负号。因此这里记录 ``−k_plant·actual``（即误差在阶跃下的
        变化，取整定公式约定方向的符号），使 FOPDT 拟合的 ``K`` 与整定公式
        一致，从而整定输出能稳定 ``control.py`` 的闭环。
        """
        cfg = self.cfg
        duration = cfg.duration_s if duration_s is None else duration_s
        n_steps = max(2, int(round(duration * cfg.control_rate_hz)))
        dt = 1.0 / cfg.control_rate_hz
        fsm = SimFsm(
            dt=dt,
            tau=cfg.tau_fsm_s,
            command_limit=cfg.command_limit,
            initial=(0.0, 0.0),
        )
        # 与闭环用同一套传输延迟，保证 FOPDT 拟合对象与闭环对象一致。
        fsm.set_transport_delay(cfg.fsm_delay_s)
        times = np.zeros(n_steps, dtype=np.float64)
        response = np.zeros(n_steps, dtype=np.float64)
        for k in range(n_steps):
            t = k * dt
            times[k] = t
            command = step_size if t >= step_time else 0.0
            # 经 SimFsm（一阶滞后 + 传输延迟 + 量化）驱动，与闭环路径一致。
            fsm.send(command, 0.0)
            actual_x = fsm.actual[0]
            # 记录误差方向的变化（−k_plant·actual），见方法 docstring 符号约定。
            response[k] = -cfg.k_plant_px_per_command * actual_x
            logger.debug(
                "step_response k={} t={:.3f} cmd={:.2f} actual={:.2f} resp={:.3f}",
                k, t, command, actual_x, response[k],
            )
        logger.info(
            "开环阶跃响应完成: {} 步, step_size={}, step_time={}, delay={}s",
            n_steps, step_size, step_time, cfg.fsm_delay_s,
        )
        return StepResponseResult(
            times=times,
            response=response,
            step_time=step_time,
            step_size=step_size,
        )

    # ---- 闭环 / 开环运行 ---------------------------------------------------
    def _run_loop(
        self,
        *,
        p: float | None,
        i: float | None,
        d: float | None,
        closed_loop: bool,
    ) -> RunResult:
        """运行一次仿真（闭环或开环）。

        ``closed_loop=True`` 时用 ``(p, i, d)`` 启动增量式 PID 闭环；
        ``False`` 时 FSM 固定为 0（开环基线）。
        """
        cfg = self.cfg
        n_steps = max(2, int(round(cfg.duration_s * cfg.control_rate_hz)))
        dt = self._control_dt
        worker = self._make_worker()
        if closed_loop:
            if p is None or i is None or d is None:
                raise ValueError("闭环运行必须提供 p, i, d")
            # 初始命令与参考（与 start_loop 契约一致）。
            worker.manual_send((0.0, 0.0))
            worker.start_loop(cfg.ref_a or (0.0, 0.0), cfg.ref_b or (0.0, 0.0), p, i, d)
        else:
            worker.manual_send((0.0, 0.0))

        residual_true = np.zeros((n_steps, 2), dtype=np.float64)
        residual_measured = np.zeros((n_steps, 2), dtype=np.float64)
        command = np.zeros((n_steps, 2), dtype=np.float64)
        actual = np.zeros((n_steps, 2), dtype=np.float64)
        pos_a = np.zeros((n_steps, 2), dtype=np.float64)
        pos_b = np.zeros((n_steps, 2), dtype=np.float64)
        centroid_a = np.zeros((n_steps, 2), dtype=np.float64)
        centroid_b = np.zeros((n_steps, 2), dtype=np.float64)
        time_arr = np.zeros(n_steps, dtype=np.float64)

        ref_a = cfg.ref_a or (0.0, 0.0)
        ref_b = cfg.ref_b or (0.0, 0.0)
        # 采样保持的质心（相机帧间保持）。
        hold_a: Point = ref_a
        hold_b: Point = ref_b
        next_frame = 0.0
        fsm = worker._fsm  # SimFsm 实例（type: ignore[attr-defined]）

        for k in range(n_steps):
            t = k * dt
            time_arr[k] = t
            tilt_a = self._turb_a.next(dt)
            tilt_b = self._turb_b.next(dt)
            actual_fsm = fsm.actual if fsm is not None else (0.0, 0.0)
            p_a = (ref_a[0] + tilt_a[0], ref_a[1] + tilt_a[1])
            p_b = (
                ref_b[0] + tilt_b[0] + cfg.k_plant_px_per_command * actual_fsm[0],
                ref_b[1] + tilt_b[1] + cfg.k_plant_px_per_command * actual_fsm[1],
            )
            pos_a[k] = p_a
            pos_b[k] = p_b
            # 相机采样（按 CCD 速率；帧间保持）。
            if t >= next_frame:
                hold_a = self._render_and_centroid(self._cam_a, p_a)
                hold_b = self._render_and_centroid(self._cam_b, p_b)
                next_frame = t + self._camera_dt
            centroid_a[k] = hold_a
            centroid_b[k] = hold_b
            # 真值与测量差分误差。
            e_true = (
                (p_b[0] - ref_b[0]) - (p_a[0] - ref_a[0]),
                (p_b[1] - ref_b[1]) - (p_a[1] - ref_a[1]),
            )
            e_meas = (
                (hold_b[0] - ref_b[0]) - (hold_a[0] - ref_a[0]),
                (hold_b[1] - ref_b[1]) - (hold_a[1] - ref_a[1]),
            )
            residual_true[k] = e_true
            residual_measured[k] = e_meas
            # 控制步。
            sample = ControlSample(
                group=k + 1,
                a=hold_a,
                b=hold_b,
                valid_a=True,
                valid_b=True,
                processing_fps=cfg.control_rate_hz,
            )
            worker.process_sample(sample)
            command[k] = fsm.command if fsm is not None else (0.0, 0.0)
            actual[k] = fsm.actual if fsm is not None else (0.0, 0.0)
            logger.debug(
                "step {} t={:.3f} e_true=({:.3f},{:.3f}) cmd=({:.2f},{:.2f})",
                k, t, e_true[0], e_true[1], command[k][0], command[k][1],
            )

        return self._summarize(
            residual_true, residual_measured, command, actual,
            pos_a, pos_b, centroid_a, centroid_b, time_arr,
        )

    def _summarize(
        self,
        residual_true: np.ndarray,
        residual_measured: np.ndarray,
        command: np.ndarray,
        actual: np.ndarray,
        pos_a: np.ndarray,
        pos_b: np.ndarray,
        centroid_a: np.ndarray,
        centroid_b: np.ndarray,
        time_arr: np.ndarray,
    ) -> RunResult:
        """汇总统计：稳态 RMS、整定时间、超调、命令 RMS 与合束判据。"""
        cfg = self.cfg
        n = len(residual_true)
        # 稳态段 = 后 50% 时长。
        steady_start = int(n * 0.5)
        steady = residual_true[steady_start:]
        steady_rms = float(np.sqrt(np.mean(np.sum(steady**2, axis=1))))
        tol = cfg.combining_tolerance_px  # 合束容差（px）。
        # 整定时间：首次进入容差带并保持到末尾。
        mag = np.sqrt(np.sum(residual_true**2, axis=1))
        inside = mag < tol
        settle_idx = -1
        for j in range(n):
            if inside[j] and inside[j:].all():
                settle_idx = j
                break
        settling = float(time_arr[settle_idx]) if settle_idx >= 0 else float("nan")
        overshoot = 0.0
        if settle_idx >= 0:
            tail = mag[settle_idx:]
            overshoot = float(tail.max()) if len(tail) else 0.0
        command_rms = float(np.sqrt(np.mean(np.sum(command**2, axis=1))))
        logger.info(
            "运行汇总: steady_rms={:.4f}px settling={:.3f}s overshoot={:.4f}px "
            "command_rms={:.2f} passes={}",
            steady_rms, settling, overshoot, command_rms,
            steady_rms < tol,
        )
        return RunResult(
            residual_true=residual_true,
            residual_measured=residual_measured,
            command=command,
            actual=actual,
            pos_a=pos_a,
            pos_b=pos_b,
            centroid_a=centroid_a,
            centroid_b=centroid_b,
            time=time_arr,
            steady_rms=steady_rms,
            settling_time=settling,
            overshoot=overshoot,
            command_rms=command_rms,
            passes=steady_rms < tol,
        )

    def run_open_loop(self) -> RunResult:
        """开环基线（FSM 固定为 0）。"""
        logger.info("运行开环基线 (FSM=0)")
        return self._run_loop(p=None, i=None, d=None, closed_loop=False)

    def run_closed_loop(self, p: float, i: float, d: float) -> RunResult:
        """闭环运行（给定 PID 系数）。"""
        logger.info("运行闭环 p={} i={} d={}", p, i, d)
        return self._run_loop(p=p, i=i, d=d, closed_loop=True)

    # ---- 整定与优化 --------------------------------------------------------
    def tune(self, method: str = "ziegler_nichols") -> PidTuning:
        """由开环阶跃响应做 FOPDT 拟合与整定。

        以 ``step_size=100``、``step_time=0.5s`` 的阶跃响应整定。
        """
        sr = self.step_response(step_size=100.0, step_time=0.5)
        tuning = tune_from_step_response(
            sr.times,
            sr.response,
            sr.step_size,
            method=method,
            step_time=sr.step_time,
        )
        logger.info(
            "整定[{}]: p={} i={} d={} (K={} tau={} theta={} residual={})",
            method, tuning.p, tuning.i, tuning.d,
            tuning.k, tuning.tau, tuning.theta, tuning.residual,
        )
        return tuning

    def _objective(
        self,
        p: float,
        i: float,
        d: float,
        *,
        lambda_cmd: float = 1e-5,
        duration_s: float | None = None,
    ) -> float:
        """优化目标：稳态真值残差 RMS + ``lambda_cmd`` × 命令方差。

        用短时闭环运行评估（默认 1.0 s）。
        """
        cfg = self.cfg
        saved_duration = cfg.duration_s
        cfg.duration_s = cfg.duration_s if duration_s is None else duration_s
        try:
            result = self.run_closed_loop(p, i, d)
            cmd_var = float(np.mean(np.sum(result.command**2, axis=1)))
            return result.steady_rms + lambda_cmd * cmd_var
        finally:
            cfg.duration_s = saved_duration

    def optimize_grid(
        self,
        *,
        base: PidTuning,
        lambda_cmd: float = 1e-5,
        p_span: float = 0.5,
        i_span: float = 0.5,
        d_span: float = 0.5,
        n_points: int = 9,
        duration_s: float = 1.0,
    ) -> tuple[tuple[float, float, float], float, int]:
        """在整定值附近做网格搜索，返回 (最优PID, 目标值, 评估次数)。

        ``base`` 为 :class:`PidTuning`（通常来自 :meth:`tune`）。
        """
        p0, i0, d0 = float(base.p), float(base.i), float(base.d)
        p_vals = np.linspace(p0 * (1 - p_span), p0 * (1 + p_span), n_points)
        i_vals = np.linspace(i0 * (1 - i_span), i0 * (1 + i_span), n_points)
        d_vals = np.linspace(d0 * (1 - d_span), d0 * (1 + d_span), n_points)
        best: tuple[float, float, float] = (p0, i0, d0)
        best_obj = float("inf")
        count = 0
        for p in p_vals:
            for i in i_vals:
                for d in d_vals:
                    obj = self._objective(p, i, d, lambda_cmd=lambda_cmd, duration_s=duration_s)
                    count += 1
                    if obj < best_obj:
                        best_obj = obj
                        best = (float(p), float(i), float(d))
        logger.info("网格优化完成: {} 次评估, best={} obj={:.4f}", count, best, best_obj)
        return best, best_obj, count

    def optimize_nelder_mead(
        self,
        *,
        base: PidTuning,
        lambda_cmd: float = 1e-5,
        duration_s: float = 1.0,
        maxiter: int = 60,
    ) -> tuple[tuple[float, float, float], float, int]:
        """Nelder-Mead 优化（scipy），返回 (最优PID, 目标值, 评估次数)。"""
        from scipy.optimize import minimize

        x0 = np.array([float(base.p), float(base.i), float(base.d)], dtype=float)

        def obj(x: np.ndarray) -> float:
            return self._objective(
                float(x[0]), float(x[1]), float(x[2]),
                lambda_cmd=lambda_cmd, duration_s=duration_s,
            )

        res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": maxiter})
        best = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
        logger.info("Nelder-Mead 完成: {} 次评估, best={} obj={:.4f}",
                    int(res.nfev), best, float(res.fun))
        return best, float(res.fun), int(res.nfev)

    # ---- 速率扫描 ----------------------------------------------------------
    def scan_rate(
        self,
        *,
        control_rates: tuple[float, ...],
        camera_rates: tuple[float, ...],
        tuning: PidTuning,
    ) -> dict[str, Any]:
        """扫描 CCD 速率 × FSM 控制速率，返回逐组合的闭环统计。

        返回 ``{"pairs": [...], "open_loop": {...}}``。
        """
        pairs: list[dict[str, Any]] = []
        cfg = self.cfg
        for cr in control_rates:
            for cam in camera_rates:
                cfg.control_rate_hz = float(cr)
                cfg.camera_rate_hz = float(cam)
                result = self.run_closed_loop(float(tuning.p), float(tuning.i), float(tuning.d))
                pairs.append({
                    "control_hz": float(cr),
                    "camera_hz": float(cam),
                    **result.summary(),
                })
                logger.info("扫描 (control={}Hz, camera={}Hz): {}", cr, cam, result.summary())
        # 恢复默认速率。
        cfg.control_rate_hz = 100.0
        cfg.camera_rate_hz = 50.0
        open_loop = self.run_open_loop().summary()
        return {"pairs": pairs, "open_loop": open_loop}


# =============================================================================
# 算法速度对照（用户要求「仿真要测试不同算法的速度」）
# =============================================================================

#: 质心变体名。
CENTROID_VARIANTS = ("full", "roi", "threshold", "downsample")


def _centroid_variant(
    image: np.ndarray,
    dark: np.ndarray | None,
    threshold: int,
    variant: str,
    *,
    roi_box: tuple[int, int, int, int] | None = None,
    downsample: int = 2,
    high_threshold: int = 40,
) -> Point:
    """按变体计算质心（变体仅改变预处理，质心语义不变）。

    - ``full``: 全帧。
    - ``roi``: 裁剪到 ``roi_box`` 再算，结果加回裁剪原点。
    - ``threshold``: 先做高阈值掩模（低于 ``high_threshold`` 置 0），再算。
    - ``downsample``: 每 ``downsample`` 像素抽 1 再算，结果乘以 ``downsample``。
    """
    if variant == "full":
        result = process_frame(image, dark, threshold)
        return result.centroid
    if variant == "roi":
        if roi_box is None:
            raise ValueError("roi 变体需要 roi_box")
        x0, y0, x1, y1 = roi_box
        crop = image[y0:y1, x0:x1]
        crop_dark = dark[y0:y1, x0:x1] if dark is not None else None
        result = process_frame(crop, crop_dark, threshold)
        return (result.centroid[0] + x0, result.centroid[1] + y0)
    if variant == "threshold":
        masked = np.where(image < high_threshold, 0, image).astype(image.dtype)
        result = process_frame(masked, dark, threshold)
        return result.centroid
    if variant == "downsample":
        step = int(downsample)
        ds = image[::step, ::step]
        ds_dark = dark[::step, ::step] if dark is not None else None
        result = process_frame(ds, ds_dark, threshold)
        return (result.centroid[0] * step, result.centroid[1] * step)
    raise ValueError(f"未知质心变体 {variant!r}，可选 {CENTROID_VARIANTS}")


def benchmark_centroid_variants(
    image: np.ndarray,
    *,
    dark: np.ndarray | None = None,
    threshold: int = 10,
    roi_box: tuple[int, int, int, int] | None = None,
    downsample: int = 2,
    high_threshold: int = 40,
    repeat: int = 20,
) -> dict[str, dict[str, float]]:
    """测各质心变体 × 各后端的单帧耗时（秒，取中位数）。

    返回 ``{backend: {variant: seconds}}``。后端经 :func:`set_backend` 强制。
    """
    from ao_shaping.tools.dual_spot_fsm import _backends as bk

    available = bk.available_backends()
    table: dict[str, dict[str, float]] = {}
    # 预计算每个变体的耗时（后端切换是全局的，逐个后端测）。
    for backend in available:
        bk.set_backend(backend)
        row: dict[str, float] = {}
        for variant in CENTROID_VARIANTS:
            samples: list[float] = []
            for _ in range(repeat):
                t0 = time.perf_counter()
                _centroid_variant(
                    image, dark, threshold, variant,
                    roi_box=roi_box, downsample=downsample,
                    high_threshold=high_threshold,
                )
                samples.append(time.perf_counter() - t0)
            row[variant] = float(np.median(samples))
        table[backend] = row
        logger.info("质心变体后端 {}: {}", backend, row)
    bk.set_backend(None)
    return table


def benchmark_tuning_formulas(
    times: np.ndarray,
    response: np.ndarray,
    step_size: float,
    *,
    step_time: float = 0.5,
    repeat: int = 10,
) -> dict[str, float]:
    """测各整定公式（ZN/Cohen-Coon/AMIGO）的计算耗时（秒，取中位数）。"""
    out: dict[str, float] = {}
    for method in TUNING_METHODS:
        samples: list[float] = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            tune_from_step_response(
                times, response, step_size, method=method, step_time=step_time,
            )
            samples.append(time.perf_counter() - t0)
        out[method] = float(np.median(samples))
        logger.info("整定公式 {}: {:.6f}s", method, out[method])
    return out


def benchmark_turbulence_render(
    cfg: CombiningSimConfig,
    *,
    repeat: int = 10,
) -> dict[str, float]:
    """测湍流相位屏生成与单帧渲染耗时（秒，取中位数）。"""
    rng = np.random.default_rng(cfg.seed)
    screen_times: list[float] = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        turbulence_phase(
            cfg.beam_config,
            cn2=cfg.cn2, l_max=cfg.l_max, l_min=cfg.l_min,
            propagation_distance=cfg.propagation_distance, rng=rng,
        )
        screen_times.append(time.perf_counter() - t0)

    cam = SimulatedCamera(
        cam_id=0, width=cfg.width, height=cfg.height, spot=cfg.ref_a,
        spot_sigma_px=cfg.spot_sigma_px, peak_intensity=cfg.peak_intensity,
        motion=(0.0, 0.0), noise_std=cfg.noise_std, seed=cfg.seed,
    )
    cam.open()
    render_times: list[float] = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        cam.get_numpy_image(n_sample=1, skip_first=False)
        render_times.append(time.perf_counter() - t0)

    result = {
        "turbulence_screen_s": float(np.median(screen_times)),
        "render_frame_s": float(np.median(render_times)),
    }
    logger.info("湍流/渲染耗时: {}", result)
    return result


def run_speed_benchmark(
    cfg: CombiningSimConfig,
    *,
    grid_n_points: int = 7,
    opt_duration_s: float = 1.0,
) -> dict[str, Any]:
    """运行完整算法速度对照，返回可序列化结果字典。

    覆盖：质心变体 × 后端、整定公式、网格 vs Nelder-Mead 收敛、湍流/渲染。
    ``grid_n_points`` / ``opt_duration_s`` 控制优化预算，便于测试缩小。
    """
    # 一张代表帧。
    cam = SimulatedCamera(
        cam_id=0, width=cfg.width, height=cfg.height, spot=cfg.ref_a,
        spot_sigma_px=cfg.spot_sigma_px, peak_intensity=cfg.peak_intensity,
        motion=(0.0, 0.0), noise_std=cfg.noise_std, seed=cfg.seed,
    )
    cam.open()
    image = cam.get_numpy_image(n_sample=1, skip_first=False)
    cx, cy = int(cfg.ref_a[0] or 0), int(cfg.ref_a[1] or 0)
    roi_box = (max(0, cx - 24), max(0, cy - 24), cx + 24, cy + 24)

    centroid = benchmark_centroid_variants(image, roi_box=roi_box)

    # 整定公式耗时。
    sim = DualSpotCombiningSim(cfg)
    sr = sim.step_response(step_size=100.0, step_time=0.5)
    tuning_times = benchmark_tuning_formulas(sr.times, sr.response, sr.step_size, step_time=0.5)

    # 整定与优化收敛。
    base = sim.tune("ziegler_nichols")
    t0 = time.perf_counter()
    grid_best, grid_obj, grid_evals = sim.optimize_grid(
        base=base, duration_s=opt_duration_s, n_points=grid_n_points,
    )
    grid_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    nm_best, nm_obj, nm_evals = sim.optimize_nelder_mead(
        base=base, duration_s=opt_duration_s,
    )
    nm_time = time.perf_counter() - t0

    turb_render = benchmark_turbulence_render(cfg)

    return {
        "centroid_variants": centroid,
        "tuning_formulas": tuning_times,
        "optimization": {
            "grid": {
                "best_pid": [float(v) for v in grid_best],
                "objective": float(grid_obj),
                "evals": int(grid_evals),
                "wall_s": float(grid_time),
            },
            "nelder_mead": {
                "best_pid": [float(v) for v in nm_best],
                "objective": float(nm_obj),
                "evals": int(nm_evals),
                "wall_s": float(nm_time),
            },
            "base_pid": [float(base.p), float(base.i), float(base.d)],
        },
        "turbulence_render": turb_render,
    }
