"""预卷标定状态机：预卷背景 → 多曝光暗场 → 恢复曝光。

设计目标（对齐 GUI 采集线程的约束）：**标定全程不阻塞预览投递**。

阶段在采集线程内逐帧推进，不独占线程也不另外取帧：

- ``preroll`` 直接从当前工作曝光开始，复用 worker 的冻结背景累积（逐帧
  ``BackgroundAccumulator.add``），累积满 ``bg_frames`` 帧即落定；
- ``dark`` 用 :class:`ChunkedDarkAcquirer` 的短步 ``step()``：worker 每取一帧先照常
  投递预览，再推进一个 chunk 的暗场帧；逐档扫完自动拟合并恢复工作曝光。

进度以不可变 :class:`CalibrationProgress` 快照供界面线程安全读取（第几步 / 共几步、
当前步第 i / total 帧）。状态机本身只由采集线程读写，界面不直接触碰。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Callable

from loguru import logger

from ao_shaping.gui.mosquito_tracker.darkframe import (
    DARK_DEFAULT_FRAMES,
    DARK_LEVELS_MIN,
    DEFAULT_DARK_EXPOSURES_MS,
    ChunkedDarkAcquirer,
    MultiExpDarkCalibration,
)

__all__ = [
    "CALIBRATION_STEP_DARK",
    "CALIBRATION_STEP_DONE",
    "CALIBRATION_STEP_FAILED",
    "CALIBRATION_STEP_IDLE",
    "CALIBRATION_STEP_PREROLL",
    "CalibrationProgress",
    "CalibrationResult",
    "PrerollCalibration",
    "PrerollRequest",
]

#: 阶段常量：界面据这些值渲染「第几步」的文案与进度。
CALIBRATION_STEP_IDLE = "idle"
CALIBRATION_STEP_PREROLL = "preroll"
CALIBRATION_STEP_DARK = "dark"
CALIBRATION_STEP_DONE = "done"
CALIBRATION_STEP_FAILED = "failed"

#: 正在标定的阶段集合（idle / done / failed 之外）。
ACTIVE_STEPS: frozenset[str] = frozenset(
    {
        CALIBRATION_STEP_PREROLL,
        CALIBRATION_STEP_DARK,
    }
)


@dataclass(frozen=True)
class CalibrationProgress:
    """预卷标定进度快照（不可变，界面线程可安全读取）。

    ``step_index`` / ``step_count`` 是「第几步 / 共几步」（idle、done、failed 为 0）；
    ``frame_index`` / ``frame_total`` 是当前步内「第 i 帧 / 目标 total 帧」：
    ``preroll`` 为背景帧 / 目标帧数，``dark`` 为暗场帧 / 总帧数。
    """

    step: str = CALIBRATION_STEP_IDLE
    step_index: int = 0
    step_count: int = 0
    frame_index: int = 0
    frame_total: int = 0
    message: str = ""

    @property
    def running(self) -> bool:
        """是否正在标定（未空闲、未完成、未失败）。"""
        return self.step in ACTIVE_STEPS

    @property
    def fraction(self) -> float:
        """当前步完成度（0~1，供进度条；目标未知时为 0）。"""
        if self.frame_total <= 0:
            return 0.0
        return max(0.0, min(1.0, self.frame_index / float(self.frame_total)))


@dataclass(frozen=True)
class CalibrationResult:
    """一次预卷标定的收尾结果（成功时携带各阶段产出）。"""

    ok: bool
    exposure_ms: float | None = None
    background_frames: int = 0
    dark: MultiExpDarkCalibration | None = None
    message: str = ""


@dataclass(frozen=True)
class PrerollRequest:
    """界面投递给采集线程的一次预卷标定请求（不可变，可跨线程传递）。"""

    bg_frames: int | None = None
    do_dark: bool = False
    dark_exposures_ms: tuple[float, ...] = DEFAULT_DARK_EXPOSURES_MS
    dark_frames_per_level: int = DARK_DEFAULT_FRAMES
    dark_chunk_frames: int = 2

    def validate(self) -> None:
        """校验请求参数：不合法在调用方（界面线程）就抛 ``ValueError``。"""
        if self.bg_frames is not None and self.bg_frames < 1:
            raise ValueError(f"预卷背景帧数须 >= 1: {self.bg_frames!r}")
        if self.dark_frames_per_level < 2:
            raise ValueError(f"每档暗场至少 2 帧: {self.dark_frames_per_level!r}")
        if self.dark_chunk_frames < 1:
            raise ValueError(f"暗场单步帧数须 >= 1: {self.dark_chunk_frames!r}")
        if self.do_dark:
            if len(self.dark_exposures_ms) < DARK_LEVELS_MIN:
                raise ValueError(
                    f"多曝光暗场至少需要 {DARK_LEVELS_MIN} 个曝光档: "
                    f"{self.dark_exposures_ms!r}"
                )
            for exposure in self.dark_exposures_ms:
                if not math.isfinite(float(exposure)) or float(exposure) <= 0.0:
                    raise ValueError(f"暗场曝光档必须为正的有限数: {exposure!r}")


@dataclass
class PrerollCalibration:
    """预卷标定状态机（只在采集线程内推进；界面只读 :class:`CalibrationProgress`）。

    两段串行：从当前工作曝光直接开始预卷 ``bg_frames`` 帧建立冻结背景 →
    多曝光暗场（``do_dark=True`` 时镜头盖住后执行）→ 恢复工作曝光。默认只做
    第一段；暗场由 :class:`ChunkedDarkAcquirer` 分短步采集，末态曝光 = 工作曝光。

    用法（采集线程内）：``start(exposure_ms=当前曝光)`` 进入预卷阶段；背景累积期间
    调 :meth:`report_preroll_progress`，落定时调 :meth:`notify_preroll_done`；暗场阶段
    每帧调 :meth:`advance_dark`。阶段切换、完成与失败都通过 ``on_progress`` 回调
    **同步**上报（回调内可读 :meth:`result`）。
    """

    bg_frames: int = 8
    do_dark: bool = False
    dark_exposures_ms: Sequence[float] = DEFAULT_DARK_EXPOSURES_MS
    dark_frames_per_level: int = DARK_DEFAULT_FRAMES
    dark_chunk_frames: int = 2
    dark_settle_frames: int = 2
    on_progress: Callable[[CalibrationProgress], None] | None = None

    _step: str = field(default=CALIBRATION_STEP_IDLE, init=False)
    _step_index: int = field(default=0, init=False)
    _step_count: int = field(default=0, init=False)
    _frame_index: int = field(default=0, init=False)
    _frame_total: int = field(default=0, init=False)
    _message: str = field(default="", init=False)
    _working_exposure: float | None = field(default=None, init=False)
    _background_frames: int = field(default=0, init=False)
    _dark: MultiExpDarkCalibration | None = field(default=None, init=False)
    _dark_acquirer: ChunkedDarkAcquirer | None = field(default=None, init=False)
    _dark_level_text: str = field(default="", init=False)
    _result: CalibrationResult | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.dark_exposures_ms = tuple(float(x) for x in self.dark_exposures_ms)
        if self.bg_frames < 1:
            raise ValueError(f"预卷背景帧数须 >= 1: {self.bg_frames!r}")
        if self.dark_frames_per_level < 2:
            raise ValueError(f"每档暗场至少 2 帧: {self.dark_frames_per_level!r}")
        if self.dark_chunk_frames < 1:
            raise ValueError(f"暗场单步帧数须 >= 1: {self.dark_chunk_frames!r}")
        if self.dark_settle_frames < 0:
            raise ValueError(f"暗场 settle 帧数须 >= 0: {self.dark_settle_frames!r}")
        if self.do_dark:
            if len(self.dark_exposures_ms) < DARK_LEVELS_MIN:
                raise ValueError(
                    f"多曝光暗场至少需要 {DARK_LEVELS_MIN} 个曝光档: "
                    f"{self.dark_exposures_ms!r}"
                )
            for exposure in self.dark_exposures_ms:
                if not math.isfinite(exposure) or exposure <= 0.0:
                    raise ValueError(f"暗场曝光档必须为正的有限数: {exposure!r}")

    # ---------------------------------------------------------------- 只读快照
    @property
    def step(self) -> str:
        return self._step

    @property
    def active(self) -> bool:
        """是否处于进行中的阶段（未完成、未失败）。"""
        return self._step in ACTIVE_STEPS

    @property
    def finished(self) -> bool:
        """是否已产出结果（成功或失败）。"""
        return self._result is not None

    def progress(self) -> CalibrationProgress:
        """当前进度快照（不可变）。"""
        return CalibrationProgress(
            step=self._step,
            step_index=self._step_index,
            step_count=self._step_count,
            frame_index=self._frame_index,
            frame_total=self._frame_total,
            message=self._message,
        )

    def result(self) -> CalibrationResult | None:
        """收尾结果；尚未收尾时为 ``None``。"""
        return self._result

    # ---------------------------------------------------------------- 控制入口
    def start(self, *, exposure_ms: float | None = None) -> None:
        """进入预卷背景阶段（已在运行则忽略，避免重复启动打乱进度）。

        ``exposure_ms`` 为当前工作曝光（仅用于进度文案与收尾结果）；未给出时等
        :meth:`notify_preroll_done` 落定再补齐。预卷从当前曝光直接开始，不再探测。
        """
        if self.active:
            logger.debug("预卷标定已在进行中，忽略重复 start")
            return
        self._result = None
        self._dark = None
        self._dark_acquirer = None
        self._dark_level_text = ""
        self._working_exposure = None
        if (
            exposure_ms is not None
            and math.isfinite(float(exposure_ms))
            and float(exposure_ms) > 0.0
        ):
            self._working_exposure = float(exposure_ms)
        self._background_frames = 0
        self._step = CALIBRATION_STEP_PREROLL
        self._step_index = 1
        self._step_count = 2 if self.do_dark else 1
        self._frame_index = 0
        self._frame_total = self.bg_frames
        self._message = (
            f"预卷背景建立中（工作曝光 {self._exposure_label()}，"
            f"目标 {self.bg_frames} 帧）"
        )
        logger.info(
            "预卷标定开始：bg_frames={} do_dark={} 总步数={}",
            self.bg_frames,
            self.do_dark,
            self._step_count,
        )
        self._emit()

    def report_preroll_progress(self, frames: int) -> None:
        """预卷背景累积进度（已攒帧数，封顶到目标帧数）。"""
        if self._step != CALIBRATION_STEP_PREROLL:
            return
        value = max(0, min(int(frames), self.bg_frames))
        if value == self._frame_index:
            return
        self._frame_index = value
        self._message = (
            f"预卷背景建立中（工作曝光 {self._exposure_label()}，"
            f"{value}/{self.bg_frames} 帧）"
        )
        self._emit()

    def notify_preroll_done(
        self, built_frames: int, *, exposure_ms: float | None = None
    ) -> None:
        """冻结背景落定：无暗场直接完成；有暗场进入暗场阶段等 ``advance_dark``。"""
        if self._step != CALIBRATION_STEP_PREROLL:
            return
        self._background_frames = int(built_frames)
        if (
            exposure_ms is not None
            and math.isfinite(float(exposure_ms))
            and float(exposure_ms) > 0.0
        ):
            self._working_exposure = float(exposure_ms)
        self._frame_index = self._background_frames
        if not self.do_dark:
            self._finish(ok=True, message=self._success_message("未采集暗场"))
            return
        self._step = CALIBRATION_STEP_DARK
        self._step_index = 2
        self._frame_index = 0
        self._frame_total = len(self.dark_exposures_ms) * self.dark_frames_per_level
        self._dark_level_text = ""
        self._message = (
            f"多曝光暗场采集（{len(self.dark_exposures_ms)} 档 × "
            f"{self.dark_frames_per_level} 帧）"
        )
        self._emit()

    def advance_dark(self, source: object) -> None:
        """暗场阶段短步推进：一次调用最多让采集器读 ``dark_chunk_frames`` 帧。

        由 worker 在每帧边界调用；单步很快返回，预览照常投递。采集器进入每个
        曝光档时会立即切曝光（含 settle 丢帧），逐档扫完由 :meth:`finish` 拟合
        并恢复进入暗场前的工作曝光。
        """
        if self._step != CALIBRATION_STEP_DARK:
            return
        if self._dark_acquirer is None:
            try:
                acquirer = ChunkedDarkAcquirer(
                    source,
                    self.dark_exposures_ms,
                    self.dark_frames_per_level,
                    settle_frames=self.dark_settle_frames,
                    chunk_frames=self.dark_chunk_frames,
                    progress=self._on_dark_progress,
                    on_level=self._on_dark_level,
                )
            except Exception as exc:  # 宽捕获：来源不支持改曝光/参数异常都显式失败
                self._fail(f"多曝光暗场无法开始：{exc}")
                return
            self._dark_acquirer = acquirer
        acquirer = self._dark_acquirer
        try:
            finished = acquirer.step()
        except Exception as exc:  # 宽捕获：读帧/切曝光失败必须显式失败并复原曝光
            self._close_dark_acquirer()
            self._fail(f"多曝光暗场采集失败：{exc}")
            return
        if not finished:
            return
        try:
            dark = acquirer.finish()
        except Exception as exc:  # 宽捕获：拟合失败同样恢复曝光并显式失败
            self._close_dark_acquirer()
            self._fail(f"多曝光暗场拟合失败：{exc}")
            return
        self._dark = dark
        self._dark_acquirer = None
        # ``finish`` 已恢复进入暗场前的曝光（= 工作曝光），末态曝光不留在暗场档上。
        self._finish(ok=True, message=self._success_message("含多曝光暗场"))

    def abort(self, message: str = "预卷标定已中止") -> None:
        """采集被外部打断（断开 / 换源 / 读帧失败）时收尾：关闭暗场并记失败结果。"""
        if not self.active:
            return
        self._fail(message)

    # ---------------------------------------------------------------- 内部
    def _emit(self) -> None:
        if self.on_progress is not None:
            self.on_progress(self.progress())

    def _exposure_label(self) -> str:
        if self._working_exposure is None:
            return "未知"
        return f"{self._working_exposure:g} ms"

    def _success_message(self, dark_label: str) -> str:
        return (
            f"预卷标定完成（{dark_label}）：工作曝光 {self._exposure_label()}，"
            f"背景 {self._background_frames} 帧"
        )

    def _on_dark_progress(self, done: int, total: int) -> None:
        self._frame_index = max(0, int(done))
        self._frame_total = max(1, int(total))
        self._message = (
            f"多曝光暗场采集{self._dark_level_text}"
            f"（{self._frame_index}/{self._frame_total} 帧）"
        )
        self._emit()

    def _on_dark_level(
        self, level_number: int, level_count: int, exposure_ms: float
    ) -> None:
        self._dark_level_text = (
            f"：第 {int(level_number)}/{int(level_count)} 档（{float(exposure_ms):g} ms）"
        )
        self._message = (
            f"多曝光暗场采集{self._dark_level_text}"
            f"（{self._frame_index}/{self._frame_total} 帧）"
        )
        self._emit()

    def _close_dark_acquirer(self) -> None:
        acquirer = self._dark_acquirer
        self._dark_acquirer = None
        if acquirer is not None:
            try:
                acquirer.close()
            except Exception as exc:  # 宽捕获：恢复曝光失败只记录，不覆盖原始失败
                logger.warning("关闭暗场采集器时恢复曝光失败: {}", exc)

    def _fail(self, message: str) -> None:
        self._close_dark_acquirer()
        self._finish(ok=False, message=message)

    def _finish(self, *, ok: bool, message: str) -> None:
        self._step = CALIBRATION_STEP_DONE if ok else CALIBRATION_STEP_FAILED
        self._step_index = 0
        self._message = message
        self._result = CalibrationResult(
            ok=ok,
            exposure_ms=self._working_exposure,
            background_frames=self._background_frames,
            dark=self._dark,
            message=message,
        )
        if ok:
            logger.info("{}", message)
        else:
            logger.warning("{}", message)
        self._emit()
