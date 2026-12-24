"""场景背景建模：双时间尺度选择性均值、固定相机整数灰度差与 MOG2 包装。

设计要点：
1. 双时间尺度选择性均值只更新差分门限以内的背景像素；持续静止的强前景
   先计数、饱和后才以极慢速率吸收，避免“静止即背景”与 uint16 计数回绕；
2. 固定相机快速径冻结背景，只做 ``uint8`` 绝对差与阈值比较；
3. 各背景模式（``none`` / ``mean`` / ``mog2``）互斥，统一入口只运行一种模型。
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.spot_detector import to_gray_uint8


@dataclass
class SceneBackgroundConfig:
    """背景模型参数（``none`` / ``mean`` / ``mog2`` 互斥）。

    fixed_camera: 仅 ``mean`` 模式可用；预热后冻结背景，只做整数灰度差。
    alpha / fast_alpha: 可信背景慢尺度学习率 / 缓变过渡带快尺度追平率。
    diff_gate / update_gate: 前景差分门限 / 污染门限（实际取两者较大值）。
    jump_threshold / jump_std_threshold: 全局中值亮度与标准差突变门限；
        任一 ``<= 0`` 关闭对应判据。
    stable_frames: 强前景连续静止达到该帧数后，以 ``0.1 * alpha`` 极慢吸收。
    """

    mode: str = "mean"
    fixed_camera: bool = False
    history: int = 500
    var_threshold: float = 50.0
    detect_shadows: bool = True
    learning_rate: float = -1.0
    alpha: float = 0.02
    fast_alpha: float = 0.12
    diff_gate: float = 18.0
    update_gate: float = 32.0
    jump_threshold: float = 20.0
    jump_std_threshold: float = 16.0
    stable_frames: int = 60
    morph_kernel: int = 3
    min_fg_area: int = 4


def _build_config(
    base: SceneBackgroundConfig, kwargs: dict[str, object]
) -> SceneBackgroundConfig:
    if not kwargs:
        return base
    valid = {f.name for f in fields(SceneBackgroundConfig)}
    bad = set(kwargs) - valid
    if bad:
        raise TypeError(f"未知的背景参数: {sorted(bad)}")
    return replace(base, **kwargs)


def gray_stats(gray: np.ndarray) -> tuple[float, float]:
    """用降采样估计整帧中值亮度与灰度标准差（用于光照跳变判据）。"""
    g = to_gray_uint8(gray)
    h, w = g.shape[:2]
    small = cv2.resize(
        g, (min(w, 160), min(h, 128)), interpolation=cv2.INTER_AREA
    )
    return float(np.median(small)), float(small.std())


def is_illumination_jump(
    prev_median: float | None,
    prev_std: float | None,
    median: float,
    std: float,
    jump_threshold: float = 20.0,
    jump_std_threshold: float = 16.0,
) -> bool:
    """比较相邻帧中值亮度/标准差是否越过跳变门限。"""
    if prev_median is None or prev_std is None:
        return False
    median_jump = jump_threshold > 0 and abs(median - prev_median) > jump_threshold
    std_jump = jump_std_threshold > 0 and abs(std - prev_std) > jump_std_threshold
    return bool(median_jump or std_jump)


def fixed_camera_diff(
    gray: np.ndarray,
    background: np.ndarray,
    threshold: float | np.ndarray = 18.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """固定相机快速差分：``uint8`` 绝对差严格大于阈值输出 255。"""
    g = np.asarray(gray)
    b = np.asarray(background)
    if g.dtype != np.uint8 or b.dtype != np.uint8:
        g = to_gray_uint8(g)
        b = to_gray_uint8(b)
    if g.shape != b.shape:
        raise ValueError("当前帧与背景图尺寸必须一致")
    diff = cv2.absdiff(g, b)
    if np.isscalar(threshold):
        fg = cv2.compare(diff, float(threshold), cv2.CMP_GT)
    else:
        thr = np.asarray(threshold)
        if thr.shape != diff.shape:
            raise ValueError("阈值数组尺寸必须与帧一致")
        if thr.dtype != np.uint8:
            thr = np.clip(thr, 0, 255).astype(np.uint8)
        fg = cv2.compare(diff, thr, cv2.CMP_GT)
    if mask is not None:
        m = np.asarray(mask)
        if m.shape != fg.shape:
            raise ValueError("掩膜尺寸必须与帧一致")
        fg = cv2.bitwise_and(fg, np.where(m > 0, 255, 0).astype(np.uint8))
    return fg


def increment_saturated(
    counter: np.ndarray, mask: np.ndarray | None = None, amount: int = 1
) -> np.ndarray:
    """``uint16`` 饱和加法计数，防止连续静止前景计数回绕。"""
    if counter.dtype != np.uint16:
        raise TypeError("计数器必须为 uint16")
    if amount < 0:
        raise ValueError("增量不能为负")
    if mask is None:
        cv2.add(counter, int(amount), dst=counter)
    else:
        m = np.asarray(mask)
        if m.shape != counter.shape:
            raise ValueError("掩膜尺寸必须与计数器一致")
        cv2.add(
            counter,
            int(amount),
            dst=counter,
            mask=np.where(m > 0, 255, 0).astype(np.uint8),
        )
    return counter


def _valid_from_exclude(
    gray: np.ndarray, exclude_mask: np.ndarray | None
) -> np.ndarray | None:
    """把近过曝掩膜转成 ``0/255`` 的有效像素掩膜（None 表示不限制）。"""
    if exclude_mask is None:
        return None
    m = np.asarray(exclude_mask)
    if m.shape != gray.shape:
        raise ValueError("掩膜尺寸必须与帧一致")
    if not bool(m.any()):
        return None
    return np.where(m > 0, 0, 255).astype(np.uint8)


def clean_foreground(
    mask: np.ndarray, morph_kernel: int = 0, min_fg_area: float = 0.0
) -> np.ndarray:
    """前景掩膜开运算并按面积剔除小连通域（就地清理）。"""
    fg = np.asarray(mask, dtype=np.uint8)
    if morph_kernel and morph_kernel > 1:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(morph_kernel), int(morph_kernel))
        )
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    if min_fg_area and min_fg_area > 0 and cv2.countNonZero(fg):
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg, connectivity=8
        )
        for label in range(1, n_labels):
            if float(stats[label, cv2.CC_STAT_AREA]) >= float(min_fg_area):
                continue
            x0 = int(stats[label, cv2.CC_STAT_LEFT])
            y0 = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            roi = fg[y0 : y0 + h, x0 : x0 + w]
            roi[labels[y0 : y0 + h, x0 : x0 + w] == label] = 0
    return fg


class SelectiveMeanBackground:
    """双时间尺度选择性均值背景，输出 ``uint8`` 前景掩膜（0/255）。

    ``apply`` 遇到全局亮度/对比度跳变时重置模型、累计 ``jump_events`` 并跳过
    重建两帧（``rebuilding`` 为真）后再输出前景。
    """

    def __init__(
        self, config: SceneBackgroundConfig | None = None, **kwargs: object
    ):
        cfg = _build_config(config or SceneBackgroundConfig(), kwargs)
        if cfg.mode != "mean":
            raise ValueError("SelectiveMeanBackground 仅支持 mean 模式")
        self.cfg = cfg
        self.jump_events = 0
        self.reset()

    @property
    def rebuilding(self) -> bool:
        """当前是否处于背景重建跳过期。"""
        return self._skip > 0

    @property
    def background_image(self) -> np.ndarray | None:
        """固定模式下为冻结背景（uint8），均值模式下为慢尺度背景（float32）。"""
        if self._static is not None:
            return self._static
        return self._slow

    def reset(self) -> None:
        """清空模型状态并回到两帧预热跳过期（保留累计 ``jump_events``）。"""
        self._slow: np.ndarray | None = None
        self._static: np.ndarray | None = None
        self._stable: np.ndarray | None = None
        self._prev_median: float | None = None
        self._prev_std: float | None = None
        self._frames = 0
        self._skip = 2

    def apply(
        self, frame: np.ndarray, *, exclude_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """输入任意常见帧，返回与输入同尺寸的 ``uint8`` 前景掩膜。

        ``exclude_mask`` 为建立背景阶段检出的近过曝区域：这些像素既不更新背景
        模型，也不输出前景。
        """
        gray = to_gray_uint8(frame)
        valid = _valid_from_exclude(gray, exclude_mask)
        cfg = self.cfg
        if float(cfg.jump_threshold) > 0 or float(cfg.jump_std_threshold) > 0:
            if valid is None:
                med, std = gray_stats(gray)
            else:
                sample = gray[valid > 0]
                if not sample.size:
                    return np.zeros_like(gray)
                med, std = float(np.median(sample)), float(sample.std())
            if is_illumination_jump(
                self._prev_median,
                self._prev_std,
                med,
                std,
                float(cfg.jump_threshold),
                float(cfg.jump_std_threshold),
            ):
                self.jump_events += 1
                self.reset()
            self._prev_median = med
            self._prev_std = std

        if self._skip > 0:
            self._skip -= 1
            if cfg.fixed_camera:
                if self._static is None:
                    self._static = (
                        np.where(valid > 0, gray, 0).astype(np.uint8)
                        if valid is not None
                        else gray.copy()
                    )
                else:
                    blended = cv2.addWeighted(self._static, 0.5, gray, 0.5, 0.0)
                    if valid is None:
                        self._static = blended
                    else:
                        cv2.copyTo(blended, valid, dst=self._static)
            else:
                self._mean_foreground(gray, valid)
            return np.zeros_like(gray)

        self._frames += 1
        if cfg.fixed_camera:
            fg = self._static_foreground(gray, valid)
        else:
            fg = self._mean_foreground(gray, valid)
        fg = clean_foreground(
            fg, int(cfg.morph_kernel), float(cfg.min_fg_area)
        )
        return fg if valid is None else cv2.bitwise_and(fg, valid)

    def _static_foreground(
        self, gray: np.ndarray, valid: np.ndarray | None = None
    ) -> np.ndarray:
        if self._static is None:
            self._static = (
                np.where(valid > 0, gray, 0).astype(np.uint8)
                if valid is not None
                else gray.copy()
            )
            return np.zeros_like(gray)
        return fixed_camera_diff(
            gray, self._static, float(self.cfg.diff_gate), mask=valid
        )

    def _mean_foreground(
        self, gray: np.ndarray, valid: np.ndarray | None = None
    ) -> np.ndarray:
        g = gray.astype(np.float32)
        if self._slow is None:
            self._slow = (
                np.where(valid > 0, g, 0).astype(np.float32)
                if valid is not None
                else g.copy()
            )
            self._stable = np.zeros(gray.shape, dtype=np.uint16)
            return np.zeros(gray.shape, dtype=np.uint8)

        diff = cv2.absdiff(g, self._slow)
        gate = float(self.cfg.diff_gate)
        upd_gate = max(float(self.cfg.update_gate), gate)
        foreground = cv2.compare(diff, gate, cv2.CMP_GT)
        strong = cv2.compare(diff, upd_gate, cv2.CMP_GT)
        if valid is not None:
            foreground = cv2.bitwise_and(foreground, valid)
            strong = cv2.bitwise_and(strong, valid)
        assert self._stable is not None
        increment_saturated(self._stable, strong)
        weak = cv2.bitwise_not(strong)
        # 非强前景（弱前景或可信背景）计数清零
        cv2.subtract(self._stable, self._stable, dst=self._stable, mask=weak)
        calm = (
            cv2.bitwise_and(cv2.bitwise_not(foreground), valid)
            if valid is not None
            else cv2.bitwise_not(foreground)
        )
        self._update_slow(g, calm, float(self.cfg.alpha))
        border = cv2.bitwise_and(foreground, weak)
        self._update_slow(g, border, float(self.cfg.fast_alpha))
        frozen = cv2.compare(
            self._stable, int(self.cfg.stable_frames), cv2.CMP_GE
        )
        self._update_slow(
            g,
            cv2.bitwise_and(frozen, strong),
            float(self.cfg.alpha) * 0.1,
        )
        return foreground

    def _update_slow(self, g: np.ndarray, mask: np.ndarray, alpha: float) -> None:
        if mask.any() and self._slow is not None:
            cv2.accumulateWeighted(g, self._slow, alpha, mask=mask)


class Mog2Background:
    """OpenCV MOG2 包装：可关闭学习只做前景检测。"""

    def __init__(
        self,
        config: SceneBackgroundConfig | None = None,
        learn: bool = True,
        **kwargs: object,
    ):
        cfg = _build_config(
            config or SceneBackgroundConfig(mode="mog2"), kwargs
        )
        if cfg.mode != "mog2":
            raise ValueError("Mog2Background 仅支持 mog2 模式")
        self.cfg = cfg
        self.learn = bool(learn)
        self._mog2: cv2.BackgroundSubtractorMOG2 | None = None
        self.reset()

    def reset(self) -> None:
        cfg = self.cfg
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=int(cfg.history),
            varThreshold=float(cfg.var_threshold),
            detectShadows=bool(cfg.detect_shadows),
        )

    @property
    def background_image(self) -> np.ndarray | None:
        """返回 MOG2 当前背景图（调试与测试观测用）。"""
        if self._mog2 is None:
            return None
        return self._mog2.getBackgroundImage()

    def apply(
        self,
        frame: np.ndarray,
        learning_rate: float | None = None,
        learn: bool | None = None,
        *,
        exclude_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """输出前景掩膜；``learn=False`` 或学习率 0 时不更新背景模型。

        ``exclude_mask`` 指定的近过曝像素在送入 MOG2 前替换为当前背景值（模型
        尚未建立时置 0），既不把高光学进背景，也不输出该区域的前景。
        """
        assert self._mog2 is not None
        gray = to_gray_uint8(frame)
        if exclude_mask is not None and bool(np.any(exclude_mask)):
            if exclude_mask.shape != gray.shape:
                raise ValueError("掩膜尺寸必须与帧一致")
            safe = gray.copy()
            bg_img = self._mog2.getBackgroundImage()
            if bg_img is not None and bg_img.shape == gray.shape:
                safe[exclude_mask] = bg_img[exclude_mask]
            else:
                safe[exclude_mask] = 0
        else:
            safe = gray
        allow_learn = self.learn if learn is None else bool(learn)
        lr = float(self.cfg.learning_rate) if learning_rate is None else float(learning_rate)
        if not allow_learn or lr == 0.0:
            fg = self._mog2.apply(safe, learningRate=0.0)
        elif lr > 0:
            fg = self._mog2.apply(safe, learningRate=lr)
        else:
            fg = self._mog2.apply(safe)
        if self.cfg.detect_shadows:
            fg = np.where(fg == 127, 0, fg).astype(np.uint8)
        else:
            fg = np.where(fg > 0, 255, 0).astype(np.uint8)
        if exclude_mask is not None and bool(np.any(exclude_mask)):
            fg[exclude_mask] = 0
        fg = clean_foreground(
            fg, int(self.cfg.morph_kernel), float(self.cfg.min_fg_area)
        )
        if exclude_mask is not None:
            fg[exclude_mask] = 0
        return fg


class SceneBackground:
    """互斥背景入口：按 ``mode`` 只选择一个后端（``none`` 输出全零掩膜）。"""

    def __init__(
        self, config: SceneBackgroundConfig | None = None, **kwargs: object
    ):
        cfg = _build_config(config or SceneBackgroundConfig(), kwargs)
        if cfg.mode not in ("none", "mean", "mog2"):
            raise ValueError(f"未知背景模式: {cfg.mode}")
        if cfg.fixed_camera and cfg.mode != "mean":
            raise ValueError("fixed_camera 仅支持 mean 模式")
        self.cfg = cfg
        if cfg.mode == "mean":
            self._backend: SelectiveMeanBackground | Mog2Background | None = (
                SelectiveMeanBackground(cfg)
            )
        elif cfg.mode == "mog2":
            self._backend = Mog2Background(cfg)
        else:
            self._backend = None

    @property
    def mode(self) -> str:
        return self.cfg.mode

    @property
    def jump_events(self) -> int:
        if isinstance(self._backend, SelectiveMeanBackground):
            return self._backend.jump_events
        return 0

    @property
    def rebuilding(self) -> bool:
        if isinstance(self._backend, SelectiveMeanBackground):
            return self._backend.rebuilding
        return False

    def reset(self) -> None:
        if self._backend is not None:
            self._backend.reset()

    def apply(
        self, frame: np.ndarray, *, exclude_mask: np.ndarray | None = None
    ) -> np.ndarray:
        if self._backend is None:
            return np.zeros_like(to_gray_uint8(frame))
        return self._backend.apply(frame, exclude_mask=exclude_mask)
