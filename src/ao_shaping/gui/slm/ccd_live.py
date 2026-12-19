"""「实时 CCD 画面」: 复用实验系统相机配置的 streamlit 直播页 (fragment 自动刷新)。

设计契约 (父级 ``multi_slm_controller`` 依赖这些名字)
------------------------------------------------------
* :func:`render_ccd_live` —— 本 tab 的入口, 复用 :func:`bench_camera` 的配置。
* :func:`close_bench_camera` —— 父级 ``main()`` 在关页/切 tab 时可调用, 释放句柄。

为什么复用 ``bench_camera`` 而不是新加选择器
--------------------------------------------
相机型号/ID 是**一次实验内固定**的量 (侧栏「CCD参数设置」区); 本页只消费它,
不重复造一个 `cam_type`/`cam_id` 的 widget —— 否则两处各持一套选择, 换光路
直接失效。每当 ``bench_camera()`` 返回的键 ``(cam_type, cam_id)`` 变化, 句柄缓存
自动重建 (先关旧句柄再开新的)。

句柄缓存
--------
Streamlit 每次脚本运行都从零渲染, 但相机 `open()` 是昂贵的硬件操作。因此把已 open
的句柄存进 ``session_state`` (键 ``ccd_live_cam``), 配套记它对应的 ``(cam_type,
cam_id)`` 键 ``ccd_live_cache_key``; 键没变就复用句柄, 变化才重建。用户点「关闭/
释放相机」或父级 ``main()`` 显式关闭时, 才真正 ``close()`` 并把句柄从缓存清掉。

刷新节奏
--------
直播用 ``@st.fragment(run_every=...)`` 自动重跑, 每轮只抓**最新一帧**再 ``st.image``
—— 单帧 grab, 不做有界缓冲队列。抓帧异常 (无相机 / 句柄被其它进程占用) 只提示
修补办法, 绝不把 fragment 打崩。

离线可测性
----------
纯/离线逻辑 (缓存键、句柄生命周期、帧归一化、曝光写入入口) 与 ``st.*`` 调用分离,
测试经 `monkeypatch.setattr(module, "st", stub)` 驱动, 不碰真相机。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from loguru import logger

from ao_shaping.drivers.ccd.base import BaseCamera
from ao_shaping.drivers.ccd.common import (
    create_camera,
    get_camera_exposure_ms,
    get_camera_exposure_range,
)
from ao_shaping.gui.slm.bench_settings import bench_camera
from ao_shaping.utils.io import paths

__all__ = [
    "BENCH_DEFAULT_EXPOSURE_MS",
    "DARK_DEFAULT_FRAMES",
    "DARK_DEFAULT_K",
    "DARK_EXPOSURE_WARN_RATIO",
    "DARK_STATE_KEY",
    "DISPLAY_MODE_SUBTRACTED",
    "DISPLAY_MODES",
    "DarkFrame",
    "REFRESH_INTERVAL",
    "acquire_dark_frame",
    "apply_threshold",
    "cache_key_for",
    "cached_handle",
    "close_bench_camera",
    "dark_frame_path",
    "ensure_camera_handle",
    "load_dark_frame",
    "normalize_frame",
    "release_camera_handle",
    "render_ccd_live",
    "save_dark_frame",
]

#: fragment 自动重跑间隔 (s) —— 每轮抓一帧, 平衡刷新率与抓帧耗时。
REFRESH_INTERVAL = 0.15
#: 新建句柄的初始曝光 (ms)。侧栏会按光路给推荐值, 这里只作 fallback。
BENCH_DEFAULT_EXPOSURE_MS = 5.0

#: session_state 缓存键。
_HANDLE_KEY = "ccd_live_cam"
_CACHE_KEY_KEY = "ccd_live_cache_key"
#: 直播运行状态键。
_RUNNING_KEY = "ccd_live_running"
#: 显示模式 / 门限 slider 的 widget 键 (fragment 读它们决定显示哪种画面)。
_DISPLAY_MODE_WIDGET_KEY = "ccd_live_display_mode"
_THRESHOLD_WIDGET_KEY = "ccd_live_threshold"
#: 暗场标定结果在 session_state 的键 (值为 :class:`DarkFrame`) + 暗场图/σ 面板折展键。
DARK_STATE_KEY = "ccd_live_dark"
_DARK_PANEL_KEY = "ccd_live_dark_panel"

#: 暗场标定默认帧数与门限倍数 k (门限 = k × 帧间时间 σ)。
DARK_DEFAULT_FRAMES = 16
DARK_DEFAULT_K = 5.0
#: 显示模式名 (caption 与测试都引用, 改成常量免得两处写死)。
DISPLAY_MODE_RAW = "原始"
DISPLAY_MODE_SUBTRACTED = "扣暗场 + 阈值"
DISPLAY_MODE_SUBTRACTED_RAW = "扣暗场(未阈值)"
DISPLAY_MODE_DARK = "暗场图"
DISPLAY_MODES = (
    DISPLAY_MODE_RAW,
    DISPLAY_MODE_SUBTRACTED,
    DISPLAY_MODE_SUBTRACTED_RAW,
    DISPLAY_MODE_DARK,
)
#: 当前帧曝光与暗场标定曝光的相对差超过此比例时给警告 (不阻止显示)。
DARK_EXPOSURE_WARN_RATIO = 0.5

#: 供离线测试关闭真实 fragment 装饰器调用的开关 (测试置 False 走 ``_render_live_frame``)。
_FRAGMENT_ENABLED = True


def cache_key_for(cam_type: str, cam_id: int) -> str:
    """把 ``(cam_type, cam_id)`` 压成 session_state 缓存键。"""
    return f"{cam_type}::{int(cam_id)}"


def cached_handle(st: Any) -> BaseCamera | None:
    """读取缓存的已 open 句柄; 无则 ``None``。"""
    return st.session_state.get(_HANDLE_KEY)


def release_camera_handle(st: Any) -> None:
    """关闭缓存句柄 (幂等) 并清缓存。关页/换键/点释放都用它。"""
    cam = st.session_state.pop(_HANDLE_KEY, None)
    st.session_state.pop(_CACHE_KEY_KEY, None)
    if cam is None:
        return
    # 先停流再关 —— start_stream 起的取流线程不能被 close 打断。
    try:
        stop = getattr(cam, "stop_stream", None)
        if callable(stop):
            stop()
    except Exception:  # policy: 后端差异不可枚举, 释放路径不能因单步失败中断
        logger.exception("release_camera_handle: stop_stream 失败, 继续 close")
    try:
        cam.close()
    except Exception:  # policy: 同上 —— 释放是尽力而为
        logger.exception("release_camera_handle: close 失败, 句柄已从缓存清除")


def ensure_camera_handle(
    st: Any,
    cam_type: str,
    cam_id: int,
    *,
    create: Callable[..., BaseCamera] | None = None,
    exposure_time_ms: float = BENCH_DEFAULT_EXPOSURE_MS,
) -> BaseCamera | None:
    """为 ``(cam_type, cam_id)`` 取一个已 open 的缓存句柄。

    - 缓存键与请求一致 → 直接返回缓存句柄 (不复开);
    - 缓存键变了 → 先 :func:`release_camera_handle` 再建新句柄;
    - 创建或 ``open()`` 失败 → 记录日志、清缓存, 返回 ``None`` (调用方渲染空态)。

    ``create`` 可注入以便离线测试; 缺省时在**调用点**取模块级 :data:`create_camera`
    (不绑定默认值, 便于测试换替身)。
    """
    factory = create if create is not None else create_camera
    key = cache_key_for(cam_type, cam_id)
    current = st.session_state.get(_HANDLE_KEY)
    if current is not None and st.session_state.get(_CACHE_KEY_KEY) == key:
        return current

    release_camera_handle(st)
    try:
        cam = factory(cam_type, cam_id, exposure_time_ms=float(exposure_time_ms))
    except Exception:  # policy: 后端 SDK 缺失/类型未知/枚举失败, 构造即抛
        logger.exception("ensure_camera_handle: create({}, {}) 失败", cam_type, cam_id)
        return None
    try:
        cam.open()
    except Exception:  # policy: 设备被占用 / 未找到, open 即抛
        logger.exception("ensure_camera_handle: open({}, {}) 失败", cam_type, cam_id)
        try:
            cam.close()
        except Exception:  # policy: 释放尽力而为
            logger.exception("ensure_camera_handle: open 失败后 close 也失败")
        return None
    st.session_state[_HANDLE_KEY] = cam
    st.session_state[_CACHE_KEY_KEY] = key
    return cam


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """把任意灰度 raw 帧压成 0..255 uint8 供 ``st.image`` 直接显示。

    与 ``transfer_desktop/live_view.display_frame`` 同规则 (减 1% 分位背景再按峰值
    归一): 直接 ``clip`` 会让 counts 口径的一帧几乎全黑。这里**本地复制**而不 import
    ``transfer_desktop.live_view``, 因为那模块顶层拉 Qt 而本页是纯 streamlit fragment。
    """
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    arr = np.clip(arr - float(np.percentile(arr, 1)), 0.0, None)
    peak = float(arr.max())
    if peak > 0:
        arr = arr * (255.0 / peak)
    return arr.astype(np.uint8)


# ---------------------------------------------------------------------------
# 暗场标定 / 扣暗场 + 固定噪声阈值
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DarkFrame:
    """一次暗场标定的结果与参数 (纯数据, 可序列化)。

    ``frame`` 为逐像素中值帧, ``sigma`` 为逐像素**帧间时间**标准差, ``timestamp``
    是 UTC ISO 串 —— 三者连同采集参数一起落盘, 下次开页直接载入。
    """

    frame: np.ndarray
    sigma: np.ndarray
    n_frames: int
    exposure_ms: float
    mean: float
    sigma_median: float
    timestamp: str
    cam_type: str = ""
    cam_id: int = 0

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.frame.shape)

    @property
    def default_threshold(self) -> float:
        """``k=DARK_DEFAULT_K`` 时的门限 (等效灰度值), 即默认显示门限。"""
        return float(DARK_DEFAULT_K * self.sigma_median)


def _as_gray(frame: np.ndarray) -> np.ndarray:
    """任意一帧压缩成 2D (多通道取首通道), 与 :func:`normalize_frame` 同口径。"""
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def dark_frame_path(cam_type: str, cam_id: int) -> Path:
    """暗场标定结果的持久化路径 (``<数据目录>/debug/darkframe_beamquality_<cam>_<id>_<日期>/``)。

    按相机与**日期**分目录 (物理设备产物必须落 ``data/debug``); 同日重复标定就地
    覆盖, 历史按天保留。``cam_id`` 进路径以免同型号两台相机互相覆盖。
    """
    stamp = datetime.now().strftime("%Y%m%d")
    root = paths.data_subdir(
        "debug", f"darkframe_beamquality_{cam_type}_{int(cam_id)}_{stamp}"
    )
    return root / "dark_frame.npz"


def save_dark_frame(dark: DarkFrame, path: Path) -> Path:
    """把 :class:`DarkFrame` 写成单个 ``.npz`` (帧 + σ + 标量参数)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frame=dark.frame.astype(np.uint16, copy=False),
        sigma=dark.sigma.astype(np.float32, copy=False),
        n_frames=np.int64(dark.n_frames),
        exposure_ms=np.float64(dark.exposure_ms),
        mean=np.float64(dark.mean),
        sigma_median=np.float64(dark.sigma_median),
        timestamp=np.str_(dark.timestamp),
        cam_type=np.str_(dark.cam_type),
        cam_id=np.int64(dark.cam_id),
    )
    # 同目录留一份人类可读的元数据, 便于事后核对 (不参与载入)。
    meta = {
        "cam_type": dark.cam_type,
        "cam_id": int(dark.cam_id),
        "n_frames": int(dark.n_frames),
        "exposure_ms": float(dark.exposure_ms),
        "mean": float(dark.mean),
        "sigma_median": float(dark.sigma_median),
        "shape": list(dark.shape),
        "timestamp": dark.timestamp,
        "default_k": DARK_DEFAULT_K,
        "default_threshold": dark.default_threshold,
    }
    (path.parent / "dark_frame_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def load_dark_frame(path: Path) -> DarkFrame | None:
    """读回 :func:`save_dark_frame` 的产物; 文件缺失/损坏/字段不全返回 ``None``。"""
    try:
        with np.load(Path(path)) as data:
            return DarkFrame(
                frame=np.asarray(data["frame"], dtype=np.uint16),
                sigma=np.asarray(data["sigma"], dtype=np.float64),
                n_frames=int(data["n_frames"]),
                exposure_ms=float(data["exposure_ms"]),
                mean=float(data["mean"]),
                sigma_median=float(data["sigma_median"]),
                timestamp=str(data["timestamp"]),
                cam_type=str(data["cam_type"]),
                cam_id=int(data["cam_id"]),
            )
    except (OSError, KeyError, ValueError):
        logger.exception("load_dark_frame: 读取暗场失败 {}", path)
        return None


def acquire_dark_frame(
    cam: BaseCamera,
    n_frames: int = DARK_DEFAULT_FRAMES,
    *,
    cam_type: str = "",
    cam_id: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> DarkFrame:
    """盖住镜头时连采 ``n_frames`` 帧, 求逐像素中值帧与帧间时间 σ。

    中值比均值抗热像素/宇宙线; σ 用 ``np.std(ddof=1)`` 逐像素算 (帧间时间噪声),
    用来给固定门限。帧尺寸变化立即抛错 —— 暗场不能跨尺寸使用。``progress`` 每采
    一帧回调 ``(已采集, 总数)``, 界面据此显示剩余帧数。采样不触碰 ``session_state``,
    也不参与显示: 只有返回的 :class:`DarkFrame` 会被缓存并被显示链路使用。
    """
    if n_frames < 2:
        raise ValueError(f"暗场标定至少需要 2 帧, 收到 {n_frames}")
    actual_exposure = float(get_camera_exposure_ms(cam))
    stack: np.ndarray | None = None
    for idx in range(n_frames):
        frame = _as_gray(cam.get_numpy_image(1, skip_first=False))
        if stack is None:
            stack = np.empty((n_frames, *frame.shape), dtype=np.float64)
        elif frame.shape != stack.shape[1:]:
            raise ValueError(
                f"暗场采集期间帧尺寸变化: {stack.shape[1:]} → {frame.shape}, 请重新标定"
            )
        stack[idx] = np.nan_to_num(
            frame.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        if progress is not None:
            progress(idx + 1, n_frames)
    assert stack is not None  # n_frames >= 2 且首帧必建缓冲
    median = np.median(stack, axis=0)
    sigma = np.std(stack, axis=0, ddof=1)
    return DarkFrame(
        frame=median.astype(np.uint16),
        sigma=sigma,
        n_frames=int(n_frames),
        exposure_ms=actual_exposure,
        mean=float(median.mean()),
        sigma_median=float(np.median(sigma)),
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cam_type=cam_type,
        cam_id=int(cam_id),
    )


def apply_threshold(
    frame: np.ndarray,
    dark: DarkFrame,
    threshold: float,
    *,
    subtract: bool = True,
) -> tuple[np.ndarray, float]:
    """当前帧去暗场并做固定门限: 低于门限置 0, 其余保留原值。

    返回 ``(处理后帧, 掩膜内像素占比)``; 占比供界面标注「本帧有信号像素占全幅 x%」,
    让操作者一眼看出暗场/门限扣掉了多少。尺寸与暗场不符直接抛 ``ValueError``
    (调用方据此提示重新标定), 不静默裁剪或广播。
    """
    arr = _as_gray(frame)
    if tuple(arr.shape) != dark.shape:
        raise ValueError(
            f"当前帧尺寸 {tuple(arr.shape)} 与暗场 {dark.shape} 不一致, 请重新标定暗场"
        )
    work = np.array(arr, dtype=np.float64, copy=True)
    if subtract:
        # 就地减 (work 是私有副本, 不改调用方的 uint 帧)。
        work -= dark.frame
    np.maximum(work - float(threshold), 0.0, out=work)
    total = int(work.size) or 1
    return work, float(np.count_nonzero(work)) / float(total)


def _exposure_mismatch(current_ms: float, reference_ms: float) -> bool:
    """当前曝光与参考曝光的相对差是否超过 :data:`DARK_EXPOSURE_WARN_RATIO`。"""
    a = float(current_ms)
    b = float(reference_ms)
    denom = max(abs(b), 1e-9)
    return abs(a - b) / denom > DARK_EXPOSURE_WARN_RATIO


def _current_dark(state: Any) -> DarkFrame | None:
    """取 ``session_state`` 里的暗场 (未标定时 ``None``)。"""
    value = state.get(DARK_STATE_KEY)
    return value if isinstance(value, DarkFrame) else None


def _current_threshold(state: Any, dark: DarkFrame) -> float:
    """取当前生效门限 (绝对灰度); 未设置时用 ``k × σ`` 默认值。"""
    raw = state.get(_THRESHOLD_WIDGET_KEY)
    if raw is None:
        return dark.default_threshold
    try:
        return max(float(raw), 0.0)
    except (TypeError, ValueError):
        return dark.default_threshold


def apply_exposure_ms(cam: BaseCamera, exposure_ms: float) -> float:
    """改曝光的安全入口; 委托 ``set_exposure_ms`` (返回生效值)。"""
    return cam.set_exposure_ms(float(exposure_ms))


def _render_live_frame(cam: BaseCamera) -> None:
    """抓最新一帧并按当前显示模式 ``st.image`` 显示 (fragment 的实质内容)。

    抓帧异常只提示修补办法, 不抛。单独拆出是为了离线测试可直用 ``_render_live_frame``
    驱动 stub, 而不触发真 ``@st.fragment`` 运行时。

    显示模式取自 ``session_state`` (由 :func:`_render_dark_panel` 写) 与暗场缓存:
    * ``原始`` / 未标定 → 与旧版一致, :func:`normalize_frame` 直接显示;
    * ``扣暗场 + 阈值`` / ``扣暗场(未阈值)`` → :func:`apply_threshold` 后再归一;
    * ``暗场图`` → 显示缓存的暗场帧本身。
    尺寸不符或无效输入只 warning 并回落到原始画面, 绝不让 fragment 崩。
    """
    dark = _current_dark(st.session_state)
    mode = str(st.session_state.get(_DISPLAY_MODE_WIDGET_KEY, DISPLAY_MODE_RAW))
    if dark is not None and mode == DISPLAY_MODE_DARK:
        st.image(
            normalize_frame(dark.frame), caption=f"暗场图 ({dark.n_frames} 帧中值)"
        )
        return
    try:
        frame = cam.get_numpy_image(1, skip_first=False)
    except Exception as exc:  # policy: 后端异常类型不可枚举
        logger.exception("实时抓帧失败")
        st.warning(
            f"实时抓帧失败: {exc!r} —— 请确认实验系统相机在侧栏「CCD参数设置」配置正确,"
            " 且句柄未被其他进程占用 (点「关闭/释放相机」后重试, 或换台机器再拉流)。"
        )
        return
    if dark is None or mode not in (
        DISPLAY_MODE_SUBTRACTED,
        DISPLAY_MODE_SUBTRACTED_RAW,
    ):
        st.image(normalize_frame(frame), caption="实时 CCD 画面")
        return
    threshold = _current_threshold(st.session_state, dark)
    raw = _as_gray(frame)
    if tuple(raw.shape) != dark.shape:
        st.warning(
            f"当前帧尺寸 {tuple(raw.shape)} 与暗场 {dark.shape} 不一致 —— 请重新标定暗场"
            " (尺寸/开窗变化后暗场失效), 暂按原始画面显示。"
        )
        st.image(normalize_frame(frame), caption="实时 CCD 画面")
        return
    try:
        eff = float(get_camera_exposure_ms(cam))
    except Exception:  # policy: 个别后端不暴露读回, 只在告警上失效
        eff = dark.exposure_ms
    if _exposure_mismatch(eff, dark.exposure_ms):
        st.warning(
            f"当前曝光 {eff:g} ms 与暗场标定曝光 {dark.exposure_ms:g} ms 相差超过"
            f" {DARK_EXPOSURE_WARN_RATIO:.0%} —— 扣暗场只作显示诊断, 定量请按标定曝光采集。"
        )
    processed, signal_frac = apply_threshold(
        frame, dark, threshold, subtract=mode == DISPLAY_MODE_SUBTRACTED
    )
    label = (
        f"扣暗场 + 阈值{threshold:g}"
        if mode == DISPLAY_MODE_SUBTRACTED
        else "扣暗场(未阈值)"
    )
    st.image(
        normalize_frame(processed), caption=f"{label} · 有效像素占比 {signal_frac:.2%}"
    )


@st.fragment(run_every=REFRESH_INTERVAL)
def _live_fragment(cam: BaseCamera) -> None:
    """自动刷新的直播 fragment: 每 ``REFRESH_INTERVAL`` 秒重跑抓一帧。"""
    _render_live_frame(cam)


def _mount_live_view(cam: BaseCamera) -> None:
    """挂载直播视图; 测试关掉 ``_FRAGMENT_ENABLED`` 时直接走实质渲染。"""
    if _FRAGMENT_ENABLED:
        _live_fragment(cam)
    else:
        _render_live_frame(cam)


def close_bench_camera() -> None:
    """父级 ``main()`` 在切 tab / 关页时调用, 释放当前缓存的相机句柄。"""
    release_camera_handle(st)


def render_ccd_live() -> None:
    """「实时 CCD 画面」tab 入口: 复用实验系统相机配置的连续抓帧直播。

    空态/错误一律点名具体操作 (侧栏「CCD参数设置」、开始时按钮、释放按钮),
    不出现无指引的一句话提示; 全程无 ``st.divider``, 无 ``type="primary"`` 按钮。
    """
    cam_type, cam_id = bench_camera()
    st.caption(f"实验系统相机: {cam_type} (id={cam_id}) —— 在侧栏「CCD参数设置」修改")

    running = bool(st.session_state.get(_RUNNING_KEY, False))

    if st.button("❚❚ 暂停" if running else "▶ 开始实时采集", key="ccd_live_toggle"):
        st.session_state[_RUNNING_KEY] = not running
        st.rerun()
        return

    # 未运行: 空态引导点名开始按钮; 有残留句柄才给释放入口。
    if not running:
        if cached_handle(st) is not None:
            if st.button("关闭/释放相机", key="ccd_live_release"):
                close_bench_camera()
                st.rerun()
                return
        st.info(
            "采集已暂停 —— 点上方「▶ 开始实时采集」开始连续抓帧;"
            " 实验系统相机来自侧栏「CCD参数设置」的「bench_camera」配置."
        )
        return

    # 运行中: 取/建句柄。失败则空态点名侧栏与释放入口。
    cam = ensure_camera_handle(st, cam_type, cam_id)
    if cam is None:
        st.warning(
            f"无法打开实验系统相机 {cam_type} (id={cam_id}) —— 请在侧栏「CCD参数设置」"
            "核对型号与 ID; 若句柄被其他进程占用, 先释放再点「▶ 开始实时采集」重试。"
        )
        return

    # 曝光控制: 读生效值占位, 改完走 set_exposure_ms, 再回读显示。
    eff = get_camera_exposure_ms(cam)
    lo, hi = get_camera_exposure_range(cam)
    exposure_val = st.number_input(
        "曝光 (ms)",
        value=eff,
        min_value=lo,
        max_value=hi,
        step=0.1,
        key="ccd_live_exposure",
    )
    if st.button("应用曝光", key="ccd_live_apply_exposure"):
        apply_exposure_ms(cam, exposure_val)
    st.caption(
        f"当前生效曝光: {get_camera_exposure_ms(cam):.4g} ms；可设范围 [{lo:g}, {hi:g}] ms"
    )

    if st.button("关闭/释放相机", key="ccd_live_release"):
        close_bench_camera()
        st.rerun()
        return

    _render_dark_panel(cam_type, cam_id)

    _mount_live_view(cam)


def _dark_state_caption(dark: DarkFrame | None) -> str:
    """暗场状态文案: 未标定 / 已标定 · N 帧 · 时间戳 · σ。"""
    if dark is None:
        return "暗场状态: 未标定 —— 盖住镜头后点「标定暗场」"
    return (
        f"暗场状态: 已标定 · {dark.n_frames} 帧 · {dark.timestamp} · "
        f"标定曝光 {dark.exposure_ms:g} ms · σ_median={dark.sigma_median:.3g} counts · "
        f"尺寸 {dark.shape}"
    )


def _load_persisted_dark(cam_type: str, cam_id: int) -> DarkFrame | None:
    """开页自动载入历史暗场; 相机键不符或文件缺失则 ``None`` (不猜不混用)。"""
    path = dark_frame_path(cam_type, cam_id)
    if not path.exists():
        return None
    dark = load_dark_frame(path)
    if dark is None:
        return None
    if (
        dark.shape == ()
        or (dark.cam_type and dark.cam_type != cam_type)
        or dark.cam_id != int(cam_id)
    ):
        return None
    return dark


def _render_dark_panel(cam_type: str, cam_id: int) -> None:
    """暗场标定 / 门限 / 显示模式的界区块 (折叠面板, 位于曝光区与画面之间)。

    标定结果写 ``session_state[DARK_STATE_KEY]`` 并落 ``data/debug/darkframe_*``;
    门限 slider 与显示模式 radio 的 ``session_state`` 值由 fragment 读取。面板只负责
    写状态, 画面渲染在 :func:`_render_live_frame`。
    首次出现且本轮无暗场时自动载入历史文件。
    """
    dark = _current_dark(st.session_state)
    if dark is None and not st.session_state.get(_DARK_PANEL_KEY):
        persisted = _load_persisted_dark(cam_type, cam_id)
        if persisted is not None:
            st.session_state[DARK_STATE_KEY] = persisted
            dark = persisted
    st.session_state[_DARK_PANEL_KEY] = True

    with st.container(border=True):
        mode = st.radio(
            "显示模式",
            list(DISPLAY_MODES),
            index=0,
            key=_DISPLAY_MODE_WIDGET_KEY,
            horizontal=True,
        )
        st.caption(_dark_state_caption(dark))
        if dark is not None:
            st.caption(
                "显示说明: 扣暗场后仅保留高于门限的像素, 低于门限置 0;"
                " 画面仍按 1% 分位去底 + 峰值归一到 0–255 便于观察,"
                " 有效像素占比显示在画面标题上 —— 占比越低说明被暗场/门限扣掉得越多。"
            )

        c1, c2, c3 = st.columns([1, 1, 1])
        n_frames = int(
            c1.number_input(
                "标定帧数",
                value=DARK_DEFAULT_FRAMES,
                min_value=2,
                max_value=256,
                step=1,
                key="ccd_live_dark_frames",
            )
        )
        if c2.button("标定暗场", key="ccd_live_dark_calibrate"):
            cam = cached_handle(st)
            if cam is None:
                st.warning(
                    "相机句柄未就绪 —— 先点「▶ 开始实时采集」让相机打开, 再标定暗场。"
                )
            else:
                progress = st.progress(
                    0.0, text=f"标定中 {n_frames} 帧, 剩余 {n_frames}"
                )
                try:
                    new_dark = acquire_dark_frame(
                        cam,
                        n_frames,
                        cam_type=cam_type,
                        cam_id=cam_id,
                        progress=lambda i, n: progress.progress(
                            i / n, text=f"标定中 剩余 {n - i}" if i < n else "已采集"
                        ),
                    )
                except Exception as exc:  # policy: 抓帧后端异常不可枚举
                    logger.exception("暗场标定失败")
                    st.warning(f"暗场标定失败: {exc!r} —— 检查相机句柄占用后重试。")
                else:
                    save_dark_frame(new_dark, dark_frame_path(cam_type, cam_id))
                    st.session_state[DARK_STATE_KEY] = new_dark
                    # 门限按新 σ 重算默认值, 旧 slider 值不得沿用。
                    st.session_state.pop(_THRESHOLD_WIDGET_KEY, None)
                    st.success(
                        f"暗场标定完成: {new_dark.n_frames} 帧, 已保存到 "
                        f"{dark_frame_path(cam_type, cam_id)}"
                    )
                    st.rerun()
        if c3.button("载入已存暗场", key="ccd_live_dark_load"):
            persisted = _load_persisted_dark(cam_type, cam_id)
            if persisted is None:
                st.warning(
                    f"{dark_frame_path(cam_type, cam_id)} 缺失或与当前相机不符 —— 请重新标定。"
                )
            else:
                st.session_state[DARK_STATE_KEY] = persisted
                st.session_state.pop(_THRESHOLD_WIDGET_KEY, None)
                st.success(
                    f"已载入暗场: {persisted.n_frames} 帧 · {persisted.timestamp}"
                )
                st.rerun()

        # 门限只在该面板内配置; slider 就是 fragment 读取的键, 标注「等效灰度值」。
        if dark is not None:
            if _THRESHOLD_WIDGET_KEY not in st.session_state:
                st.session_state[_THRESHOLD_WIDGET_KEY] = int(
                    round(dark.default_threshold)
                )
            st.slider(
                "固定噪声门限 (等效灰度值, 低于它置 0)",
                min_value=0,
                max_value=max(1, int(round(dark.default_threshold * 4)) + 10),
                step=1,
                key=_THRESHOLD_WIDGET_KEY,
            )
            threshold = _current_threshold(st.session_state, dark)
            k_equiv = threshold / dark.sigma_median if dark.sigma_median > 0 else 0.0
            st.caption(
                f"等效门限: {threshold:.4g} counts (≈ {k_equiv:.2f}σ) ·"
                f" 标定默认 k={DARK_DEFAULT_K:g} → {dark.default_threshold:.4g} counts"
                + (
                    ""
                    if mode == DISPLAY_MODE_SUBTRACTED
                    else " · 门限只对「扣暗场 + 阈值」生效"
                )
            )
        else:
            st.caption("未标定暗场时无法给出默认门限 —— 先点「标定暗场」。")
