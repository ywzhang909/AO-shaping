"""``ccd_live`` 的离线单元测试。

全部离线 —— 永不打开真相机, ``create_camera`` 与相机方法一律用假替身。真实
``@st.fragment(run_every=...)`` 需要 streamlit 运行时, 测试通过把模块的 ``st`` 换成
最小记录替身驱动纯/离线逻辑; 直播实质内容经 :func:`_render_live_frame` 直接跑。

另用 AST 钉死两条渲染纪律 (scope 仅本文件):
* 源码无 ``st.divider()``;
* 源码无 ``type="primary"``。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from ao_shaping.gui.slm import ccd_live as gui

SOURCE = Path(gui.__file__)


# ---------------------------------------------------------------------------
# streamlit 最小记录替身 (stub)
# ---------------------------------------------------------------------------


class _St:
    """只记录 ``session_state`` / info / warning / caption / image / button 的最小替身。

    省略 ``st.fragment`` 装饰器的实装由测试在驱动前以 no-op 关闭
    (``gui._FRAGMENT_ENABLED = False``), 避免触碰 streamlit 运行时。
    """

    def __init__(self, session_state: dict[str, Any] | None = None) -> None:
        self.session_state = session_state or {}
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.captions: list[str] = []
        self.images: list[np.ndarray] = []
        self.button_labels: list[str] = []
        self.button_values = {"ccd_live_toggle": False, "ccd_live_release": False}
        self.number_input_values: dict[str, float] = {}
        self.slider_values: dict[str, int] = {}
        self.image_captions: list[str] = []
        self.radio_labels: list[tuple[str, tuple[str, ...]]] = []
        self.slider_labels: list[str] = []
        self.column_specs: list[Any] = []
        self.progress_calls: list[tuple[float, str]] = []
        self.successes: list[str] = []
        self._rerun_count = 0

    def set_page_config(self, **kwargs: Any) -> None:
        return None

    def caption(self, body: str, **kwargs: Any) -> None:
        self.captions.append(str(body))

    def info(self, body: str, **kwargs: Any) -> None:
        self.infos.append(str(body))

    def warning(self, body: str, **kwargs: Any) -> None:
        self.warnings.append(str(body))

    def image(self, image: np.ndarray, **kwargs: Any) -> None:
        self.images.append(np.asarray(image))
        self.image_captions.append(str(kwargs.get("caption", "")))

    def button(self, label: str, **kwargs: Any) -> bool:
        self.button_labels.append(str(label))
        return bool(self.button_values.get(kwargs.get("key", ""), False))

    def number_input(
        self,
        label: str,
        value: float,
        min_value: float,
        max_value: float,
        **kwargs: Any,
    ) -> float:
        return float(self.number_input_values.get(kwargs.get("key", ""), value))

    def radio(
        self, label: str, options: list[str], index: int = 0, **kwargs: Any
    ) -> str:
        key = kwargs.get("key", "")
        self.radio_labels.append((str(label), tuple(options)))
        if key in self.session_state:
            return str(self.session_state[key])
        chosen = options[index]
        if key:
            self.session_state[key] = chosen
        return str(chosen)

    def slider(
        self,
        label: str,
        min_value: int,
        max_value: int,
        step: int = 1,
        **kwargs: Any,
    ) -> int:
        key = kwargs.get("key", "")
        self.slider_labels.append(str(label))
        if key in self.slider_values:
            value = int(self.slider_values[key])
            self.session_state[key] = value
            return value
        value = int(self.session_state.get(key, min_value))
        if key:
            self.session_state[key] = value
        return value

    def columns(self, spec: Any) -> list[Any]:
        self.column_specs.append(spec)
        return [self for _ in range(len(spec))]

    def container(self, **kwargs: Any) -> Any:
        return _Ctx(self)

    def progress(self, value: float, text: str = "") -> Any:
        self.progress_calls.append((float(value), str(text)))
        return _Ctx(self)

    def success(self, body: str, **kwargs: Any) -> None:
        self.successes.append(str(body))

    def rerun(self) -> None:
        self._rerun_count += 1


class _Ctx:
    """``with`` 上下文替身: 把容器/进度条代理回记录器。"""

    def __init__(self, recorder: _St) -> None:
        self._recorder = recorder

    def __enter__(self) -> _St:
        return self._recorder

    def __exit__(self, *exc: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._recorder, name)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> _St:
    recorder = _St()
    # 关掉真 fragment 装饰器: 测试直接跑实质渲染逻辑。
    monkeypatch.setattr(gui, "_FRAGMENT_ENABLED", False)
    monkeypatch.setattr(gui, "st", recorder)
    return recorder


@pytest.fixture
def fake_camera() -> Any:
    """一台假相机: open/close/stop_stream/set_exposure_ms/get_numpy_image 可记录。"""

    class _Fake:
        opened = False
        closed = False
        stopped = False
        exposure = 5.0
        frames = [np.arange(100, dtype=np.float64).reshape(10, 10)]
        set_exposures: list[float] = []

        def open(self) -> None:
            self.opened = True

        def close(self) -> None:
            self.closed = True

        def stop_stream(self) -> None:
            self.stopped = True

        def get_exposure_time_ms(self) -> float:
            return self.exposure

        def set_exposure_ms(self, ms: float) -> float:
            self.set_exposures.append(float(ms))
            self.exposure = float(ms)
            return self.exposure

        def get_numpy_image(
            self, n_sample: int = 1, skip_first: bool = True
        ) -> np.ndarray:
            return self.frames[0].copy()

    return _Fake()


def _tree() -> ast.Module:
    return ast.parse(SOURCE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 缓存键
# ---------------------------------------------------------------------------


def test_cache_key_encodes_type_and_id() -> None:
    assert gui.cache_key_for("daheng", 0) != gui.cache_key_for("miicam", 0)
    assert gui.cache_key_for("daheng", 0) != gui.cache_key_for("daheng", 1)
    assert gui.cache_key_for("daheng", 1) == gui.cache_key_for("daheng", 1)


# ---------------------------------------------------------------------------
# 句柄生命周期
# ---------------------------------------------------------------------------


def test_first_call_fabricates_and_opens_camera(
    stub: _St, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[tuple] = []
    fake = type(
        "Cam",
        (),
        {
            "opened": False,
            "closed": False,
            "open": lambda self: setattr(self, "opened", True),
            "close": lambda self: setattr(self, "closed", True),
        },
    )()

    def _create(cam_type: str, cam_id: int, exposure_time_ms: float = 5.0) -> Any:
        created.append((cam_type, cam_id, exposure_time_ms))
        return fake

    monkeypatch.setattr(gui, "create_camera", _create)
    cam = gui.ensure_camera_handle(stub, "daheng", 0)
    assert cam is fake
    assert created == [("daheng", 0, gui.BENCH_DEFAULT_EXPOSURE_MS)]
    assert fake.opened is True


def test_handle_rebuilt_when_key_changes(
    stub: _St, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = [
        type(
            "C",
            (),
            {
                "opened": False,
                "closed": False,
                "open": lambda self: setattr(self, "opened", True),
                "close": lambda self: setattr(self, "closed", True),
            },
        )()
        for _ in range(2)
    ]

    def _create(cam_type: str, cam_id: int, exposure_time_ms: float = 5.0) -> Any:
        assert cam_type in ("daheng", "miicam")
        return fakes[0 if cam_type == "daheng" else 1]

    monkeypatch.setattr(gui, "create_camera", _create)
    first = gui.ensure_camera_handle(stub, "daheng", 0)
    second = gui.ensure_camera_handle(stub, "daheng", 0)  # 同键, 复用
    assert first is second

    rebuilt = gui.ensure_camera_handle(stub, "miicam", 0)  # 换键, 重建
    assert rebuilt is not second
    assert rebuilt is fakes[1]
    assert fakes[0].closed is True


def test_close_button_clears_handle_and_closes(
    stub: _St, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = type(
        "C",
        (),
        {
            "opened": False,
            "closed": False,
            "stopped": False,
            "open": lambda self: setattr(self, "opened", True),
            "close": lambda self: setattr(self, "closed", True),
            "stop_stream": lambda self: setattr(self, "stopped", True),
        },
    )()

    def _create(cam_type: str, cam_id: int, exposure_time_ms: float = 5.0) -> Any:
        return fake

    monkeypatch.setattr(gui, "create_camera", _create)
    gui.ensure_camera_handle(stub, "daheng", 0)
    gui.release_camera_handle(stub)
    assert fake.closed is True
    assert fake.stopped is True
    assert gui.cached_handle(stub) is None


def test_open_failure_returns_none_and_clears_cache(
    stub: _St, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = {"v": False}

    class _Broken:
        def open(self) -> None:
            raise RuntimeError("device busy")

        def close(self) -> None:
            closed["v"] = True

    def _create(cam_type: str, cam_id: int, exposure_time_ms: float = 5.0) -> Any:
        return _Broken()

    monkeypatch.setattr(gui, "create_camera", _create)
    assert gui.ensure_camera_handle(stub, "daheng", 0) is None
    assert closed["v"] is True
    assert gui.cached_handle(stub) is None


# ---------------------------------------------------------------------------
# 无相机时的空态: 不崩 + 点名修补办法
# ---------------------------------------------------------------------------


def test_render_without_camera_shows_info_naming_action(
    stub: _St, monkeypatch: pytest.MonkeyPatch
) -> None:
    # bench_camera 返回默认 (daheng, 0), 但 create 失败 → running 下的空态 warning。
    def _create(cam_type: str, cam_id: int, exposure_time_ms: float = 5.0) -> Any:
        raise ImportError("no SDK")

    stub.session_state["ccd_live_running"] = True
    monkeypatch.setattr(gui, "create_camera", _create)
    monkeypatch.setattr(gui, "bench_camera", lambda: ("daheng", 0))  # type: ignore[assignment]

    gui.render_ccd_live()  # 不应抛
    assert stub.warnings, "空态必须以 warning 点名修补办法"
    assert "「CCD参数设置」" in stub.warnings[0]
    assert "开始实时采集" in stub.warnings[0]


def test_paused_state_shows_info_with_start_button(stub: _St) -> None:
    stub.session_state["ccd_live_running"] = False
    gui.render_ccd_live()
    assert stub.infos, "暂停空态必须有指引"
    assert "开始实时采集" in stub.infos[0]


# ---------------------------------------------------------------------------
# 帧归一化
# ---------------------------------------------------------------------------


def test_normalize_frame_maps_float_counts_to_uint8() -> None:
    raw = (500.0 + np.linspace(0.0, 255.0, 9 * 9)).reshape(9, 9)
    out = gui.normalize_frame(raw)
    assert out.dtype == np.uint8
    assert out.shape == raw.shape
    assert out.min() >= 0
    assert out.max() <= 255


def test_normalize_frame_3d_first_channel_and_empty() -> None:
    rgb = np.zeros((4, 5, 3), dtype=np.float64)
    rgb[..., 0] = 100.0
    out = gui.normalize_frame(rgb)
    assert out.shape == (4, 5)
    assert out.dtype == np.uint8
    empty = gui.normalize_frame(np.zeros((0, 0), dtype=np.float64))
    assert empty.dtype == np.uint8


# ---------------------------------------------------------------------------
# 曝光控制: 按钮路径调用 setter, 显示生效值
# ---------------------------------------------------------------------------


def test_apply_exposure_calls_fake_setter(stub: _St, fake_camera: Any) -> None:
    returned = gui.apply_exposure_ms(fake_camera, 7.5)
    assert fake_camera.set_exposures == [7.5]
    assert returned == 7.5
    assert fake_camera.exposure == 7.5


def test_run_exposure_display_uses_effective_readback(
    stub: _St, fake_camera: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub.session_state["ccd_live_running"] = True
    stub.session_state["ccd_live_cam"] = fake_camera
    stub.session_state["ccd_live_cache_key"] = gui.cache_key_for("daheng", 0)
    monkeypatch.setattr(gui, "bench_camera", lambda: ("daheng", 0))  # type: ignore[assignment]

    gui.render_ccd_live()
    # caption 里带生效曝光 (5.0) 与范围。
    joined = " ".join(stub.captions)
    assert "5" in joined
    assert "ms" in joined


# ---------------------------------------------------------------------------
# 暗场标定 / 扣暗场 + 固定噪声阈值
# ---------------------------------------------------------------------------


def _synthetic_dark(
    value: float = 100.0,
    sigma: float = 2.0,
    shape: tuple[int, int] = (10, 10),
    *,
    exposure_ms: float = 5.0,
) -> gui.DarkFrame:
    return gui.DarkFrame(
        frame=np.full(shape, value, dtype=np.uint16),
        sigma=np.full(shape, sigma, dtype=np.float64),
        n_frames=8,
        exposure_ms=exposure_ms,
        mean=value,
        sigma_median=sigma,
        timestamp="2026-12-18T00:00:00+00:00",
        cam_type="daheng",
        cam_id=0,
    )


class _DarkCam:
    """按预设帧序列出帧的假相机 (末帧重复), 供暗场采集测试。"""

    def __init__(self, frames: list[np.ndarray], exposure: float = 5.0) -> None:
        self.frames = frames
        self.exposure = exposure
        self.i = 0
        self.calls = 0

    def get_exposure_time_ms(self) -> float:
        return self.exposure

    def get_numpy_image(self, n_sample: int = 1, skip_first: bool = True) -> np.ndarray:
        frame = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        self.calls += 1
        return frame.copy()


def test_acquire_dark_frame_median_and_sigma() -> None:
    a = np.full((4, 4), 100.0)
    b = np.full((4, 4), 110.0)
    cam = _DarkCam([a, b, a])
    seen: list[tuple[int, int]] = []
    dark = gui.acquire_dark_frame(
        cam, 3, cam_type="daheng", cam_id=0, progress=lambda i, n: seen.append((i, n))
    )
    assert cam.calls == 3
    assert dark.shape == (4, 4)
    assert dark.n_frames == 3
    assert np.all(dark.frame == 100)  # 中值帧
    assert dark.exposure_ms == pytest.approx(5.0)
    # 逐像素帧间标准差: [100,110,100] → sd = 5.7735...
    assert dark.sigma_median == pytest.approx(float(np.std([100, 110, 100], ddof=1)))
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert dark.default_threshold == pytest.approx(
        gui.DARK_DEFAULT_K * dark.sigma_median
    )


def test_acquire_dark_frame_rejects_shape_change() -> None:
    cam = _DarkCam([np.zeros((4, 4)), np.zeros((5, 5))])
    with pytest.raises(ValueError, match="尺寸变化"):
        gui.acquire_dark_frame(cam, 2)
    with pytest.raises(ValueError):
        gui.acquire_dark_frame(cam, 1)


def test_apply_threshold_zeroes_below_and_keeps_above() -> None:
    dark = _synthetic_dark(value=100.0, sigma=2.0)
    frame = np.full((10, 10), 100.0)
    frame[0, :5] = 150.0  # 高于暗场 50
    frame[1, :5] = 109.0  # 只高 9, 低于门限 20
    out, frac = gui.apply_threshold(frame, dark, threshold=20.0)
    assert out[0, :5].tolist() == [30.0] * 5  # 扣暗场并逐像素减门限后保留
    assert out[1, :5].tolist() == [0.0] * 5
    assert out[5:].max() == 0.0
    assert frac == pytest.approx(5 / 100)
    # 未阈值模式 (threshold=0) 只扣暗场, 150 与 109 两档都保留原值
    raw, raw_frac = gui.apply_threshold(frame, dark, threshold=0.0, subtract=True)
    assert raw[1, 0] == pytest.approx(9.0)
    assert raw[0, 0] == pytest.approx(50.0)
    assert raw_frac == pytest.approx(10 / 100)


def test_apply_threshold_rejects_size_mismatch() -> None:
    dark = _synthetic_dark(shape=(10, 10))
    with pytest.raises(ValueError, match="不一致"):
        gui.apply_threshold(np.zeros((8, 8)), dark, threshold=5.0)


def test_save_and_load_dark_frame_roundtrip(tmp_path: Path) -> None:
    dark = _synthetic_dark()
    path = tmp_path / "dark_frame.npz"
    gui.save_dark_frame(dark, path)
    assert path.exists()
    assert (tmp_path / "dark_frame_meta.json").exists()
    back = gui.load_dark_frame(path)
    assert back is not None
    assert np.array_equal(back.frame, dark.frame)
    assert back.sigma_median == pytest.approx(dark.sigma_median)
    assert back.n_frames == dark.n_frames
    assert back.timestamp == dark.timestamp
    assert back.cam_type == "daheng"
    assert gui.load_dark_frame(tmp_path / "missing.npz") is None


def test_dark_frame_path_follows_data_debug_convention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parts_seen: list[tuple[str, ...]] = []

    def _fake_subdir(*parts: str) -> Path:
        parts_seen.append(parts)
        return Path("X").joinpath(*parts)

    monkeypatch.setattr(gui.paths, "data_subdir", _fake_subdir)
    path = gui.dark_frame_path("daheng", 0)
    assert parts_seen and parts_seen[0][0] == "debug"
    assert parts_seen[0][1].startswith("darkframe_beamquality_daheng_0_")
    assert path.name == "dark_frame.npz"


def test_render_subtracted_mode_applies_threshold(stub: _St, fake_camera: Any) -> None:
    dark = _synthetic_dark(value=0.0, sigma=1.0)
    stub.session_state[gui.DARK_STATE_KEY] = dark
    stub.session_state[gui._DISPLAY_MODE_WIDGET_KEY] = gui.DISPLAY_MODE_SUBTRACTED
    stub.session_state[gui._THRESHOLD_WIDGET_KEY] = 50
    fake_camera.frames = [np.full((10, 10), 10.0)]
    gui._render_live_frame(fake_camera)
    assert stub.images, "扣暗场模式必须出图"
    out = stub.images[-1]
    # 10 - 0 - 50 < 0 → 全 0, 归一后整幅为 0
    assert out.max() == 0
    assert "阈值" in stub.image_captions[-1]
    # 阈值高到截断全部 → 有效像素占比 0%
    assert "0.00%" in stub.image_captions[-1]


def test_render_raw_mode_ignores_dark(stub: _St, fake_camera: Any) -> None:
    stub.session_state[gui.DARK_STATE_KEY] = _synthetic_dark(value=0.0, sigma=1.0)
    stub.session_state[gui._DISPLAY_MODE_WIDGET_KEY] = gui.DISPLAY_MODE_RAW
    gui._render_live_frame(fake_camera)
    assert stub.image_captions[-1] == "实时 CCD 画面"
    assert not stub.warnings


def test_render_dark_mode_shows_stored_dark(stub: _St, fake_camera: Any) -> None:
    dark = _synthetic_dark(value=42.0, sigma=1.0)
    stub.session_state[gui.DARK_STATE_KEY] = dark
    stub.session_state[gui._DISPLAY_MODE_WIDGET_KEY] = gui.DISPLAY_MODE_DARK
    gui._render_live_frame(fake_camera)
    assert "暗场图" in stub.image_captions[-1]


def test_render_subtracted_warns_on_size_mismatch(stub: _St, fake_camera: Any) -> None:
    stub.session_state[gui.DARK_STATE_KEY] = _synthetic_dark(shape=(8, 8))
    stub.session_state[gui._DISPLAY_MODE_WIDGET_KEY] = gui.DISPLAY_MODE_SUBTRACTED
    stub.session_state[gui._THRESHOLD_WIDGET_KEY] = 5
    gui._render_live_frame(fake_camera)  # 帧 10x10, 暗场 8x8
    assert stub.warnings and "重新标定" in stub.warnings[-1]
    assert stub.image_captions[-1] == "实时 CCD 画面"  # 回落原始


def test_render_subtracted_warns_on_exposure_mismatch(
    stub: _St, fake_camera: Any
) -> None:
    stub.session_state[gui.DARK_STATE_KEY] = _synthetic_dark(value=0.0, exposure_ms=1.0)
    stub.session_state[gui._DISPLAY_MODE_WIDGET_KEY] = gui.DISPLAY_MODE_SUBTRACTED
    stub.session_state[gui._THRESHOLD_WIDGET_KEY] = 0
    fake_camera.exposure = 5.0
    fake_camera.frames = [np.full((10, 10), 200.0)]
    gui._render_live_frame(fake_camera)
    assert any("曝光" in w for w in stub.warnings)
    assert stub.images


def test_panel_calibrates_and_persists(
    stub: _St, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dark = _synthetic_dark()
    target = tmp_path / "dark_frame.npz"
    monkeypatch.setattr(gui, "dark_frame_path", lambda *_a, **_k: target)
    monkeypatch.setattr(
        gui, "cached_handle", lambda _st: _DarkCam([np.zeros((10, 10))])
    )
    stub.button_values["ccd_live_dark_calibrate"] = True
    gui._render_dark_panel("daheng", 0)
    saved = gui.load_dark_frame(target)
    assert saved is not None and saved.n_frames == gui.DARK_DEFAULT_FRAMES
    assert stub.successes and "已保存" in stub.successes[-1]
    assert isinstance(stub.session_state[gui.DARK_STATE_KEY], gui.DarkFrame)
    assert stub.progress_calls, "标定期间必须显示进度"
    _ = dark


def test_panel_without_handle_warns(stub: _St, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gui, "cached_handle", lambda _st: None)
    monkeypatch.setattr(
        gui, "dark_frame_path", lambda *_a, **_k: Path("nope/missing.npz")
    )
    stub.button_values["ccd_live_dark_calibrate"] = True
    gui._render_dark_panel("daheng", 0)
    assert stub.warnings and "开始实时采集" in stub.warnings[-1]


def test_panel_reports_uncalibrated_state(
    stub: _St, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gui, "dark_frame_path", lambda *_a, **_k: Path("nope/missing.npz")
    )
    gui._render_dark_panel("daheng", 0)
    joined = " ".join(stub.captions)
    assert "未标定" in joined
    assert stub.radio_labels and stub.radio_labels[0][1][0] == gui.DISPLAY_MODE_RAW
    assert not stub.slider_labels, "未标定不应出现门限 slider"


# ---------------------------------------------------------------------------
# 渲染纪律 (AST, scope 本文件)
# ---------------------------------------------------------------------------


def test_no_divider_in_source() -> None:
    assert not any(
        isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "divider"
        for n in ast.walk(_tree())
    )


def test_no_primary_button_in_source() -> None:
    assert not any(
        isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "button"
        and any(
            isinstance(k, ast.keyword)
            and k.arg == "type"
            and isinstance(k.value, ast.Constant)
            and k.value.value == "primary"
            for k in n.keywords
        )
        for n in ast.walk(_tree())
    )
