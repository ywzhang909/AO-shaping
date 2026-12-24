"""通道加权离线单测：权重校验、原灰度回退、自动选择与持久化。

全部使用合成帧，不打开任何相机或硬件。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ao_shaping.gui.mosquito_tracker.channels import (
    AUTO_MIN_CNR_GAIN,
    ChannelWeightConfig,
    DEFAULT_CHANNEL_CONFIG,
    GRAY_WEIGHTS_BGR,
    apply_channel_weights_uint8,
    default_channel_config_path,
    effective_source_weights,
    frame_channel_layout,
    load_channel_config,
    normalize_channel_weights,
    save_channel_config,
    select_auto_channel_weights,
    weight_config_label,
)


def _color_frames(*, red_target: bool) -> list[np.ndarray]:
    """合成 12 帧彩色序列：背景暗灰，目标在指定区域按帧出现/消失。"""
    rng = np.random.default_rng(7)
    base = np.full((48, 64, 3), 24, dtype=np.uint8)
    frames: list[np.ndarray] = []
    for i in range(12):
        frame = base.copy()
        if i % 2 == 1:
            x = 20 + (i // 2) % 3 * 4
            if red_target:
                frame[16:32, x : x + 10, 2] = 220
            else:
                # 三通道等量抬升：只有亮度，没有色度差异。
                frame[16:32, x : x + 10, :] = 150
        noise = rng.normal(0.0, 1.0, size=frame.shape).astype(np.float32)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        frames.append(frame)
    return frames


def test_normalize_channel_weights_accepts_valid_and_rejects_invalid() -> None:
    assert normalize_channel_weights((1.0, 1.0, 2.0)) == (0.25, 0.25, 0.5)
    assert normalize_channel_weights((0.0, 0.0, 1.0)) == (0.0, 0.0, 1.0)
    assert normalize_channel_weights((0.0, 0.0, 0.0)) is None
    assert normalize_channel_weights((1.0, -0.1, 0.1)) is None
    assert normalize_channel_weights((float("nan"), 0.5, 0.5)) is None
    assert normalize_channel_weights((0.5, 0.5)) is None
    assert normalize_channel_weights(("a", 0.5, 0.5)) is None


def test_apply_weights_falls_back_to_none_for_gray_and_invalid() -> None:
    color = np.zeros((8, 8, 3), dtype=np.uint8)
    color[..., 2] = 200
    assert apply_channel_weights_uint8(color, None) is None
    assert apply_channel_weights_uint8(color, (0.0, 0.0, 0.0)) is None
    assert apply_channel_weights_uint8(color, (1.0, -1.0, 1.0)) is None
    gray = np.full((8, 8), 100, dtype=np.uint8)
    assert apply_channel_weights_uint8(gray, (0.3, 0.3, 0.4)) is None


def test_apply_weights_bgr_order_and_gray_equivalence() -> None:
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[..., 0] = 10
    bgr[..., 1] = 90
    bgr[..., 2] = 200
    # 权重按 B,G,R 顺序：选第二通道应得到绿色 90。
    out = apply_channel_weights_uint8(bgr, (0.0, 1.0, 0.0))
    assert out is not None
    assert np.all(out == 90)
    selected_r = apply_channel_weights_uint8(bgr, (0.0, 0.0, 1.0))
    assert selected_r is not None and np.all(selected_r == 200)
    # 用 BT.601 权重加权结果应与 OpenCV BGR2GRAY 相差不超过 1 个灰度级。
    reference = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    weighted = apply_channel_weights_uint8(bgr, GRAY_WEIGHTS_BGR)
    assert weighted is not None
    assert np.max(np.abs(weighted.astype(int) - reference.astype(int))) <= 1


def test_frame_channel_layout_reports_order() -> None:
    assert frame_channel_layout(np.zeros((4, 4, 3), dtype=np.uint8)) == (3, "BGR")
    assert frame_channel_layout(np.zeros((4, 4, 4), dtype=np.uint8)) == (4, "BGRA")
    assert frame_channel_layout(np.zeros((4, 4), dtype=np.uint8)) == (1, "gray")
    assert frame_channel_layout(np.zeros((4, 4, 1), dtype=np.uint8)) == (1, "gray")


def test_select_auto_prefers_red_channel_on_red_target() -> None:
    frames = _color_frames(red_target=True)
    selection = select_auto_channel_weights(frames)
    assert selection.reason == "selected"
    assert selection.weights_bgr is not None
    # 红色目标的权重应明显偏向 R（BGR 第三位）。
    assert selection.weights_bgr[2] > selection.weights_bgr[0]
    assert selection.cnr_selected is not None and selection.cnr_gray is not None
    assert selection.cnr_selected >= selection.cnr_gray * (1.0 + AUTO_MIN_CNR_GAIN)


def test_select_auto_keeps_neutral_weights_when_no_chroma_difference() -> None:
    frames = _color_frames(red_target=False)
    selection = select_auto_channel_weights(frames)
    # 三通道无色彩差异：要么保留原灰度，要么选出的权重三通道近似等权，
    # 不得偏袒某一颜色通道。
    if selection.weights_bgr is not None:
        spread = max(selection.weights_bgr) - min(selection.weights_bgr)
        assert spread < 0.05
    else:
        assert selection.selected == "gray"
        assert selection.reason in {"keep_gray", "gain_below_threshold"}


def test_select_auto_falls_back_on_static_color_scene() -> None:
    static = np.full((32, 32, 3), 50, dtype=np.uint8)
    frames = [static.copy() for _ in range(8)]
    selection = select_auto_channel_weights(frames)
    assert selection.weights_bgr is None
    assert selection.reason == "no_moving_target"


def test_select_auto_falls_back_without_enough_color_frames() -> None:
    gray = [np.zeros((32, 32), dtype=np.uint8) for _ in range(6)]
    selection = select_auto_channel_weights(gray)
    assert selection.weights_bgr is None
    assert selection.reason == "no_color_frames"
    too_few = _color_frames(red_target=True)[:2]
    selection = select_auto_channel_weights(too_few)
    assert selection.weights_bgr is None
    assert selection.reason == "no_color_frames"


def test_channel_config_roundtrip_and_persistence(tmp_path: Path, monkeypatch) -> None:
    cfg = ChannelWeightConfig(mode="manual", weights=(1.0, 2.0, 1.0))
    path = save_channel_config(cfg, tmp_path / "channel_weights.json")
    loaded = load_channel_config(path)
    assert loaded.mode == "manual"
    assert loaded.weights == (0.25, 0.5, 0.25)
    assert weight_config_label(loaded.weights) == "B0.25/G0.50/R0.25"

    corrupt = tmp_path / "broken.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert load_channel_config(corrupt) == DEFAULT_CHANNEL_CONFIG

    missing = load_channel_config(tmp_path / "absent.json")
    assert missing == DEFAULT_CHANNEL_CONFIG

    monkeypatch.setenv("MOSQUITO_TRACKER_CONFIG_DIR", str(tmp_path / "cfg"))
    assert default_channel_config_path() == tmp_path / "cfg" / "channel_weights.json"


def test_effective_source_weights_modes() -> None:
    assert effective_source_weights(ChannelWeightConfig("gray")) == (None, None, False)
    assert effective_source_weights(ChannelWeightConfig("auto")) == (None, None, True)
    weights, reason, pending = effective_source_weights(
        ChannelWeightConfig("manual", (0.0, 0.5, 0.5))
    )
    assert weights == (0.0, 0.5, 0.5) and reason is None and pending is False
    weights, reason, pending = effective_source_weights(
        ChannelWeightConfig("manual", (0.0, 0.0, 0.0))
    )
    assert weights is None and reason == "invalid_weights" and pending is False
