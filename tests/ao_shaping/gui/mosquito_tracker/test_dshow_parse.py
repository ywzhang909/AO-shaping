"""ffmpeg DirectShow 输出解析（纯文本，无硬件）。"""
from __future__ import annotations

from ao_shaping.gui.mosquito_tracker.sources import (
    _pnp_short_id,
    best_dshow_mode,
    parse_dshow_devices,
    parse_dshow_modes,
)

DEVICES = r'''[in#0 @ 0000020c] "FHD Webcam" (video)
[in#0 @ 0000020c]   Alternative name "@device_pnp_\\?\usb#vid_0408&pid_50d1&mi_00#6&4826c9b&0&0000#{65e8}\global"
[in#0 @ 0000020c] "icspring camera" (video)
[in#0 @ 0000020c]   Alternative name "@device_pnp_\\?\usb#vid_2993&pid_0858&mi_00#6&6113955&0&0000#{65e8}\global"
[in#0 @ 0000020c] "麦克风 (Realtek(R) Audio)" (audio)
[in#0 @ 0000020c]   Alternative name "@device_cm_{33D9}\wave_{67F2}"
Error opening input file dummy.
'''

MODES = '''[in#0 @ 1]   pixel_format=yuyv422  min s=640x480 fps=30 max s=640x480 fps=30
[in#0 @ 1]   pixel_format=yuyv422  min s=1920x1080 fps=5 max s=1920x1080 fps=5
[in#0 @ 1]   pixel_format=nv12  min s=1920x1080 fps=30 max s=1920x1080 fps=30
[in#0 @ 1]   vcodec=mjpeg  min s=608x1024 fps=30 max s=608x1024 fps=30 (pc, bt709, center)
'''


def test_parse_devices_keeps_order_and_skips_audio() -> None:
    devs = parse_dshow_devices(DEVICES)
    assert [d[0] for d in devs] == ["FHD Webcam", "icspring camera"]
    assert "vid_2993" in devs[1][1]


def test_parse_devices_empty_text() -> None:
    assert parse_dshow_devices("") == []


def test_pnp_short_id_drops_interface() -> None:
    path = parse_dshow_devices(DEVICES)[0][1]
    assert _pnp_short_id(path) == "VID_0408&PID_50D1 #6&4826c9b&0&0000"


def test_modes_and_best_picks_largest_then_fastest() -> None:
    modes = parse_dshow_modes(MODES)
    assert (608, 1024, "mjpeg", 30.0) in modes
    assert best_dshow_mode(modes) == (1920, 1080, "nv12", 30.0)
    assert best_dshow_mode([]) is None


def test_video_modes_dedup_sorted_by_area(monkeypatch) -> None:
    from ao_shaping.gui.mosquito_tracker import sources

    monkeypatch.setattr(sources, "_run_ffmpeg_dshow", lambda args: MODES)
    assert sources.dshow_video_modes("cam") == [(1920, 1080), (608, 1024), (640, 480)]
