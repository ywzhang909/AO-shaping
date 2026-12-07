"""兼容转发: 通用视频控件与图像处理已迁至 :mod:`ao_shaping.gui.common`。

保留旧导入路径 ``ao_shaping.gui.ccd.beam_quality.video_widget`` 的历史名字
(``VideoWidget`` / ``to_uint8`` / ``grayscale`` / ``equalize_global`` /
``equalize_clahe`` / ``CROSSHAIR_ARM_PX``), 新代码请直接导入:

* :mod:`ao_shaping.gui.common.video_widget` — :class:`VideoWidget`
* :mod:`ao_shaping.gui.common.video_processing` — 纯 numpy 图像管线
"""

from __future__ import annotations

from ao_shaping.gui.common.video_processing import (
    equalize_clahe,
    equalize_global,
    grayscale,
    to_uint8,
)
from ao_shaping.gui.common.video_widget import CROSSHAIR_ARM_PX, VideoWidget

__all__ = [
    "CROSSHAIR_ARM_PX",
    "VideoWidget",
    "equalize_clahe",
    "equalize_global",
    "grayscale",
    "to_uint8",
]
