"""通用 USB (UVC) 相机驱动 (OpenCV DirectShow 后端)。"""

from __future__ import annotations

from ao_shaping.drivers.ccd.uvc.driver import UvcCamera, UvcCameraError

__all__ = ["UvcCamera", "UvcCameraError"]
