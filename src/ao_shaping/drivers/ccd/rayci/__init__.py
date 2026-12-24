"""CINOGY RayCi XML-RPC 相机后端。

仅依赖 Python 标准库 ``xmlrpc.client`` 与 RayCi 运行中软件暴露的 XML-RPC 服务,
不加载任何厂商二进制 SDK、不拷贝厂商文档。
"""

from __future__ import annotations

from ao_shaping.drivers.ccd.rayci.driver import (
    DEFAULT_RAYCI_URL,
    RayCiCamera,
    RayCiCameraError,
)

__all__ = ["DEFAULT_RAYCI_URL", "RayCiCamera", "RayCiCameraError"]
