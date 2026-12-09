"""本目录的离屏 Qt 测试环境（不加载仓库根 conftest 的 CUDA 预载）。"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
