"""跨设备域共享的 Qt 控件与纯 numpy 图像处理管线。

* :mod:`~.video_processing`  灰度转换 / 全局均衡 / CLAHE (不依赖 Qt 与 cv2)
* :mod:`~.video_widget`      :class:`VideoWidget` 显示面板 (单帧 / 并排双帧 / ROI)

为避免仅导入本包就拉入 PySide6, 两个子模块不在此处再导出, 请直接按模块导入::

    from ao_shaping.gui.common.video_widget import VideoWidget
"""

from __future__ import annotations

__all__: list[str] = []
