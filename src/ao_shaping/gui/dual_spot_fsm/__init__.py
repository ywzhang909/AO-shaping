"""双光斑快反闭环的 PySide6 桌面界面。

界面文件 ``mainwindow.ui`` 与自定义控件逐项移植自原工程，核心算法复用
:mod:`ao_shaping.tools.dual_spot_fsm`（只读）。支持单相机与双相机模式，
并可用 ``DUAL_SPOT_FSM_SIMULATE=1`` 完全离线运行。
"""

from __future__ import annotations

from ao_shaping.gui.dual_spot_fsm.mainwindow import MainWindow

__all__ = ["MainWindow"]
