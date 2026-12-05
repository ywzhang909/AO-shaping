"""双光斑快反闭环的 PySide6 桌面界面。

界面文件 ``mainwindow.ui`` 与自定义控件逐项移植自原工程，核心算法复用
:mod:`ao_shaping.tools.dual_spot_fsm`（只读）。支持单相机与双相机模式，
默认使用真实相机后端并沿用设备现有配置；模拟相机仅供测试经
``MainWindow(cameras=...)`` 注入，界面、命令行与环境变量均不提供仿真入口。
"""

from __future__ import annotations

from ao_shaping.gui.dual_spot_fsm.mainwindow import MainWindow

__all__ = ["MainWindow"]
