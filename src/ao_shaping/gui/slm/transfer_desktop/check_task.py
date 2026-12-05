"""迁移学习闭环页的后台只读硬件任务 (含供其它只读任务复用的统一骨架)。

两个任务都只读枚举, 但代价与触发时机不同:

* :class:`HardwareCheckTask` —— 完整自检 (枚举两台相机 + 真正打开一次 SLM,
  秒级, 且 SDK 调用可能挂住)。**只有点「设备自检」按钮会创建它。**
* :class:`CcdDetectTask` —— 页面加载时跑一次的相机自动探测: 只枚举 Daheng 与
  MiiCam, **不打开相机、不探针 SLM**, 结论用来把 ① 设备区的相机类型 / cam_id
  摆到真正在线的那台上。

两者都不能落在 Qt 主线程 (SDK 枚举会卡住界面), 所以都包成 :class:`QRunnable`,
结论经信号回 UI 线程。信号桥接、宽泛捕获与失败传导入 :class:`ReadOnlyTask` 统一
(页面里开相机读 0 级的 ``_ZeroOrderTask`` 也复用它): 工作线程只发信号, 绝不碰控件。

**自检仍然不跟表单走。** ``_revalidate`` 每改一次控件就跑一遍, 把自检挂上去等于每敲
一个数字都枚举一次硬件 —— 既慢, 又会让「通过」失去意义。加载时的相机探测则只在
页面构造末尾跑一次 (见 ``page.TransferPage(auto_detect_ccd=...)``)。

``hardware_check`` 在各自的 :meth:`ReadOnlyTask.do_work` 内才 import: 那个模块的
顶层 import 会拉起 Daheng (``gxipy``) 与 MiiCam 的 SDK, 页面冷启动不该为一次可能的
自检先付这笔代价 (见 ``drivers/AGENTS.md`` 的惰性加载契约)。
"""

from __future__ import annotations

from loguru import logger
from PySide6.QtCore import QObject, QRunnable, Signal

__all__ = ["CcdDetectTask", "HardwareCheckTask", "ReadOnlyTask"]


class _TaskSignals(QObject):
    """``QRunnable`` 不是 ``QObject``, 用伴随对象把结论送回主线程。"""

    #: 任务结论 (类型随任务而定), 或异常实例 —— 任务本身失败也是一条结论,
    #: 不能吞掉。
    done = Signal(object)


class ReadOnlyTask(QRunnable):
    """一次性只读后台任务的统一骨架。

    子类只需实现 :meth:`do_work`, 基类负责三件事 (原本散落在各任务里):

    * 伴随信号对象 ``signals`` (``QRunnable`` 不是 ``QObject``, 发不出信号);
    * ``run()`` 的宽泛捕获与失败日志 —— 工作线程只发信号、绝不碰控件;
    * 结论 (成功值或异常实例) 一律经 ``done`` 送回主线程。

    只读任务失败也是一条要上屏的结论 (页面据此降级提示), 不能吞掉; 宽泛捕获
    与判据只留这一份, 不随任务数量扩散。
    """

    def __init__(self, label: str) -> None:
        super().__init__()
        self._label = label
        self.signals = _TaskSignals()

    def do_work(self) -> object:
        """子类实现: 后台线程里的一次只读工作 (惰性 import 放这里)。"""
        raise NotImplementedError

    def run(self) -> None:
        """线程池入口 (在后台线程执行)。"""
        try:
            payload = self.do_work()
        # policy: 工作线程不碰界面; SDK 的任何失败都变成一条回到主线程的结论
        except Exception as exc:
            logger.opt(exception=exc).warning(f"{self._label}失败")
            self.signals.done.emit(exc)
        else:
            self.signals.done.emit(payload)


class HardwareCheckTask(ReadOnlyTask):
    """在后台线程跑一次 ``check_hardware``。"""

    def __init__(self, camera: str, cam_id: int, slm_number: int) -> None:
        super().__init__("硬件自检任务")
        self._camera = camera
        self._cam_id = cam_id
        self._slm_number = slm_number

    def do_work(self) -> object:
        from ao_shaping.gui.slm.transfer_desktop.hardware_check import check_hardware

        return check_hardware(self._camera, self._cam_id, self._slm_number)


class CcdDetectTask(ReadOnlyTask):
    """在后台线程跑一次 ``select_ccd`` (只枚举相机, 不打开相机、不探针 SLM)。"""

    def __init__(self, preferred: str, cam_id: int) -> None:
        super().__init__("相机自动探测任务")
        self._preferred = preferred
        self._cam_id = cam_id

    def do_work(self) -> object:
        from ao_shaping.gui.slm.transfer_desktop.hardware_check import select_ccd

        return select_ccd(self._preferred, self._cam_id)