"""``--hardware`` 门禁：dual_spot_fsm 工具子树。

本子树原本没有任何 conftest，而 ``--hardware`` 只在该选项被注册的目录里可用
（驱动子树与 GUI 子树各自注册）。实验系统用例 ``tests/ao_shaping/tools/dual_spot_fsm/
test_camera_ops_hardware.py`` 以 ``@pytest.mark.hardware`` 标记，若无本文件则
``pytest --hardware tests/ao_shaping/tools/dual_spot_fsm`` 在启动期即报
``unrecognized arguments: --hardware``。按兄弟子树的既有做法委托共享门禁
（``tests/ao_shaping/drivers/_hardware_gate.py``），使选项/帮助/跳过规则只有一处。
"""

from __future__ import annotations

from tests.ao_shaping.drivers._hardware_gate import (
    add_hardware_option,
    skip_marked_hardware_tests,
)


def pytest_addoption(parser):
    add_hardware_option(parser)


def pytest_collection_modifyitems(config, items):
    skip_marked_hardware_tests(config, items)
