"""构建 ``_hotpath_cython`` 原生扩展（dual_spot_fsm processing 热路径）。

用法（在本包目录运行）::

    python setup.py build_ext --inplace

编译产物 ``_hotpath_cython.cp3xx-win_amd64.pyd`` 落在本目录，由
``_backends`` 惰性导入；未编译时后端自动回退 NumPy，不影响主流程。
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _drop_script_dir_from_sys_path() -> None:
    """本包目录含 types.py，作 sys.path[0] 会遮蔽标准库 types/enum。"""
    sys.path[:] = [p for p in sys.path if p and os.path.abspath(p) != _HERE]


def main() -> None:
    """构建扩展；导入放在这里，确保 sys.path 清理先于 numpy 导入。"""
    _drop_script_dir_from_sys_path()

    import numpy
    from Cython.Build import cythonize
    from setuptools import Extension, setup

    extensions = [
        Extension(
            "ao_shaping.tools.dual_spot_fsm._hotpath_cython",
            [os.path.join(_HERE, "_hotpath.pyx")],
            include_dirs=[numpy.get_include()],
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        )
    ]

    setup(
        name="ao_shaping_dual_spot_fsm_hotpath",
        # 让 --inplace 把 .pyd 放回本包目录（而非假定从仓库根构建）。
        package_dir={"ao_shaping.tools.dual_spot_fsm": _HERE},
        ext_modules=cythonize(
            extensions,
            compiler_directives={"language_level": 3, "binding": True},
        ),
        zip_safe=False,
    )


if __name__ == "__main__":
    main()
