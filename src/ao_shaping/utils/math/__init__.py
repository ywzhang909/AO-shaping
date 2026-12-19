"""Numeric helpers that are neither image, wavefront nor device aware.

Created for R-49 (#65): the fitting and stability-judgement kernels that used
to live in ``tools/kernels/bench_kernels.py`` now have a single leaf home here,
so any probe, runner or script can import them without dragging in the bench
kernel surface (camera / SLM duck-types, panel geometry, frame analysis).

Leaf contract: every module here imports only the standard library and
``numpy`` -- no ``ao_shaping.*`` import, at module level or deferred. Guarded by
``tests/ao_shaping/utils/math/test_math_leaf.py``.
"""

from __future__ import annotations

from importlib import import_module

_ASSIGNMENT_EXPORTS: dict[str, str] = {
    "greedy_assignment": "assignment_ops",
    "hungarian_assignment": "assignment_ops",
}


def __getattr__(name: str) -> object:
    """按需导出指派算子，保持 math 包的 numpy-only 叶契约。"""
    module_name = _ASSIGNMENT_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_ASSIGNMENT_EXPORTS))
