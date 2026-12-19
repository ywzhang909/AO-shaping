"""Image processing utilities: spot analysis, beam metrics, target masks,
resampling and camera helpers.

Moved from the flat ``ao_shaping.utils`` package (refactor D1-W3). Rendering/
visualization lives in ``ao_shaping.display`` (the former ``display.py`` was
moved there — see ``ao_shaping.display.image_display``); only per-function lazy
``matplotlib`` imports remain in the computation helpers here.
"""

from __future__ import annotations

from importlib import import_module

_SPOT_OP_EXPORTS: dict[str, str] = {
    "available": "backend",
    "device_name": "backend",
    "resolve_backend": "backend",
    "warmup": "backend",
    "BoxStats": "region_ops",
    "ComponentMap": "region_ops",
    "box_mean": "region_ops",
    "box_stats": "region_ops",
    "box_std": "region_ops",
    "connected_components": "region_ops",
    "gradient_quantile": "region_ops",
    "local_max": "region_ops",
    "sobel_magnitude": "region_ops",
    "median_uint8": "background_ops",
    "mode_uint8": "background_ops",
    "gaussian_blur": "morph_ops",
    "morphology": "morph_ops",
    "resize_bilinear": "morph_ops",
    "NccResult": "correlation_ops",
    "estimate_translation_ncc": "correlation_ops",
    "ncc_translation": "correlation_ops",
}


def __getattr__(name: str) -> object:
    """按需导出图像算子，不在包导入阶段加载 numpy/cv2/CUDA。"""
    module_name = _SPOT_OP_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SPOT_OP_EXPORTS))
