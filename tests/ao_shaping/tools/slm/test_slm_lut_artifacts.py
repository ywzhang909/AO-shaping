"""#205 第 197 批: ``_lr_save_plot`` / ``_lr_lut_meta`` 的离线行为网。

``run()`` 本体只在有设备时执行, 绘图与溯源元数据这两段是纯逻辑, 必须能在
无硬件下钉住: 图落盘非空 + meta 字段与两路落盘 (save_lut / records.pkl) 共用。
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import numpy as np

from ao_shaping.tools.slm.calibration.lut_runner import _lr_lut_meta, _lr_save_plot


def _params(**overrides: Any) -> SimpleNamespace:
    base = {
        "method": "depth",
        "period_ref": 16,
        "period_test": 12,
        "gray_step": 4,
        "slm_wavelength": 532,
        "display": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_lr_save_plot_writes_png(tmp_path) -> None:
    g = np.arange(0, 64, 4)
    _lr_save_plot(
        tmp_path,
        _params(),
        g,
        np.linspace(0.0, 1.0, len(g)),
        np.cumsum(np.linspace(0.0, 0.2, len(g))),
        np.linspace(0.0, 2 * np.pi, 32),
        np.linspace(0.0, 1023.0, 32),
        993.0,
    )
    png = tmp_path / "lut_calibration.png"
    assert png.exists()
    assert png.stat().st_size > 0


def test_lr_lut_meta_freezes_provenance() -> None:
    meta = _lr_lut_meta(_params(), (960.0, 600.0), (960.0, 471.0), 993.0, 2.5)
    assert meta["spot_centers"] == {"ref": [960.0, 600.0], "test": [960.0, 471.0]}
    assert meta["exposure_final_ms"] == 2.5
    assert meta["gray_for_2pi"] == 993.0
    assert meta["period_ref"] == 16
    datetime.fromisoformat(meta["timestamp"])
