"""响应矩阵离线选择、元数据与自动曝光流程测试（零硬件）。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from ao_shaping.gui.zernike import correction_flow as cf
from ao_shaping.gui.zernike.correction_config import (
    WFS_EXPOSURE_SAFETY_MAX_MS,
    CorrectionRunConfig,
    CorrectionRunResult,
    load_response_matrix_info,
    scan_response_matrices,
)


def _write_matrix(
    root: Path, name: str, matrix: list[list[float]], **extra: object
) -> Path:
    folder = root / name / "debug_1"
    folder.mkdir(parents=True)
    mode_ids = [1 + i for i in range(1, len(matrix[0]) + 1)]
    payload = {
        "matrix": matrix,
        "device_config": {
            "shift_x": 95,
            "shift_y": -75,
            "zernike_radius_px": 500,
            "amplitude_rad": 5,
            "n_averages": 3,
            "device": {"slm": {"slm_number": 2, "wavelength_nm": 1064}},
            "slm_mode_ids_dll": mode_ids,
            **extra,
        },
    }
    path = folder / "matrix.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_scan_and_load_selects_complete_order(tmp_path: Path) -> None:
    small = _write_matrix(
        tmp_path, "zernike_correction_old", [[1.0] * 14 for _ in range(66)]
    )
    order = _write_matrix(
        tmp_path, "zernike_correction_new", [[1.0] * 27 for _ in range(66)]
    )
    now = time.time()
    os.utime(small, (now - 30, now - 30))
    os.utime(order, (now, now))
    assert scan_response_matrices(tmp_path) == [order, small]
    info = load_response_matrix_info(order)
    assert info.matrix.shape == (66, 27)
    assert info.shift == (95, -75)
    assert info.n_max == 6 and info.slm_number == 2
    assert info.condition_number > 0


def test_summary_includes_effective_condition_number() -> None:
    from ao_shaping.gui.zernike.correction_config import (
        format_condition_number,
        format_result_summary,
    )

    matrix = np.zeros((66, 14))
    matrix[:14, :14] = np.eye(14)
    matrix[:, 0] = 0
    result = CorrectionRunResult(ok=True, stage="closed", matrix=matrix)
    assert dict(format_result_summary(result))["条件数"] == "1.00e+00"
    assert format_condition_number(np.zeros((66, 14))) == "N/A"


class _FakeWFS:
    def __init__(self, result: tuple[float, float], fail: bool = False) -> None:
        self.result = result
        self.fail = fail
        self.closed = False
        self.opened = False

    def open(self) -> None:
        self.opened = True

    def optimize_exposure_time_and_gain(self) -> tuple[float, float]:
        if self.fail:
            raise RuntimeError("sensor failure")
        return self.result

    def close(self) -> None:
        self.closed = True


def test_auto_exposure_clamps_and_always_closes() -> None:
    wfs = _FakeWFS((16.0, 2.0))
    assert cf.auto_exposure_flow(4.0, wfs_factory=lambda **kw: wfs) == (
        WFS_EXPOSURE_SAFETY_MAX_MS,
        16.0,
        2.0,
    )
    assert wfs.opened and wfs.closed
    failing = _FakeWFS((1.0, 1.0), fail=True)
    try:
        cf.auto_exposure_flow(4.0, wfs_factory=lambda **kw: failing)
        raise AssertionError("应抛出驱动错误")
    except RuntimeError:
        pass
    assert failing.closed


def test_matrix_shift_is_explicit_config_field() -> None:
    cfg = CorrectionRunConfig(stage="closed", matrix_shift=(95, -75))
    assert cfg.validate() == []
