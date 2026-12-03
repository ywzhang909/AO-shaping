"""面板布局契约 (F01)：载波符号/方向/周期与审计复核 (免设备)。

1. ``capture.probes`` 的 ramp 标签语义必须与 ``fit.geometry`` 的斜率口径一致：
   正号 ramp 把光斑推向 ``+M[:, axis] / period``，周期翻倍位移减半；
2. ``panel_layout`` 记下的哈希/几何/载波/填充与 npz 里实际落盘的数组一致；
3. ``audit_run`` 会复核这份契约，篡改面板字节或漏写原因都会报错。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.tools.slm.transfer import capture as capture_module
from ao_shaping.tools.slm.transfer import fit as fit_module
from ao_shaping.tools.slm.transfer.artifacts import audit_run
from ao_shaping.tools.slm.transfer.capture import (
    PANEL_LAYOUT_SCHEMA,
    panel_array_sha256,
    panel_layout,
    to_panel,
)
from ao_shaping.tools.slm.transfer.validate import ShapeObjective, image_metrics


def _synthetic_geometry(size: int = 8, periods=(64, 128)):
    """用已知映射 ``M`` 生成 ramp 光斑：``spot = centre + sign * M[:, axis] / period``。

    ``fit.geometry`` 的斜率是 ``(spot(+) - spot(-)) * period / 2``，所以这样构造的
    行必然还原出 ``M``；周期不同而 ``M`` 相同，正好钉住「位移 ∝ 1/period」。
    """
    matrix = np.array([[3.0, -0.25], [0.5, -2.0]])
    centre = np.array([40.0, 55.0])
    rows = [{"label": "reference_start", "split": "calibration", "spot_xy": centre.tolist()}]
    for label, split, grid in capture_module.probes(size, 0, seed=1, periods=periods):
        if not label.startswith("ramp_"):
            continue
        _, axis, period, sign = label.split("_")
        column = {"x": 0, "y": 1}[axis]
        spot = centre + int(sign) * matrix[:, column] / float(period)
        rows.append({"label": label, "split": split, "spot_xy": spot.tolist()})
    return matrix, rows


def test_ramp_sign_direction_and_period_match_fit_geometry():
    matrix, rows = _synthetic_geometry()
    fitted, _samples = fit_module.geometry(rows)
    assert np.allclose(fitted, matrix)

    size, pitch = 8, 240
    for label, _split, grid in capture_module.probes(size, 0, seed=1, periods=(64, 128)):
        if not label.startswith("ramp_"):
            continue
        _, axis, period, sign = label.split("_")
        layout = panel_layout(to_panel(grid), np.zeros((1200, 1920), np.uint16), grid, label)
        carrier = layout["panel_carrier"]
        assert carrier["axis"] == axis
        assert carrier["period_px"] == float(period)
        assert carrier["sign"] == int(sign)
        # 相位步进方向：x ramp 沿列变、行不变；正号沿 +axis 递增。
        assert grid[0, 1] - grid[0, 0] == pytest.approx(
            int(sign) * 2 * np.pi * pitch / float(period) if axis == "x" else 0.0
        )
        assert grid[1, 0] - grid[0, 0] == pytest.approx(
            int(sign) * 2 * np.pi * pitch / float(period) if axis == "y" else 0.0
        )
        assert carrier["phase_rad_per_control"] == pytest.approx(
            grid[0, 1] - grid[0, 0] if axis == "x" else grid[1, 0] - grid[0, 0]
        )


def test_panel_layout_records_explicit_null_carrier_with_reason():
    grid = np.zeros((8, 8), np.float32)
    layout = panel_layout(to_panel(grid), np.zeros((1200, 1920), np.uint16), grid, "probe_000_zernike")
    assert layout["panel_layout_schema"] == PANEL_LAYOUT_SCHEMA
    assert layout["panel_carrier"] is None
    assert layout["panel_carrier_reason"]
    assert layout["panel_fill"] == {
        "mode": "repeat", "grid_shape": [8, 8], "pitch_xy": [240, 240],
        "panel_shape": [1200, 1920], "crop_rows": 1200, "offset_xy": [0, 0],
    }
    assert layout["panel_fill_reason"] is None
    assert layout["panel_dtype"] == "float32"
    assert layout["panel_c_contiguous"] is True


def _write_audited_run(tmp_path: Path, *, tamper_gray: bool = False,
                       tamper_phase: bool = False, drop_reason: bool = False) -> Path:
    """两条带布局契约的行：一条 ramp，一条非 ramp。"""
    yy, xx = np.mgrid[:9, :9]
    xy = np.stack((xx, yy), axis=-1)
    target = ((abs(xx - 4) <= 2) & (abs(yy - 4) <= 2)).astype(np.float32)
    objective = ShapeObjective(target)
    core = objective.core
    grids = {label: grid for label, _split, grid in capture_module.probes(8, 0, seed=1)}
    rows = []
    for index, label in enumerate(("ramp_x_64_1", "square_seed", "square_final")):
        # 采集端落盘的就是 float32 控制网格与 float32 面板 (ramp 相位在内存里是 float64)。
        grid = (grids[label] if label in grids else np.zeros((8, 8), np.float32)).astype(np.float32)
        panel = to_panel(grid)
        if tamper_phase and index == 0:
            panel = panel + np.float32(0.25)
        gray = np.zeros(panel.shape, np.uint16)
        # 清单记录的是采集时的灰度；篡改只作用于落盘字节（下面 savez 的 saved_gray）。
        saved_gray = gray + np.uint16(7) if (tamper_gray and index == 0) else gray
        raw = np.ones((2, 20, 20), np.uint8)
        raw[:, :9, :9] += (target * 40).astype(np.uint8)
        file = f"capture_{index:04d}.npz"
        np.savez_compressed(tmp_path / file, raw_frames=raw, model_phase=grid,
                            panel_phase=panel, panel_gray=saved_gray, camera_xy=xy,
                            target=target, core=core)
        image = raw.mean(0)[yy, xx]
        metrics = image_metrics(image, objective)
        loss = float(metrics["cv"] ** 2 + 2 * (1 - metrics["ee_roi"])
                     + target.sum() * np.square(image / image.sum() - target / target.sum()).sum())
        row = dict(label=label, file=file, exposure_ms=1.0, loss=loss,
                   metrics=metrics, timestamp_utc="2026-12-02T00:00:00+00:00",
                   monotonic_ns=index * 1000,
                   frames=[{"exposure_ms": 1.0, "monotonic_ns": index * 1000 + j,
                            "end_monotonic_ns": index * 1000 + j + 1,
                            "timestamp_utc": "2026-12-02T00:00:00+00:00"} for j in range(2)])
        # 契约记的是**落盘数组**：ramp 相位在内存里是 float64，npz 里是 float32。
        row.update(panel_layout(panel, gray, grid, label))
        if drop_reason and index == 1:
            row["panel_carrier_reason"] = None
        rows.append(row)
    # audit_run 的最小完整会话骨架：shape 有 seed/final，零个优化块。
    (tmp_path / "config.json").write_text(json.dumps({"shapes": ["square"], "blocks": 0}),
                                         encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps([]), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path


def test_audit_run_accepts_the_recorded_panel_layout(tmp_path):
    run = _write_audited_run(tmp_path)
    result = audit_run(run)
    assert result["captures"] == 3
    saved = np.load(run / "capture_0000.npz")
    row = json.loads((run / "manifest.json").read_text())[0]
    assert row["panel_phase_sha256"] == panel_array_sha256(saved["panel_phase"])
    assert row["panel_carrier"]["sign"] == 1


def test_audit_run_rejects_tampered_panel_bytes(tmp_path):
    # 灰度位图被改而形状不变：只有布局哈希能发现（既有检查只比对灰度形状）。
    run = _write_audited_run(tmp_path, tamper_gray=True)
    with pytest.raises(ValueError, match="panel layout panel_gray_sha256 mismatch"):
        audit_run(run)


def test_audit_run_rejects_tampered_panel_phase(tmp_path):
    run = _write_audited_run(tmp_path, tamper_phase=True)
    with pytest.raises(ValueError, match="phase mismatch"):
        audit_run(run)


def test_audit_run_rejects_a_missing_carrier_reason(tmp_path):
    run = _write_audited_run(tmp_path, drop_reason=True)
    with pytest.raises(ValueError, match="panel layout panel_carrier absent without a reason"):
        audit_run(run)
