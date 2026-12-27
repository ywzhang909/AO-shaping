"""离轴掩膜支持域、实测覆盖/泄漏门与初始化数值校验的离线 CPU 测试。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ao_shaping.utils.image.offaxis_roi as roi
from ao_shaping.algorithm.signal_processing.offaxis_cuda_solver import (
    prepare_target_context_from_masks,
)
from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
    OffAxisPhysicalShaper,
)
from ao_shaping.utils.image.offaxis_roi import (
    SHAPES,
    TargetSpec,
    analyze_mask_support,
    build_mask_target_masks,
    build_mask_target_masks_with_evidence,
    build_target_mask,
    evaluate_mask_support,
    mask_bbox_spec,
)
from ao_shaping.utils.slm.offaxis_calibration import Stage1Calibration

ROI_H = 256
ROI_W = 256
CENTER = 128.0
HALF_W = 64.0
HALF_H = 56.0
BG = 100.0
SIGNAL = 5000.0

EXPECTED_STRUCTURE = {
    "square": (1, 0),
    "circle": (1, 0),
    "cross": (1, 0),
    "star": (1, 0),
    "ring": (1, 1),
    "dual_spot": (2, 0),
    "triangle": (1, 0),
    "rect": (1, 0),
}


def _shape_mask(shape: str) -> np.ndarray:
    half_w = 70.0 if shape == "rect" else HALF_W
    half_h = 44.0 if shape == "rect" else HALF_H
    yy, xx = np.mgrid[:ROI_H, :ROI_W].astype(np.float32)
    dx = (xx - CENTER) / half_w
    dy = (yy - CENTER) / half_h
    r = np.hypot(dx, dy)
    if shape in ("square", "rect"):
        mask = (np.abs(dx) <= 1.0) & (np.abs(dy) <= 1.0)
    elif shape == "circle":
        mask = r <= 1.0
    elif shape == "cross":
        arm = 0.38
        mask = ((np.abs(dx) <= 1.0) & (np.abs(dy) <= arm)) | (
            (np.abs(dx) <= arm) & (np.abs(dy) <= 1.0)
        )
    elif shape == "star":
        theta = np.arctan2(dy, dx)
        rad_lim = 0.72 + 0.30 * np.cos(5.0 * (theta + np.pi / 2.0))
        mask = r <= rad_lim
    elif shape == "ring":
        mask = (r >= 0.45) & (r <= 1.0)
    elif shape == "dual_spot":
        r1 = np.hypot(
            (xx - (CENTER - 0.65 * half_w)) / (0.42 * half_w),
            (yy - CENTER) / (0.42 * half_h),
        )
        r2 = np.hypot(
            (xx - (CENTER + 0.65 * half_w)) / (0.42 * half_w),
            (yy - CENTER) / (0.42 * half_h),
        )
        mask = (r1 <= 1.0) | (r2 <= 1.0)
    elif shape == "triangle":
        y_n = (yy - CENTER) / half_h
        x_n = (xx - CENTER) / half_w
        mask = (y_n <= 0.85) & (y_n >= -1.0) & (np.abs(x_n) <= (y_n + 1.0) * 0.62)
    else:
        raise ValueError(shape)
    return np.asarray(mask, dtype=bool)


def _disk(xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, radius: float) -> np.ndarray:
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2


def _frame_from_target(target: np.ndarray) -> np.ndarray:
    return (BG + SIGNAL * target / float(target.max())).astype(np.float32)


@pytest.mark.parametrize("shape", [*SHAPES, "rect"])
def test_shape_and_rect_mask_support(shape: str) -> None:
    spec = (
        TargetSpec(shape="rect", half_w_px=70.0, half_h_px=44.0)
        if shape == "rect"
        else TargetSpec(shape=shape)
    )
    spec_target, spec_core = build_target_mask(spec, ROI_H, ROI_W)
    assert spec_target.dtype == np.float32
    assert spec_target.sum() == pytest.approx(1.0)
    assert np.isfinite(spec_target).all() and spec_core.any()

    mask = _shape_mask(shape)
    target, core, evidence, _geometry = build_mask_target_masks_with_evidence(mask)
    assert target.dtype == np.float32
    assert target.sum() == pytest.approx(1.0)
    assert np.isfinite(target).all()
    assert core.any() and not core[~mask].any()
    assert evidence["ok"] is True
    expected_components, expected_holes = EXPECTED_STRUCTURE[shape]
    assert len(evidence["components"]) == expected_components
    assert len(evidence["holes"]) == expected_holes
    assert all(item["radius_px"] >= 8.0 for item in evidence["components"])
    assert all(item["core_coverage"] > 0.0 for item in evidence["components"])
    assert all(item["support_coverage"] > 0.0 for item in evidence["components"])

    target_again, core_again = build_mask_target_masks(mask)
    assert np.array_equal(target_again, target)
    assert np.array_equal(core_again, core)
    assert analyze_mask_support(mask)["ok"] is True

    frame = _frame_from_target(target)
    measured = evaluate_mask_support(mask, frame)
    assert measured["ok"] is True
    assert measured["components"] and all(
        item["measured_core_coverage"] > 0.0 and item["measured_support_coverage"] > 0.0
        for item in measured["components"]
    )
    for hole in measured["holes"]:
        assert hole["measured_support_leakage"] <= 0.5


def test_rect_bbox_spec_roundtrip() -> None:
    mask = _shape_mask("rect")
    spec = mask_bbox_spec(mask)
    assert spec.shape == "rect"
    assert spec.half_w_px == pytest.approx(70.5)
    assert spec.half_h_px == pytest.approx(44.5)
    assert spec.offset_x_px == pytest.approx(0.0, abs=1.0)
    assert spec.offset_y_px == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((16, 16), dtype=bool),
        np.ones(16, dtype=bool),
        np.ones((1, 16, 16), dtype=bool),
        np.array([[0.0, np.nan]], dtype=np.float32),
        np.array([[0.0, 0.5]], dtype=np.float32),
        np.array([[-1, 1]], dtype=np.int32),
        np.array([[0, 2]], dtype=np.uint8),
        np.array([["x", "y"]]),
    ],
)
def test_invalid_masks_rejected(bad: np.ndarray) -> None:
    frame = np.zeros((16, 16), dtype=np.float32)
    with pytest.raises(ValueError):
        build_mask_target_masks(bad)
    with pytest.raises(ValueError):
        build_mask_target_masks_with_evidence(bad)
    with pytest.raises(ValueError):
        evaluate_mask_support(bad, frame)


def test_small_component_and_hole_rejected() -> None:
    yy, xx = np.mgrid[:64, :64]
    tiny = _disk(xx, yy, 32, 32, 3)
    with pytest.raises(ValueError):
        build_mask_target_masks(tiny)
    evidence = analyze_mask_support(tiny)
    assert evidence["ok"] is False
    assert any("有效半径" in reason for reason in evidence["reasons"])

    yy, xx = np.mgrid[:96, :96]
    r = np.hypot(xx - 48, yy - 48)
    small_hole = (r <= 40) & (r > 5)
    with pytest.raises(ValueError):
        build_mask_target_masks(small_hole)
    evidence = analyze_mask_support(small_hole)
    assert evidence["ok"] is False
    assert evidence["holes"] and evidence["holes"][0]["radius_px"] < 8.0
    assert any("孔洞" in reason for reason in evidence["reasons"])


def test_measured_component_coverage_failure() -> None:
    mask = _shape_mask("dual_spot")
    yy, xx = np.mgrid[:ROI_H, :ROI_W]
    left = mask & (xx < CENTER)
    frame = (BG + SIGNAL * left.astype(np.float32)).astype(np.float32)
    result = evaluate_mask_support(mask, frame)
    assert result["ok"] is False
    assert any("实测覆盖不足" in reason for reason in result["reasons"])
    coverages = [item["measured_support_coverage"] for item in result["components"]]
    assert min(coverages) == 0.0 and max(coverages) > 0.0
    core_coverages = [item["measured_core_coverage"] for item in result["components"]]
    assert min(core_coverages) == 0.0 and max(core_coverages) > 0.0

    empty_frame = np.full(mask.shape, BG, dtype=np.float32)
    empty = evaluate_mask_support(mask, empty_frame)
    assert empty["ok"] is False
    assert any("无有效离轴信号" in reason for reason in empty["reasons"])


def test_measured_hole_leakage_failure() -> None:
    mask = _shape_mask("ring")
    yy, xx = np.mgrid[:ROI_H, :ROI_W]
    r = np.hypot((xx - CENTER) / HALF_W, (yy - CENTER) / HALF_H)
    inside = r <= 1.0
    clean_frame = (BG + SIGNAL * mask.astype(np.float32)).astype(np.float32)
    clean = evaluate_mask_support(mask, clean_frame)
    assert clean["ok"] is True
    assert clean["holes"] and clean["holes"][0]["measured_support_leakage"] == 0.0

    leaky_frame = (BG + SIGNAL * inside.astype(np.float32)).astype(np.float32)
    leaky = evaluate_mask_support(mask, leaky_frame)
    assert leaky["ok"] is False
    assert any("实测支持域泄漏" in reason for reason in leaky["reasons"])
    assert leaky["holes"][0]["measured_support_leakage"] > 0.5


def test_numeric_validation_and_params() -> None:
    mask = _shape_mask("circle")
    frame = np.full(mask.shape, BG, dtype=np.float32)
    with pytest.raises(ValueError):
        evaluate_mask_support(mask, frame[:-1, :])
    with pytest.raises(ValueError):
        evaluate_mask_support(mask, frame[None, ...])
    with pytest.raises(ValueError):
        evaluate_mask_support(mask, frame.astype(str))
    bad_frame = frame.copy()
    bad_frame[8, 8] = np.nan
    with pytest.raises(ValueError):
        evaluate_mask_support(mask, bad_frame)

    for kwargs in (
        {"core_ratio": 0.0},
        {"core_ratio": np.nan},
        {"edge_blur_px": -1.0},
        {"edge_blur_px": float("inf")},
        {"min_component_radius_px": -1.0},
        {"min_hole_radius_px": float("nan")},
        {"max_hole_leakage": 1.5},
    ):
        with pytest.raises(ValueError):
            analyze_mask_support(mask, **kwargs)

    with pytest.raises(ValueError):
        TargetSpec(shape="circle", half_w_px=float("nan"))
    with pytest.raises(ValueError):
        TargetSpec(shape="circle", edge_blur_px=-1.0)
    with pytest.raises(ValueError):
        TargetSpec(shape="circle", offset_x_px=float("inf"))


def test_single_edt_and_explicit_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    yy, xx = np.mgrid[:ROI_H, :ROI_W]
    mask = np.zeros((ROI_H, ROI_W), dtype=bool)
    mask |= _disk(xx, yy, 55, 55, 25)
    mask |= _disk(xx, yy, 195, 55, 25)
    mask |= _disk(xx, yy, 195, 195, 25)
    ring = _disk(xx, yy, 65, 195, 42) & ~_disk(xx, yy, 65, 195, 20)
    mask |= ring

    calls = {"edt": 0, "blur": 0}
    real_edt = roi.distance_transform_edt
    real_blur = roi.separable_gaussian_blur_np

    def counted_edt(values: np.ndarray) -> np.ndarray:
        calls["edt"] += 1
        return real_edt(values)

    def counted_blur(values: np.ndarray, sigma: float) -> np.ndarray:
        calls["blur"] += 1
        return real_blur(values, sigma)

    monkeypatch.setattr(roi, "distance_transform_edt", counted_edt)
    monkeypatch.setattr(roi, "separable_gaussian_blur_np", counted_blur)

    target, _core, evidence, geometry = build_mask_target_masks_with_evidence(mask)
    assert evidence["ok"] is True
    assert len(evidence["components"]) == 4
    assert len(evidence["holes"]) == 1
    assert calls == {"edt": 2, "blur": 1}

    frame = _frame_from_target(target)
    for _ in range(3):
        assert evaluate_mask_support(mask, frame, geometry=geometry)["ok"] is True
    assert calls == {"edt": 2, "blur": 1}

    # 不传 geometry 时必须重算，且不得跨不同目标复用几何。
    assert evaluate_mask_support(mask, frame)["ok"] is True
    assert calls == {"edt": 4, "blur": 2}
    mask2 = _disk(xx, yy, 128, 128, 45)
    _target2, _core2, evidence2, geometry2 = build_mask_target_masks_with_evidence(mask2)
    assert evidence2["ok"] is True
    assert calls == {"edt": 6, "blur": 3}
    with pytest.raises(ValueError):
        evaluate_mask_support(mask2, _frame_from_target(_target2), geometry=geometry)
    assert evaluate_mask_support(mask2, _frame_from_target(_target2), geometry=geometry2)["ok"]


def test_prepare_context_numeric_validation() -> None:
    device = torch.device("cpu")
    target = np.zeros((16, 16), dtype=np.float32)
    target[4:12, 4:12] = 1.0 / 64.0
    core = target > 0.0
    ctx = prepare_target_context_from_masks(
        target,
        core,
        device=device,
        eval_h=8,
        eval_w=8,
        support_evidence={"ok": True},
    )
    assert ctx.support_evidence == {"ok": True}
    assert len(ctx.target_version) == 16
    assert ctx.target_t.shape == target.shape

    invalid_calls = [
        dict(eval_h=0),
        dict(eval_w=1.5),
        dict(support_evidence=[]),
    ]
    for extra in invalid_calls:
        with pytest.raises(ValueError):
            prepare_target_context_from_masks(target, core, device=device, **extra)
    with pytest.raises(ValueError):
        prepare_target_context_from_masks(target, core[:, :-1], device=device)
    with pytest.raises(ValueError):
        prepare_target_context_from_masks(target * np.nan, core, device=device)
    with pytest.raises(ValueError):
        prepare_target_context_from_masks(-target, core, device=device)
    bad_core = core.astype(np.float32)
    bad_core[0, 0] = np.nan
    with pytest.raises(ValueError):
        prepare_target_context_from_masks(target, bad_core, device=device)


def test_shaper_mask_context_and_quadratic_init() -> None:
    cal = Stage1Calibration.default_simulated()
    shaper = OffAxisPhysicalShaper(
        cal,
        ctrl_grid=32,
        fft_size=64,
        device="cpu",
        use_cuda_graph=False,
        eval_size=(32, 32),
    )
    yy, xx = np.mgrid[: cal.roi_size[1], : cal.roi_size[0]]
    mask = _disk(xx, yy, cal.roi_size[0] / 2.0, cal.roi_size[1] / 2.0, 90.0)

    ctx = shaper.prepare_mask_context(mask)
    assert ctx.spec is None
    assert ctx.target_t.shape == mask.shape
    assert ctx.support_evidence is not None and ctx.support_evidence["ok"] is True
    assert ctx.mask_geometry is not None
    assert len(ctx.target_version) == 16
    measured = evaluate_mask_support(
        mask, _frame_from_target(ctx.target_np), geometry=ctx.mask_geometry
    )
    assert measured["ok"] is True

    with pytest.raises(ValueError) as exc_info:
        shaper.prepare_mask_context(mask[:128, :128])
    assert "ROI" in str(exc_info.value) and "?" not in str(exc_info.value)

    phase = shaper.mask_quadratic_init(ctx.target_np)
    assert phase.shape == shaper.mask_t.shape
    assert torch.isfinite(phase).all()
    assert torch.equal(phase, shaper.mask_quadratic_init(ctx.target_np))
    assert torch.all(phase[shaper.mask_t == 0] == 0)

    with pytest.raises(ValueError):
        shaper.mask_quadratic_init(ctx.target_np[:64, :64])
    nan_target = ctx.target_np.copy()
    nan_target[0, 0] = np.nan
    with pytest.raises(ValueError):
        shaper.mask_quadratic_init(nan_target)
    negative_target = ctx.target_np.copy()
    negative_target[0, 0] = -1.0
    with pytest.raises(ValueError):
        shaper.mask_quadratic_init(negative_target)
    with pytest.raises(ValueError):
        shaper.mask_quadratic_init(np.zeros_like(ctx.target_np))
