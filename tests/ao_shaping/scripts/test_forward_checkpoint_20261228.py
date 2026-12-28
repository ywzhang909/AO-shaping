# -*- coding: utf-8 -*-
"""前向模型重拟合检查点的静态守门测试（离线）。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "data/debug/forward_checkpoint_20261228/frozen_parameters.json"


def test_checkpoint_exists_and_is_parseable() -> None:
    assert CHECKPOINT.is_file(), "新检查点缺失"
    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    meta = json.loads(
        (ROOT / "data/debug/forward_checkpoint_20261228/fit_meta.json").read_text(encoding="utf-8")
    )
    assert raw["grid_size"] == 384
    assert raw["origin"] == pytest.approx([1275.0, 1163.0])
    assert raw["phase_gain"] == pytest.approx(meta["chosen"]["phase_gain"])
    assert raw["defocus_diopter"] == pytest.approx(meta["chosen"]["defocus_diopter"])


def test_checkpoint_sha256_matches_record() -> None:
    meta = json.loads(
        (ROOT / "data/debug/forward_checkpoint_20261228/fit_meta.json").read_text(encoding="utf-8")
    )
    actual = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert actual == meta["checkpoint_sha256"]
    assert len(actual) == 64


def test_checkpoint_round_trips_through_frozen_parameters() -> None:
    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusParameters,
    )

    params = FrozenDefocusParameters.from_dicts(
        raw,
        raw["ramp_matrix"],
        fft_size=int(raw["fft_size"]),
        pixel_samples=int(raw["pixel_samples"]),
        grid_size=int(raw["grid_size"]),
    )
    assert params.grid_size == 384
    assert tuple(params.origin_xy) == pytest.approx((1275.0, 1163.0))
    meta = json.loads(
        (ROOT / "data/debug/forward_checkpoint_20261228/fit_meta.json").read_text(encoding="utf-8")
    )
    assert params.phase_gain == pytest.approx(meta["chosen"]["phase_gain"])