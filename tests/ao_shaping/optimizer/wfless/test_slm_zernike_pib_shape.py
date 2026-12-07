from __future__ import annotations

import numpy as np
import pytest
from click.testing import CliRunner

from ao_shaping.optimizer.wfless.slm_zernike_pib import (
    TARGET_SHAPE_CHOICES,
    SlmZernikePibConfig,
    optimize_slm_zernike_pib,
    shape_metric,
    target_shape_roi,
)
from ao_shaping.runners.runner_common import CameraParamsPib, ObjectiveTarget
from ao_shaping.runners.slm.slm_shaping_runner import run


def test_target_shape_roi_tracks_center_and_aspect_ratio() -> None:
    first = target_shape_roi((64, 80), (40, 30), "rectangle", 20, 4 / 3)
    second = target_shape_roi((64, 80), (50, 45), "rectangle", 20, 4 / 3)

    ys, xs = np.nonzero(first)
    assert first.shape == (64, 80)
    assert np.isclose(
        (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1),
        4 / 3,
        atol=0.05,
    )
    assert not np.array_equal(first, second)
    assert first[30, 40]
    assert second[45, 50]


def test_shape_metric_uses_dynamic_roi_energy() -> None:
    image = np.zeros((64, 80), dtype=np.float64)
    image[20:30, 30:40] = 1.0
    shifted = np.zeros_like(image)
    shifted[25:35, 35:45] = 1.0

    centered = shape_metric(
        image,
        (35, 25),
        (39.5, 31.5),
        target_shape="rectangle",
        target_size=10,
    )
    translated = shape_metric(
        shifted,
        (40, 30),
        (39.5, 31.5),
        target_shape="rectangle",
        target_size=10,
    )

    assert centered[1] == 1.0
    assert translated[1] == 1.0
    assert translated[0] > centered[0]


def test_slm_pib_cli_exposes_shape_objective_options() -> None:
    # ``run`` is a click group; the shape objective options live on the
    # ``spgd`` / ``heuristic`` subcommands (via ``_objective_options``), so they
    # only show up in the subcommand help, not the group help.
    result = CliRunner().invoke(run, ["spgd", "--help"])

    assert result.exit_code == 0, result.output
    for option in (
        "--target-shape",
        "--target-size",
        "--target-aspect-ratio",
        "--target-center-smooth",
        "--w-coverage",
    ):
        assert option in result.output
    assert "shape" in result.output
    # Issue #199 P1: the canonical vocabulary mirrors the rasteriser's full
    # support set (patterns.TargetShape) one-for-one.
    assert set(TARGET_SHAPE_CHOICES) == {
        "circle",
        "square",
        "rectangle",
        "annular",
        "grid",
        "cross",
        "gaussian",
        "pentagon",
        "triangle",
        "star",
        "spot",
        "airy",  # c501b60d：衍射极限艾里斑，两侧同步
    }


def test_slm_pib_cli_target_shape_choices_match_optimizer() -> None:
    # The CLI --target-shape choices must stay in sync with the optimizer's
    # TARGET_SHAPE_CHOICES; otherwise a valid CLI choice hits a ValueError in
    # the optimizer (e.g. the old "annulus" vs "annular" mismatch).
    result = CliRunner().invoke(run, ["spgd", "--help"])
    assert result.exit_code == 0, result.output

    # Extract the bracketed choice list from the help text.
    import re

    match = re.search(r"--target-shape\s+\[([^\]]+)\]", result.output)
    assert match, result.output
    cli_choices = {c.strip() for c in match.group(1).split("|")}
    assert cli_choices == set(TARGET_SHAPE_CHOICES), (
        f"CLI --target-shape choices {cli_choices} != "
        f"TARGET_SHAPE_CHOICES {set(TARGET_SHAPE_CHOICES)}"
    )


def test_shape_options_are_validated_before_hardware() -> None:
    with pytest.raises(ValueError, match="target_shape can only be used"):
        optimize_slm_zernike_pib(
            SlmZernikePibConfig(
                center="shape",
                epochs=1,
                camera=CameraParamsPib(target=ObjectiveTarget(name="radiu", target_shape="circle")),
            )
        )
