"""MIL 物理闭环的弃用标记契约（离线，不占用设备）。"""

from __future__ import annotations

import warnings
from unittest.mock import patch

from click.testing import CliRunner

import ao_shaping.runners.slm.model_in_loop_runner as milr
from ao_shaping.optimizer.wfless.slm_model_in_loop import optimize_slm_model_in_loop


def test_cli_emits_deprecation_warning_and_notice() -> None:
    with (
        warnings.catch_warnings(record=True) as caught,
        patch.object(
            milr, "resolve_debug", side_effect=RuntimeError("stop-after-warning")
        ),
    ):
        warnings.simplefilter("always")
        result = CliRunner().invoke(milr.run, [], catch_exceptions=True)

    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert "DEPRECATED" in result.output


def test_public_api_carries_deprecation_marker() -> None:
    marker = getattr(optimize_slm_model_in_loop, "__deprecated__", "")
    assert "MIL physical closed loop is retired" in marker
