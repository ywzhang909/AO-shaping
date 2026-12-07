"""R-18/#48: the GS warm start reaches slm-pib through the send overlay.

The Zernike search rebuilds the panel phase from ``_c`` every epoch, so a GS
warm start must NOT be folded into ``_c``. It is instead staged as the driver's
radian overlay layer (``Santec.set_phase_overlay``), which is added to the
input phase **before** the radian-to-grayscale conversion on every send
(``gui/utils/phase_overlay.py``, ``drivers/slm/santec/driver.py``). The
composite is therefore ``phase = zernike(_c) + gs_base`` and the ``_c``
invariant stays intact.

Registration is the part that can silently go wrong: ``PhaseOverlay.compose``
only warns and skips a layer whose shape does not match the panel. These tests
pin that the GS box is embedded with the SAME aperture radius as the Zernike
layer, and that the bake-off decision is made where it costs nothing.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from ao_shaping.drivers.sim.sim_bench_patch import SimSLMPib, install_sim_slm
from ao_shaping.drivers.sim.slm_pib_sim import register_sim_camera, reset_system
from ao_shaping.optimizer.wfless import slm_gs_refine as gs_mod
from ao_shaping.optimizer.wfless import slm_zernike_pib as engine
from ao_shaping.runners.runner_common import (
    CameraParamsPib,
    ObjectiveTarget,
    SlmParamsPib,
)
from ao_shaping.utils.slm.phase_embed import pupil_side

PRODUCTION = "ao_shaping.optimizer.wfless.slm_zernike_pib"
RADIUS_PX = 300.0


@pytest.fixture(autouse=True)
def _sim_bench(monkeypatch):
    mod = importlib.import_module(PRODUCTION)
    monkeypatch.setattr(mod, "Santec", SimSLMPib, raising=False)
    install_sim_slm(mod)


def _config(*, epochs: int = 1, **overrides):
    return engine.SlmZernikePibConfig(
        center="shape",
        epochs=epochs,
        algorithm="spgd",
        camera=CameraParamsPib(
            target=ObjectiveTarget(name="pib", target_shape=None),
            cam_type="sim",
            cam_size=128,
            exposure_time_ms=80.0,
        ),
        slm=SlmParamsPib(n_max=4),
        **overrides,
    )


class _OverlaySpy:
    """Records every overlay write; never touches a device."""

    def __init__(self):
        self.writes: list = []

    def set_phase_overlay(self, phase_rad):
        self.writes.append(phase_rad)

    def get_phase_overlay(self):
        return self.writes[-1] if self.writes else None

    def set_base_phase(self, phase_gray):
        pass

    def get_base_phase(self):
        return None


class _FakeSession:
    def __init__(self, img):
        self._img = img
        self.calls = 0

    def capture(self, coeffs):
        self.calls += 1
        return np.zeros(1), np.zeros((4, 4)), self._img


class _FakeShaping:
    def __init__(self, value):
        self._value = value

    def __call__(self, img):
        return SimpleNamespace(j=self._value, ratio=self._value)


# --------------------------------------------------------------------------
# 1. Registration: same aperture as the Zernike layer, panel-sized output
# --------------------------------------------------------------------------
def test_gs_base_is_embedded_on_the_zernike_aperture(monkeypatch):
    """The GS box must land centred with radius == the Zernike aperture."""
    side = pupil_side(RADIUS_PX)
    box = np.full((side, side), 0.5, dtype=np.float64)
    monkeypatch.setattr(gs_mod, "_gs_pupil_phase", lambda *a, **k: box)

    panel = engine._gs_base_panel(_config(gs_warm_start=True), RADIUS_PX, 40)

    assert panel is not None
    assert panel.shape == engine.SLM_RESOLUTION
    expected = np.zeros(engine.SLM_RESOLUTION, dtype=np.float64)
    h, w = engine.SLM_RESOLUTION
    x0, y0 = w // 2 - side // 2, h // 2 - side // 2
    expected[y0 : y0 + side, x0 : x0 + side] = 0.5
    np.testing.assert_array_equal(panel, expected)
    assert np.count_nonzero(panel) == side * side, "must stay flat outside the pupil"


def test_gs_base_absent_when_switched_off_or_gs_degenerates(monkeypatch):
    assert engine._gs_base_panel(_config(), RADIUS_PX, 40) is None
    monkeypatch.setattr(gs_mod, "_gs_pupil_phase", lambda *a, **k: None)
    assert engine._gs_base_panel(_config(gs_warm_start=True), RADIUS_PX, 40) is None


# --------------------------------------------------------------------------
# 2. Bake-off: sim measures it, hardware trusts it
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("cam_type", "gs_value", "expected_admitted", "expected_captures"),
    [
        ("sim", 0.4, True, 1),
        ("sim", 3.0, False, 1),
        ("daheng", 99.0, True, 0),
    ],
)
def test_bakeoff_admits_only_a_winning_base(
    cam_type, gs_value, expected_admitted, expected_captures
):
    """A losing GS base is rolled back; hardware skips the extra frame."""
    spy = _OverlaySpy()
    session = _FakeSession(np.ones((8, 8), dtype=np.float64))
    init_img, j, ratio, admitted = engine._apply_gs_base(
        slm=spy,
        session=session,
        shaping=_FakeShaping(gs_value),
        cam_type=cam_type,
        objective_mode="min",
        gs_panel=np.full(engine.SLM_RESOLUTION, 0.1),
        init_c=np.zeros(4, dtype=np.float64),
        init_img=np.zeros((8, 8), dtype=np.float64),
        flat_j=1.0,
        flat_ratio=1.0,
    )

    assert admitted is expected_admitted
    assert session.calls == expected_captures
    if expected_admitted:
        assert spy.writes[-1] is not None
        if cam_type == "sim":
            assert np.all(init_img == 1.0)
            assert j == pytest.approx(gs_value)
            assert ratio == pytest.approx(gs_value)
        else:
            assert np.all(init_img == 0.0), "hardware trusts the base without a frame"
            assert j == pytest.approx(1.0)
    else:
        assert np.all(init_img == 0.0) and j == pytest.approx(1.0)
        assert spy.writes[-1] is None, "a rejected base must clear the overlay"


# --------------------------------------------------------------------------
# 3. The engine wiring: default off is inert, on runs and still searches _c
# --------------------------------------------------------------------------
def test_gs_warm_start_off_never_touches_the_gs_path(monkeypatch):
    """Default off must not even build the GS forward model."""

    def _boom(*args, **kwargs):
        raise AssertionError("_gs_base_panel must not run when gs_warm_start is False")

    monkeypatch.setattr(engine, "_gs_base_panel", _boom)
    register_sim_camera()
    reset_system(seed=42)
    recorder = engine.optimize_slm_zernike_pib(_config())
    assert recorder.gs_warm_start is False


def test_gs_warm_start_on_keeps_searching_the_coefficients():
    register_sim_camera()
    reset_system(seed=42)
    recorder = engine.optimize_slm_zernike_pib(
        _config(epochs=2, gs_warm_start=True, gs_iters=12)
    )
    assert hasattr(recorder, "gs_warm_start")
    rows = list(recorder.history[1:])
    coeffs = [np.asarray(r["_c"], dtype=np.float64) for r in rows]
    assert any(not np.array_equal(a, b) for a, b in zip(coeffs[:-1], coeffs[1:])), (
        "the search must still move _c on top of a GS base"
    )
    assert all(np.isfinite(float(r["J"])) for r in rows)
