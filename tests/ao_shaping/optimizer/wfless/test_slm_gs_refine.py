"""Tests for the GS-warm-started freeform SLM square-shaping hardware loop.

The hardware path cannot be exercised without a Santec SLM and a CCD, so the
end-to-end coverage runs against ``--cam-type sim`` (the 2f-Fourier digital
twin). That still exercises the real control flow: ROI location and freezing,
the GS bake-off, settle-then-average acquisition, SPGD gradient estimation and
the phase/panel embedding.

The invariants locked here are the ones whose violation produced *plausible but
wrong* hardware behaviour during development:

* ``PIB`` must stay in ``[0, 1]`` -- read noise makes roughly half the pixels of
  a CCD frame negative, and an uncorrected ratio exceeds 1.
* the target ROI must be located once, never re-``argmax``-ed per iteration.
* the best phase must not be stored per recorder row (17.6 MB x 400 epochs).
* the GS phase must be rejected when it does not beat the flat baseline.
"""

from __future__ import annotations

import numpy as np
import pytest

from ao_shaping.algorithm.signal_processing.square_shaping import (
    power_in_bucket,
    uniformity_cv,
)
from ao_shaping.optimizer.constants import create_optimizer
from ao_shaping.optimizer.wfless._measure import locate_zero_order
from ao_shaping.optimizer.wfless.slm_gs_refine import (
    SlmGsRefineConfig,
    _bench_probe,
    _derive_target_side,
    _lr_at,
    _metrics,
    optimize_slm_gs_refine,
)
from ao_shaping.utils.image.beam_metrics import prepare_frame
from ao_shaping.utils.image.resample import upsample_bilinear_to_shape
from ao_shaping.utils.image.targets import square_mask
from ao_shaping.utils.slm.phase_embed import (
    compose_pupil_dof,
    embed_pupil_square,
    fit_exact,
    pupil_side,
)
import sys
from unittest.mock import MagicMock

# Stub the Windows-only Santec SDK so a real ``Santec`` can be constructed on
# Linux without hardware (same trick the driver-slot tests use). The overlay
# setters are pure attribute stores, so no SDK call is needed to exercise them.
sys.modules.setdefault("ao_shaping.drivers.slm.santec._slm_win", MagicMock())

from ao_shaping.drivers.slm.santec import Santec as _RealSantec
from ao_shaping.gui.utils.phase_overlay import PhaseOverlay
from ao_shaping.optimizer.wfless import slm_gs_refine as gsr


def test_pupil_phase_uses_measured_panel_center():
    panel = embed_pupil_square(np.ones((20, 20)), (80, 100), 10, (70, 50))
    assert panel[40:60, 60:80].sum() == 400
    assert panel[:30].sum() == 0
    with pytest.raises(ValueError, match="beyond"):
        embed_pupil_square(np.ones((20, 20)), (80, 100), 10, (5, 50))


def test_daheng_exposure_above_limit_rejected(monkeypatch):
    monkeypatch.setenv("AO_DAHENG_MAX_EXPOSURE_MS", "0.4")
    with pytest.raises(ValueError, match="0.4 ms"):
        SlmGsRefineConfig(exposure_time_ms=0.5)


def test_daheng_exposure_without_env_ceiling_defers_to_runtime_probe(monkeypatch):
    # The ceiling is optical-path dependent; with no env var the config must
    # not bake in a constant — the session probes the image at run time.
    monkeypatch.delenv("AO_DAHENG_MAX_EXPOSURE_MS", raising=False)
    SlmGsRefineConfig(exposure_time_ms=0.5)


def _fast_config(**overrides) -> SlmGsRefineConfig:
    """A sim config small enough to run in a few seconds."""
    base = dict(
        cam_type="sim",
        epochs=3,
        phase_grid=4,
        delta=0.4,
        lr=0.05,
        seed=7,
        beam_radius_px=24.0,
        cam_size=100,
        gs_iters=8,
        n_eval_frames=1,
        settle_wait_s=0.001,
        settle_max_wait_s=0.001,
        settle_max_discard=1,
        progress_every=1,
    )
    base.update(overrides)
    return SlmGsRefineConfig(**base)


#: 数字孪生在预算测试里缩到的面板尺寸 (h, w)。真实面板 1200x1920 的一次远场
#: FFT 要 ~0.6 GB, 而预算测试根本不需要那么大的画面。
SMALL_PANEL = (120, 192)


@pytest.fixture
def small_sim_bench(monkeypatch):
    """把数字孪生缩到 120x192, 并在测试后把进程级 system 原样还原。

    进程级 system 是**全局**的: 不还原的话, 后面的测试会拿到缩小面板的孪生,
    而它们读的仍是 1200x1920 的面板形状, 于是相位形状对不上直接报错。
    """
    import ao_shaping.drivers.sim.slm_pib_sim as sim
    from ao_shaping.optimizer.wfless import slm_gs_refine as gsr

    class _SmallSystem(sim.SimPibSystem):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("slm_shape", SMALL_PANEL)
            kwargs.setdefault("beam_w0", 40.0)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sim, "SimPibSystem", _SmallSystem)
    monkeypatch.setattr(gsr, "panel_shape_from_slm", lambda slm: SMALL_PANEL)
    saved = sim._SYSTEM  # 进程级单例, 只能这样还原
    sim.reset_system(seed=0)
    try:
        yield
    finally:
        sim._SYSTEM = saved


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


class TestSquareMask:
    def test_area_and_centering(self):
        mask = square_mask((100, 100), 50, 50, 20)
        assert mask.shape == (100, 100)
        assert mask.sum() == 400
        assert mask[50, 50] and mask[40, 40] and mask[59, 59]

    def test_clipped_at_frame_edge(self):
        mask = square_mask((50, 50), 0, 0, 20)
        assert mask.any()
        assert mask[:10, :10].all()

    def test_completely_outside_frame_is_empty(self):
        assert not square_mask((50, 50), 200, 200, 10).any()

    def test_odd_side_does_not_crash(self):
        mask = square_mask((64, 64), 32, 32, 7)
        assert mask.sum() >= 49


class TestLocateZeroOrder:
    def test_finds_argmax_not_frame_centre(self):
        frame = np.zeros((100, 100))
        # Deliberately off-centre: the 2f optical axis is NOT the frame centre.
        frame[37, 82] = 5.0
        assert locate_zero_order(frame) == (37, 82)

    def test_nan_is_ignored(self):
        frame = np.zeros((40, 40))
        frame[10, 10] = np.nan
        frame[20, 30] = 1.0
        assert locate_zero_order(frame) == (20, 30)


class TestResizeHelpers:
    def test_fit_exact_pads_and_crops(self):
        assert fit_exact(np.ones((3, 3)), (5, 5)).shape == (5, 5)
        assert fit_exact(np.ones((9, 9)), (4, 4)).shape == (4, 4)

    def test_upsample_reaches_exact_shape(self):
        for shape in ((10, 10), (24, 24), (37, 41)):
            out = upsample_bilinear_to_shape(np.arange(9, dtype=float).reshape(3, 3), shape)
            assert out.shape == shape
            assert np.isfinite(out).all()

    def test_upsample_is_identity_when_shape_matches(self):
        coarse = np.arange(16, dtype=float).reshape(4, 4)
        assert np.array_equal(upsample_bilinear_to_shape(coarse, (4, 4)), coarse)

    def test_pupil_side_has_a_floor(self):
        assert pupil_side(1.0) == 32
        assert pupil_side(450.0) == 900


# ---------------------------------------------------------------------------
# Noise handling -- the PIB > 1 defect
# ---------------------------------------------------------------------------


class TestPrepareFrame:
    def test_cv_can_exclude_a_fixed_zero_order_core(self):
        frame = np.ones((9, 9), dtype=float)
        frame[4, 4] = 20.0
        target = np.ones_like(frame, dtype=bool)
        valid = target.copy()
        valid[4, 4] = False
        score_full, pib_full, cv_full = _metrics(frame, target, 0.0, 1.0)
        score_masked, pib_masked, cv_masked = _metrics(
            frame, target, 0.0, 1.0, valid
        )
        assert cv_masked == 0.0
        assert cv_full > 0.0
        assert score_masked > score_full
        assert pib_masked == pib_full

    def test_removes_negative_read_noise(self):
        rng = np.random.default_rng(0)
        frame = rng.normal(50.0, 20.0, size=(80, 80))
        clean = prepare_frame(frame)
        assert clean.min() >= 0.0
        # The ~50 background is gone. Clipping piles the negative half onto zero,
        # so the surviving mean is a fraction of sigma rather than exactly zero.
        assert clean.mean() < 0.5 * frame.std()

    def test_removes_a_constant_pedestal(self):
        assert np.allclose(prepare_frame(np.full((40, 40), 37.0)), 0.0)

    def test_pib_stays_within_unit_interval(self):
        """Uncorrected frames give PIB > 1, which is physically impossible.

        The negative pedestal is placed deterministically rather than drawn from
        a noise distribution: whether the out-of-target sum lands negative is a
        coin flip at realistic sigma, which made a random fixture flaky.
        """
        frame = np.zeros((120, 120))
        frame[50:70, 50:70] = 100.0  # beam
        frame[:40, :40] = -12.0  # negative pedestal, entirely outside the target

        mask = square_mask(frame.shape, 60, 60, 40)
        assert power_in_bucket(frame, mask) == pytest.approx(1.923, abs=0.01)
        assert power_in_bucket(prepare_frame(frame), mask) <= 1.0

    def test_nan_is_neutralised(self):
        frame = np.full((20, 20), np.nan)
        frame[5, 5] = 2.0
        assert np.isfinite(prepare_frame(frame)).all()

    def test_metrics_are_finite_and_bounded(self):
        rng = np.random.default_rng(1)
        frame = np.zeros((60, 60))
        frame[20:40, 20:40] = 80.0
        frame += rng.normal(0.0, 4.0, size=frame.shape)
        clean = prepare_frame(frame)
        mask = square_mask(clean.shape, 30, 30, 24)
        score, pib, cv = _metrics(clean, mask, 0.5, 0.5)
        assert 0.0 <= pib <= 1.0
        assert np.isfinite(cv) and cv >= 0.0
        assert 0.0 <= score <= 1.0

    def test_uniform_beat_peaked_beat(self):
        mask = square_mask((64, 64), 32, 32, 24)
        uniform = np.zeros((64, 64))
        uniform[20:44, 20:44] = 1.0
        peaked = np.zeros((64, 64))
        peaked[32, 32] = 1.0
        assert (
            _metrics(uniform, mask, 0.5, 0.5)[0] > _metrics(peaked, mask, 0.5, 0.5)[0]
        )
        assert uniformity_cv(uniform, mask) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Phase composition
# ---------------------------------------------------------------------------


class TestPhaseComposition:
    def test_embed_places_the_pupil_at_the_panel_centre(self):
        panel = (200, 320)
        emb = embed_pupil_square(np.ones((10, 10)), panel, 20.0)
        assert emb.shape == panel
        side = pupil_side(20.0)
        assert emb.sum() == side * side
        ys, xs = np.nonzero(emb)
        assert ys.min() == (200 - side) // 2 and xs.min() == (320 - side) // 2

    def test_compose_adds_dof_to_base(self):
        panel = (120, 160)
        base = embed_pupil_square(np.zeros((8, 8)), panel, 10.0)
        dof = np.full((4, 4), 0.5)
        out = compose_pupil_dof(base, dof, panel, 10.0)
        assert out.shape == panel
        assert out.max() == pytest.approx(0.5)

    def test_compose_with_zero_dof_returns_base_unchanged(self):
        panel = (60, 80)
        base = np.zeros(panel)
        assert compose_pupil_dof(base, np.zeros((4, 4)), panel, 10.0) is base
        assert compose_pupil_dof(base, None, panel, 10.0) is base

    def test_base_is_not_mutated(self):
        panel = (60, 80)
        base = np.zeros(panel)
        before = base.copy()
        compose_pupil_dof(base, np.ones((4, 4)), panel, 10.0)
        assert np.array_equal(base, before)


class TestTargetSide:
    def test_explicit_side_is_honoured(self):
        cfg = SlmGsRefineConfig(target_side=90, side_factor=1.0)
        assert _derive_target_side(cfg, 450.0) == 90

    def test_side_factor_scales(self):
        cfg = SlmGsRefineConfig(target_side=90, side_factor=2.0)
        assert _derive_target_side(cfg, 450.0) == 180

    def test_derived_side_follows_the_documented_focal_relation(self):
        """D*f/(d_SLM*p_cam) with the bench constants.

        Both `p_cam` AND `f` are resolved values now -- the pitch is the
        measurement anchor (read from the camera model) and the focal length is
        derived from it plus the measured focal scale -- so this asserts the
        relation using the config's own resolved values instead of re-pinning
        either one as a literal here. ``cam_type="sim"`` gives a resolvable pitch
        without a camera.
        """
        cfg = SlmGsRefineConfig(cam_type="sim")
        assert cfg.camera_pixel_um > 0.0
        assert cfg.focal_length_m > 0.0
        radius = 450.0
        expected = (
            2
            * radius
            * cfg.panel_pixel_um
            * 1e-6
            * cfg.focal_length_m
            / (cfg.camera_pixel_um * 1e-6)
        )
        assert _derive_target_side(cfg, radius) == pytest.approx(
            round(expected), rel=0.01
        )

    def test_camera_pitch_comes_from_the_driver_and_focal_length_is_derived(self):
        """The pitch is the ANCHOR, and it is the **driver's** value, not ours.

        This inverts two earlier designs: deriving the pitch from a hardcoded
        125 mm lens (which put a stale 3.31 um here, implying a focal scale of
        5023 -- 33 % below the measured 7400), and later declaring 2.2 um in this
        module (which silently stayed 2.2 for the next camera). The contract now
        is: the pitch is a per-camera-model property read through
        ``drivers.ccd.pixel_size``, and the focal length follows from it plus the
        measured scale rather than from a lens somebody remembered.
        """
        from ao_shaping.optimizer.wfless.slm_gs_refine import (
            _TILT_SHIFT_SCALE_MEASURED_AT_NM,
            _TILT_SHIFT_SCALE_PX,
        )

        cfg = SlmGsRefineConfig(cam_type="sim")
        # The sim backend's pitch is the twin-optics value, i.e. the driver layer's
        # answer -- not a number this module owns.
        from ao_shaping.drivers.ccd.pixel_size import camera_pixel_size_um_for

        assert cfg.camera_pixel_um == pytest.approx(camera_pixel_size_um_for("sim"))
        assert cfg.camera_pixel_um_source == "derived: sim twin"
        assert cfg.camera_pixel_um < 2.4, "must not be the stale 3.31 um"

        # f = p_cam * d_slm * K / lambda  ->  the 125mm nominal lens to ~2%
        expected_f = (
            cfg.camera_pixel_um
            * 1e-6
            * cfg.panel_pixel_um
            * 1e-6
            * _TILT_SHIFT_SCALE_PX
            / (_TILT_SHIFT_SCALE_MEASURED_AT_NM * 1e-9)
        )
        assert cfg.focal_length_m == pytest.approx(expected_f, rel=1e-9)
        assert cfg.focal_length_m == pytest.approx(0.125, rel=0.03)

    def test_an_explicit_pitch_is_the_anchor_and_is_not_overwritten(self):
        cfg = SlmGsRefineConfig(camera_pixel_um=2.2)
        assert cfg.camera_pixel_um == pytest.approx(2.2)
        assert cfg.camera_pixel_um_source == "input"

    def test_an_unresolvable_pitch_is_not_silently_guessed(self):
        """No camera attached and none passed ⇒ 0 + ``unresolved``, never 2.2.

        Construction must not enumerate a GigE bus (``drivers/AGENTS.md``: a
        constructor may not load an SDK), so the failure is deferred to the
        session, where ``require_camera_pixel_um`` resolves it from the open
        camera or raises with the registration command.
        """
        cfg = SlmGsRefineConfig(cam_type="daheng", cam_id=99)
        assert cfg.camera_pixel_um == 0.0
        assert cfg.camera_pixel_um_source == "unresolved"
        assert cfg.focal_length_m == 0.0, "no anchor ⇒ no derived focal length"

    def test_derived_focal_length_is_wavelength_invariant(self):
        """A lens focal length cannot depend on the laser.

        The focal scale K = lambda*f/(d*p_cam) scales WITH wavelength, so a
        scale measured at one wavelength must be referred before being used at
        another. Without that, switching SLMs (1064nm vs 532nm) silently
        doubles the focal length.
        """
        reference = SlmGsRefineConfig(camera_pixel_um=2.2, slm_wavelength=1064).focal_length_m
        assert reference > 0.0
        for lam in (1064.0, 532.0, 780.0):
            cfg = SlmGsRefineConfig(camera_pixel_um=2.2, slm_wavelength=lam)
            assert cfg.focal_length_m == pytest.approx(reference, rel=1e-9)

    def test_explicit_focal_length_is_respected_not_overwritten(self):
        cfg = SlmGsRefineConfig(focal_length_m=0.125)
        assert cfg.focal_length_m == 0.125
        assert cfg._focal_length_pinned is True

    def test_wavelength_zero_asks_the_device_then_falls_back(self):
        """0 means "ask the device", and math must never see a 0 wavelength."""
        from ao_shaping.drivers.slm.factory import sync_device_wavelength

        class Reports532:
            wavelength = 532

        class ReportsNothing:
            pass

        cfg = SlmGsRefineConfig()
        assert cfg.slm_wavelength == 0
        sync_device_wavelength(cfg, Reports532())
        assert cfg.slm_wavelength == 532

        silent = SlmGsRefineConfig()
        sync_device_wavelength(silent, ReportsNothing())
        assert silent.slm_wavelength > 0, "must not leave 0 for the GS math"

        pinned = SlmGsRefineConfig(slm_wavelength=1064)
        sync_device_wavelength(pinned, Reports532())
        assert pinned.slm_wavelength == 1064, "an explicit wavelength must win"

    def test_bench_probe_refuses_an_unsynced_wavelength(self):
        """A 0 wavelength must fail loudly, never build a zero-pitch far field."""
        unsynced = SlmGsRefineConfig(camera_pixel_um=2.2)
        assert unsynced.slm_wavelength == 0
        with pytest.raises(ValueError, match="slm_wavelength"):
            _bench_probe(unsynced, 300.0)

    def test_bench_probe_refuses_an_unresolved_pitch(self):
        """An unknown camera backend leaves the focal length undetermined."""
        no_pitch = SlmGsRefineConfig(slm_wavelength=1064, cam_type="unknown-backend")
        assert no_pitch.camera_pixel_um == 0.0
        assert no_pitch.focal_length_m == 0.0
        with pytest.raises(ValueError, match="focal_length_m"):
            _bench_probe(no_pitch, 300.0)

    def test_bench_probe_builds_a_usable_grid_once_both_are_known(self):
        synced = SlmGsRefineConfig(slm_wavelength=1064, camera_pixel_um=2.2)
        probe = _bench_probe(synced, 300.0)
        assert probe.far_field_pixel_size > 0.0
        assert probe.focal_length > 0.0

    def test_never_degenerate(self):
        assert _derive_target_side(SlmGsRefineConfig(target_side=1), 10.0) >= 3

    def test_mm_side_converts_through_the_camera_pitch(self):
        """1 mm of sensor is ``1000 / p_cam`` pixels -- the operator's own unit.

        The bench sizes are quoted in millimetres on the sensor, so ``--target-side-mm``
        lets the operator say that directly; converting it here keeps the single
        ``target_side`` field (camera pixels) as the only thing the stages see.
        """
        cfg = SlmGsRefineConfig(target_side_mm=1.5, camera_pixel_um=2.5)
        assert _derive_target_side(cfg, 450.0) == round(1.5 * 1000.0 / 2.5)

    def test_mm_side_works_without_a_camera(self):
        """The conversion reads the camera *model* configuration, not a device."""
        cfg = SlmGsRefineConfig(target_side_mm=2.0, cam_type="sim")
        assert cfg.spgd_enabled is False
        assert _derive_target_side(cfg, 450.0) == round(2.0 * 1000.0 / cfg.camera_pixel_um)

    def test_mm_and_pixel_side_are_mutually_exclusive(self):
        with pytest.raises(ValueError, match="target_side_mm"):
            SlmGsRefineConfig(target_side=90, target_side_mm=1.5)


class TestLearningRate:
    def test_auto_lr_tracks_delta(self):
        cfg = SlmGsRefineConfig(epochs=10, delta=0.4, lr=0.0)
        assert _lr_at(cfg, 0) == pytest.approx(0.06)

    def test_explicit_lr_wins(self):
        cfg = SlmGsRefineConfig(epochs=10, delta=0.4, lr=0.5)
        assert _lr_at(cfg, 0) == pytest.approx(0.5)

    def test_cosine_decays_and_respects_floor(self):
        cfg = SlmGsRefineConfig(epochs=100, delta=0.4, lr=0.0, lr_min_ratio=0.1)
        first, last = _lr_at(cfg, 0), _lr_at(cfg, 99)
        assert last < first
        assert last == pytest.approx(0.06 * 0.1, rel=1e-6)

    def test_static_schedule_is_flat(self):
        cfg = SlmGsRefineConfig(epochs=100, delta=0.4, lr_schedule="static")
        assert _lr_at(cfg, 0) == _lr_at(cfg, 99)


class TestOptimizerFactory:
    @pytest.mark.parametrize("kind", ["adam", "adamw", "adamod", "sgd", "unknown"])
    def test_every_kind_yields_a_working_optimizer(self, kind):
        opt = create_optimizer(kind, 16, 0.1)
        step = opt.update(np.ones(16))
        assert np.asarray(step).shape == (16,)
        assert np.isfinite(np.asarray(step, dtype=float)).all()


# ---------------------------------------------------------------------------
# GS-only run (``epochs=0``): shape and send, claim no detector
# ---------------------------------------------------------------------------


class TestGsOnlyRun:
    """``epochs=0`` is the default: the phase goes out, no camera is opened.

    That ordering is the whole point -- the panel is shared and the detector may
    belong to another experiment, so "look at the GS shape" must not cost a
    camera session.
    """

    def test_the_default_is_gs_only(self):
        assert SlmGsRefineConfig().epochs == 0
        assert SlmGsRefineConfig().spgd_enabled is False
        assert _fast_config().spgd_enabled is True

    def test_gs_only_run_sends_the_phase_without_opening_a_camera(
        self, small_sim_bench, monkeypatch
    ):
        import ao_shaping.optimizer.wfless.slm_gs_refine as module

        def _no_camera(_config):
            raise AssertionError("epochs=0 must not open a camera")

        monkeypatch.setattr(module, "open_camera", _no_camera)

        rec = optimize_slm_gs_refine(_fast_config(epochs=0))

        # Nothing was measured, so there is no composite and no history row: every
        # history column is a measured quantity.
        assert rec.history == []
        assert np.isnan(rec.best_score)
        assert rec.epochs_executed == 0
        # The run's product is the phase: computed, embedded and written.
        assert rec.best_phase is not None
        assert rec.best_phase.shape == SMALL_PANEL
        assert np.isfinite(rec.best_phase).all()
        assert rec.best_stage == "gs"

    def test_gs_only_without_a_gs_warm_start_fails_loudly(self, small_sim_bench):
        """No detector and no GS means there is nothing to send -- say so."""
        with pytest.raises(ValueError, match="epochs=0"):
            optimize_slm_gs_refine(_fast_config(epochs=0, gs_warm_start=False))


# ---------------------------------------------------------------------------
# End-to-end (simulated hardware)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestEndToEndSim:
    def test_pipeline_produces_a_valid_recorder(self):
        rec = optimize_slm_gs_refine(_fast_config())

        assert len(rec.history) >= 2
        assert all("score" in row for row in rec.history)

        stages = [row["stage"] for row in rec.history]
        assert stages[0] == "flat"
        assert "gs" in stages
        assert set(stages) <= {"flat", "gs", "refine"}

        scores = [row["score"] for row in rec.history]
        assert all(np.isfinite(scores))
        assert max(scores) == pytest.approx(rec.get_best_iter()[1][1])

    def test_pib_never_exceeds_one(self):
        rec = optimize_slm_gs_refine(_fast_config(epochs=4))
        for row in rec.history:
            assert 0.0 <= row["pib"] <= 1.0, f"PIB out of range: {row['pib']}"
            assert np.isfinite(row["cv"])

    def test_best_phase_and_frame_are_attached_not_stored_per_row(self):
        rec = optimize_slm_gs_refine(_fast_config())

        assert rec.best_phase is not None
        assert rec.best_phase.shape == (1200, 1920)
        assert np.isfinite(rec.best_phase).all()
        assert rec.best_frame is not None
        assert rec.best_frame.ndim == 2

        # The memory defect: no row may carry a full panel array.
        assert all("phase" not in row for row in rec.history)
        assert all(not isinstance(row.get("cv"), np.ndarray) for row in rec.history)

    def test_debug_records_each_measured_frame_and_display_phase(self, tmp_path):
        from ao_shaping.utils.io.file import save_recorder_debug_artifacts

        rec = optimize_slm_gs_refine(_fast_config(epochs=1, record_debug=True))
        assert {row["stage"] for row in rec.history} == {"flat", "gs", "refine"}
        assert [row["_epoch"] for row in rec.history] == list(range(len(rec.history)))
        for row in rec.history:
            assert row["_img"].ndim == 2
            assert row["_phase"].shape == (1200, 1920)
            assert row["_phase"].dtype == np.uint16
            if row["stage"] == "refine":
                for side in ("pos", "neg"):
                    assert row[f"_img_{side}"].shape == row["_img"].shape
                    assert row[f"_phase_{side}"].shape == row["_phase"].shape
                selected = "pos" if row["pos"] >= row["neg"] else "neg"
                assert row["_img"] is row[f"_img_{selected}"]
                assert row["_phase"] is row[f"_phase_{selected}"]

        png = save_recorder_debug_artifacts(
            rec,
            root_dir=str(tmp_path),
            subdir_prefix="slm_gs_refine",
            scalar_keys=("score", "pib", "cv"),
            img_keys=(
                "_img",
                "_phase",
                "_img_pos",
                "_phase_pos",
                "_img_neg",
                "_phase_neg",
            ),
            json_payload={"record_debug": True},
        )
        assert png.exists()
        assert png.with_suffix(".pkl").exists()
        assert png.with_suffix(".json").exists()
        import pickle

        with png.with_suffix(".pkl").open("rb") as artifact:
            saved = pickle.load(artifact)
        assert len(saved) == len(rec.history)
        assert all(
            key in saved[max(saved)]
            for key in ("_img_pos", "_img_neg", "_phase_pos", "_phase_neg")
        )

    def test_roi_is_frozen_at_the_flat_baseline(self):
        """Every row must share the one ROI located on the unshaped frame."""
        rec = optimize_slm_gs_refine(_fast_config(epochs=4))
        cy = {row["cy"] for row in rec.history if "cy" in row}
        cx = {row["cx"] for row in rec.history if "cx" in row}
        assert len(cy) == 1 and len(cx) == 1

    def test_phases_stay_raw_unwrapped_radians(self):
        """The raw-only contract: the generator must not wrap to 2*pi."""
        rec = optimize_slm_gs_refine(_fast_config(gs_iters=0, gs_warm_start=False))
        assert rec.best_phase is not None
        assert np.abs(rec.best_phase).max() < 4.0 * np.pi

    def test_gs_bakeoff_rejects_a_losing_warm_start(self):
        """A mis-calibrated bench model must not be able to hurt the run."""
        cfg = _fast_config(gs_warm_start=True, gs_iters=6, epochs=1)
        rec = optimize_slm_gs_refine(cfg)
        by_stage = {row["stage"]: row["score"] for row in rec.history}
        assert "gs" in by_stage
        best = max(row["score"] for row in rec.history)
        if by_stage["gs"] <= by_stage["flat"]:
            # GS lost the bake-off, so the run must not have started from it.
            assert rec.best_stage != "gs" or best > by_stage["flat"]
        else:
            assert best >= by_stage["gs"]

    def test_disabling_gs_skips_the_stage(self):
        rec = optimize_slm_gs_refine(_fast_config(gs_warm_start=False, gs_iters=0))
        assert "gs" not in {row["stage"] for row in rec.history}

    def test_early_stop_triggers(self):
        """A reachable early-stop score must cut the epoch budget short.

        ``early_stop_score=0`` means *run every epoch* (see the config
        docstring), so a budget of 50 with that value never exercises the
        early stop -- it only asserts that the run does not exceed its own
        budget, which is true by construction. This sim config scores about
        0.42 (flat 0.4209), so 0.30 is below it with a wide margin: the run
        must break after the first refine epoch.
        """
        rec = optimize_slm_gs_refine(_fast_config(epochs=5, early_stop_score=0.30))
        refine_rows = [r for r in rec.history if r["stage"] == "refine"]
        assert len(refine_rows) < 5, "the early stop did not cut the budget"

    def test_callback_is_invoked_per_refine_epoch(self):
        seen: list[int] = []
        optimize_slm_gs_refine(
            _fast_config(epochs=3, callback=lambda e, s: seen.append(e))
        )
        assert seen == [0, 1, 2]

    def test_run_is_approximately_reproducible(self):
        """Only the perturbation stream is seeded; measurements carry device noise.

        Two same-seed runs disagree at the ~1e-3 level *at the flat baseline*,
        before any optimisation happens, because the far-field read-out adds
        noise on every frame. Exact run-to-run equality is therefore not a
        property this optimizer can have -- on hardware the noise is irreducible
        -- so the seed pins the SPGD perturbations and nothing more.
        """
        a = optimize_slm_gs_refine(_fast_config(epochs=3, seed=11))
        b = optimize_slm_gs_refine(_fast_config(epochs=3, seed=11))
        scores_a = [r["score"] for r in a.history]
        scores_b = [r["score"] for r in b.history]
        assert len(scores_a) == len(scores_b)
        assert scores_a == pytest.approx(scores_b, abs=0.05)
        # The control flow is deterministic; only the measurements are not.
        assert [r["stage"] for r in a.history] == [r["stage"] for r in b.history]

    def test_perturbation_stream_is_seed_determined(self):
        """The seeded stream drives the SPGD signs; it must be exact."""
        draws = [
            np.random.default_rng(11).choice(np.array([-1.0, 1.0]), size=16)
            for _ in range(2)
        ]
        assert np.array_equal(draws[0], draws[1])

    def test_devices_are_closed_after_the_run(self, monkeypatch):
        from ao_shaping.drivers.sim import slm_pib_sim

        closed = []
        original = slm_pib_sim.SimPibCCD.close

        def spy(self, *a, **kw):
            closed.append(True)
            return original(self, *a, **kw)

        monkeypatch.setattr(slm_pib_sim.SimPibCCD, "close", spy)
        optimize_slm_gs_refine(_fast_config(epochs=1))
        assert closed

    def test_time_budget_cuts_the_run_short(self, small_sim_bench):
        """预算极小 ⇒ 精化提前收工, 但仍留下一份可用的最佳相位。

        「一次扫描不超过 10 分钟」这条约束必须由配置保证, 而不是靠掐表掐进程,
        所以截断必须是**提前收工**而不是崩溃, 而且已经拿到的最佳相位不能丢。
        """
        rec = optimize_slm_gs_refine(_fast_config(epochs=5, time_budget_s=1e-6))

        assert rec.epochs_executed < 5
        assert rec.stopped_on_budget is True
        assert rec.best_phase is not None
        assert rec.best_phase.shape == SMALL_PANEL
        assert np.isfinite(rec.best_phase).all()
        # 记录器里能看出实际跑了多少 epoch: 精化行数与计数一致。
        refine_rows = [r for r in rec.history if r["stage"] == "refine"]
        assert len(refine_rows) == rec.epochs_executed

    def test_generous_budget_runs_every_epoch(self, small_sim_bench):
        rec = optimize_slm_gs_refine(_fast_config(epochs=3, time_budget_s=3600.0))

        assert rec.epochs_executed == 3
        assert rec.stopped_on_budget is False

    def test_negative_time_budget_is_rejected(self):
        with pytest.raises(ValueError, match="time_budget_s"):
            SlmGsRefineConfig(time_budget_s=-1.0)

    def test_hardware_window_centers_on_full_frame_peak(self, monkeypatch):
        from ao_shaping.optimizer.wfless import slm_gs_refine as module
        from ao_shaping.utils.io.file import Recorder

        frame = np.zeros((200, 220), dtype=np.float64)
        frame[102, 117] = 100.0
        monkeypatch.setattr(module, "sync_device_wavelength", lambda *_: None)
        monkeypatch.setattr(module, "panel_shape_from_slm", lambda *_: (80, 80))
        monkeypatch.setattr(
            module, "display_and_average", lambda *_args, **_kwargs: frame
        )
        monkeypatch.setattr(
            module, "open_camera", lambda *_args, **_kwargs: CameraStub()
        )

        class PanelHandle:
            """Minimal hardware-like SLM handle: it accepts a phase to display.

            The session now writes the GS phase **before** it asks for the camera,
            so the handle has to take a panel write even though this test only
            cares about where the ROI window lands.
            """

            def create_phase_from_array(self, phase):
                return np.zeros(np.asarray(phase).shape, dtype=np.uint16)

            def display_data(self, gray, memory_number=None):
                pass

        class CameraStub:
            def reset_exposure_time(self, time_ms: float) -> float:
                return float(time_ms)

            def get_numpy_image(self, n_sample: int):
                # Dark raw frame: the ceiling probe walks its whole ladder
                # without saturating and returns a generous ceiling.
                return np.full((16, 16), 10, dtype=np.uint8)

            def reset_window(self, *, center, size):
                assert center == (117, 102)
                assert size == (100, 100)
                raise RuntimeError("window configured")

        with pytest.raises(RuntimeError, match="window configured"):
            module._run_gs_refine_session(
                # ``camera_pixel_um`` keeps the pitch an input: the point of this
                # test is the ROI window, not pitch resolution from a camera model.
                # ``slm_wavelength`` likewise stands in for the device read that
                # ``sync_device_wavelength`` is stubbed out of here (0 leaves the
                # far-field pitch undefined and the target side cannot be derived).
                _fast_config(
                    cam_type="daheng", camera_pixel_um=3.45, slm_wavelength=1064
                ),
                PanelHandle(),
                np.random.default_rng(1),
                Recorder(mark="score", mode="max"),
            )


# ---------------------------------------------------------------------------
# issue #140: the persisted best_phase must be the convergence point (dof),
# not the winning random ±delta probe.
# ---------------------------------------------------------------------------


def test_best_phase_is_convergence_point_not_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The saved best phase is the un-perturbed dof, not the ±delta probe.

    Drives ``_run_gs_refine_session`` offline (sim camera, stubbed
    ``display_and_average``/``_metrics``/``make_optimizer``) with a *deterministic*
    score landscape: the winning ±delta probe of the final epoch scores 0.8 while
    the un-perturbed dof of the same epoch scores 0.95 (the global max). The old
    The old code would persist the 0.8 probe; the fix must persist the 0.95 dof phase.
    """
    from types import SimpleNamespace

    import ao_shaping.optimizer.wfless.slm_gs_refine as module
    from ao_shaping.utils.io.file import Recorder
    from ao_shaping.utils.slm.phase_embed import compose_pupil_dof

    # Deterministic per-measurement score: call index -> score.
    # 0: flat, then per epoch {pos, neg, dof}: 1..3 (e0), 4..6 (e1), 7..9 (e2).
    # The final epoch: winning pos probe = 0.80, un-perturbed dof = 0.95 (max).
    score_map = [0.50, 0.40, 0.35, 0.45, 0.60, 0.55, 0.70, 0.80, 0.75, 0.95]
    calls: list[np.ndarray] = []

    def fake_display_and_average(cam, slm, phase, **kwargs):
        idx = len(calls)
        calls.append(np.array(phase, copy=True))
        frame = np.full((32, 32), 1.0 + score_map[idx])
        if idx == 0:  # give locate_zero_order a clean centre peak
            frame[16, 16] += 10.0
        return frame

    def fake_metrics(frame, mask, w_pib, w_unif, cv_mask=None):
        return (float(frame.flat[0]) - 1.0, 0.0, 0.0)

    class _FixedStep:
        def __init__(self, kind, dim, lr=1.0) -> None:
            self.dim = dim
            self.lr = lr

        def update(self, grad):
            # The loop applies ``dof = dof - update(grad)``, so dof *drops* by
            # 0.2 per epoch: 0 -> -0.2 -> -0.4 at the epoch-2 (dof) measurement.
            return np.full(self.dim, 0.2)

    monkeypatch.setattr(module, "display_and_average", fake_display_and_average)
    monkeypatch.setattr(module, "_metrics", fake_metrics)
    monkeypatch.setattr(module, "make_optimizer", _FixedStep)
    monkeypatch.setattr(module, "_gs_pupil_phase", lambda *a, **k: None)

    config = SlmGsRefineConfig(
        epochs=3,
        seed=1234,
        target_side=8,
        phase_grid=2,
        delta=0.35,
        confirm_best=False,
        gs_warm_start=False,
        cam_type="sim",
        slm_wavelength=532,
        beam_radius_px=8.0,
    )
    slm_stub = SimpleNamespace(Panel_Res=(64, 48))  # panel_shape -> (48, 64)
    recorder = module._run_gs_refine_session(
        config,
        slm_stub,
        np.random.default_rng(config.seed),
        Recorder(mark="score", mode="max"),
    )

    # The winning probe of epoch 2 (pos) is NOT what gets persisted.
    # Reproduce the rng draw sequence to rebuild that probe's phase.
    rng = np.random.default_rng(config.seed)
    deltas = [rng.choice(np.array([-1.0, 1.0]), size=4) * 0.35 for _ in range(3)]
    # dof drops 0.2/epoch (dof = dof - update), so at the epoch-2 measurement
    # the un-perturbed convergence point is -0.4, NOT a ±delta probe.
    dof_final = np.full(4, -0.4)
    panel = (48, 64)
    center = (32, 24)
    base = np.zeros(panel)
    probe_win = compose_pupil_dof(base, (dof_final + deltas[2]).reshape(2, 2), panel, 8.0, center)
    probe_lose = compose_pupil_dof(base, (dof_final - deltas[2]).reshape(2, 2), panel, 8.0, center)
    expected = compose_pupil_dof(base, dof_final.reshape(2, 2), panel, 8.0, center)

    # (1) persisted best is the convergence point, bitwise
    np.testing.assert_array_equal(recorder.best_phase, expected)
    # (2) and it is neither of the two ±delta probes of the final epoch
    assert not np.allclose(recorder.best_phase, probe_win)
    assert not np.allclose(recorder.best_phase, probe_lose)
    # (3) the dof score is logged in its own column and drove the best
    refine_rows = [r for r in recorder.history if r["stage"] == "refine"]
    assert len(refine_rows) == 3
    assert all("dof_score" in r and "dof_timestamp_utc" in r for r in refine_rows)
    best_row = max(refine_rows, key=lambda r: r["dof_score"])
    assert best_row["dof_score"] == pytest.approx(0.95)
    assert best_row["score"] == pytest.approx(0.80)  # probe column is separate
    # (4) best_frame rides on the dof measurement, not the probe
    assert float(recorder.best_frame.flat[0]) - 1.0 == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# Send-pipeline overlay on the optimizer's own SLM handle (driver slot)
# ---------------------------------------------------------------------------
#
# The closed-loop optimizer opens its *own* bare SLM (``open_slm``), which is a
# different handle from the GUI session's SLM. The overlay must therefore ride
# the ``config.send_overlay`` field and be applied to that freshly-opened handle
# (driver slot on a real Santec; no-op on a sim SLM lacking the setters). These
# tests stop the run immediately after ``open_slm`` + the apply line, by
# returning a controlled handle from ``open_slm`` and raising a sentinel from
# ``open_camera``.


class _OverlaySentinel(Exception):
    """Sentinel raised by the stub ``open_camera`` to stop the run after the
    overlay has been applied to the SLM handle."""


class _BareHandle:
    """A bare driver-like handle exposing the overlay setter slots."""

    def __init__(self) -> None:
        self._phase = None
        self._base = None

    def set_phase_overlay(self, phase_rad):
        self._phase = phase_rad

    def set_base_phase(self, phase_gray):
        self._base = phase_gray

    def get_phase_overlay(self):
        return self._phase

    def get_base_phase(self):
        return self._base

    def close(self):
        pass


class _SimLikeHandle:
    """A sim-like handle with *no* overlay setters (like ``SimSLMPib``)."""

    def __init__(self) -> None:
        self.close_called = False

    def close(self):
        self.close_called = True


def _defo_panel() -> np.ndarray:
    return np.array([[0.0, 0.3], [0.3, 0.0]])


def _base_panel() -> np.ndarray:
    return np.array([[10, 20], [20, 30]], dtype=np.uint16)


def _run_until_overlay_applied(cfg, monkeypatch, slm_handle):
    """Run ``optimize_slm_gs_refine`` and stop right after the apply line.

    The apply line runs before the SLM is opened (and now before the camera is
    requested), so the sentinel sits on ``open``: a handle with no ``open`` of
    its own gets one for the duration of the run.

    Returns the handle that ``open_slm`` handed to the optimizer (the same
    object the apply line wrote to).
    """

    def _fake_open_slm(_config):
        return slm_handle

    def _fake_open_camera(_config):
        raise _OverlaySentinel()

    def _stop(*_args, **_kwargs):
        raise _OverlaySentinel()

    monkeypatch.setattr(gsr, "open_slm", _fake_open_slm)
    monkeypatch.setattr(gsr, "open_camera", _fake_open_camera)
    monkeypatch.setattr(slm_handle, "open", _stop, raising=False)
    with pytest.raises(_OverlaySentinel):
        gsr.optimize_slm_gs_refine(cfg)
    return slm_handle


def test_optimizer_applies_send_overlay_to_its_own_handle(monkeypatch):
    """A real Santec driver handle gets its driver slots written from config."""
    handle = _RealSantec(slm_number=1)  # real driver; SDK stubbed, never opened
    cfg = _fast_config()
    cfg.send_overlay = PhaseOverlay(_defo_panel(), _base_panel())
    _run_until_overlay_applied(cfg, monkeypatch, handle)
    # The driver slots on the optimizer's own handle were populated from config.
    np.testing.assert_array_equal(handle.get_phase_overlay(), _defo_panel())
    np.testing.assert_array_equal(handle.get_base_phase(), _base_panel())


def test_optimizer_overlay_none_leaves_bare_handle_untouched(monkeypatch):
    """``send_overlay=None`` (CLI default) leaves the driver slots empty."""
    handle = _BareHandle()
    cfg = _fast_config()
    cfg.send_overlay = None
    _run_until_overlay_applied(cfg, monkeypatch, handle)
    assert handle.get_phase_overlay() is None
    assert handle.get_base_phase() is None


def test_optimizer_overlay_is_a_noop_for_a_sim_like_handle(monkeypatch):
    """A sim-like handle lacking the setters is left alone (bit-identical sim)."""
    handle = _SimLikeHandle()
    cfg = _fast_config()
    cfg.send_overlay = PhaseOverlay(_defo_panel(), _base_panel())
    # Must not raise, even though the handle has no overlay setters.
    _run_until_overlay_applied(cfg, monkeypatch, handle)
    # Sim path must not have been disturbed; cleanup still closed the handle.
    assert handle.close_called
