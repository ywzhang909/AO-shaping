"""``PhysicalForwardFit`` vs ``FrozenDefocusForward`` under both panel layouts.

Issue: ``PhysicalForwardFit`` only knew the historical ``"control_grid"``
interpretation (the command array already spans the full 1920 px panel at
``PANEL_PITCH_PX / grid_size`` px per sample).  The upload path actually
center-pads / center-crops (``WavefrontCorrection.resize_to_panel``), and the
frozen forward gained ``command_panel_layout`` for that.  This suite pins the
fitter side:

* both classes agree element-wise for ``layout in {control_grid, center_padded}``,
  ``phase_sign in {+1, -1}``, a non-zero defocus/carrier and ``grid in {640, 1920}``;
* the model grid is decoupled from the command shape (a 1920 command can be
  predicted on a 640 grid and vice versa);
* the correct layout fits synthetic data whose residual the wrong layout cannot.

The fitter is handed the frozen forward's sampled ``z4`` through ``basis_arrays``
(``fitter.z4 = frozen.z4``): the equivalence under test is the shared layout /
gain / registration / grid math, not the fitter's own control-grid Zernike basis.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

#: A real fitted panel -> camera map (same as test_defocus_forward_core).
RAMP_MATRIX = ((465.146, 7174.691), (-7533.176, -30.278))
ORIGIN_XY = (1360.0, 1020.0)
AMPLITUDE_CENTER = (960.0, 600.0)
DEFOCUS_DIOPTER = 0.35
CAMERA_H = CAMERA_W = 10


def _camera_xy() -> np.ndarray:
    xs = np.linspace(1330.0, 1390.0, CAMERA_W)
    ys = np.linspace(985.0, 1035.0, CAMERA_H)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([xx, yy], axis=-1)


def _command(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Batched (1, h, w) command: noise + a non-zero carrier ramp.

    The ramp stands in for the saved carrier (a non-zero ``載波``), so the
    equivalence also exercises a non-flat command that the center-pad step moves.
    """
    h, w = shape
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    ramp = 0.0007 * xx + 0.0004 * yy
    return (rng.standard_normal((1, h, w)) * 0.3 + ramp).astype(np.float32)


def _frozen(
    grid: int,
    layout: str,
    fft_size: int,
    width: tuple[float, float],
    *,
    phase_gain: float = 1.0,
    registration_scale: float = 1.0,
    phase_sign: float = 1.0,
):
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        FrozenDefocusParameters,
    )

    params = FrozenDefocusParameters(
        defocus_diopter=DEFOCUS_DIOPTER,
        origin_xy=ORIGIN_XY,
        amplitude_center_xy=AMPLITUDE_CENTER,
        amplitude_width_xy=width,
        residual_noll_radians={},
        gain=1.0,
        background=0.0,
        sigma_ccd_px=0.0,
        ramp_matrix=RAMP_MATRIX,
        fft_size=fft_size,
        pixel_samples=1,
        grid_size=grid,
        phase_gain=phase_gain,
        registration_scale=registration_scale,
        command_panel_layout=layout,
        phase_sign=phase_sign,
    )
    return FrozenDefocusForward(params, _camera_xy(), device="cpu")


def _fitter(
    command: np.ndarray,
    grid: int,
    layout: str,
    fft_size: int,
    *,
    phase_sign: float,
    phase_gain: float = 1.0,
    registration_scale: float = 1.0,
) -> Any:
    from ao_shaping.algorithm.signal_processing.physical_forward_fit import (
        PhysicalForwardFit,
    )

    batch = command.shape[0]
    images = np.zeros((batch, CAMERA_H, CAMERA_W), dtype=np.float32)
    train = np.ones((batch, CAMERA_H, CAMERA_W), dtype=bool)
    return PhysicalForwardFit(
        command,
        images,
        _camera_xy(),
        RAMP_MATRIX,
        DEFOCUS_DIOPTER,
        train,
        AMPLITUDE_CENTER,
        initial_defocus=DEFOCUS_DIOPTER,
        fft_size=fft_size,
        pixel_samples=1,
        phase_sign=phase_sign,
        phase_gain=phase_gain,
        registration_scale=registration_scale,
        grid_size=grid,
        command_panel_layout=layout,
    )


def _twins(
    grid: int,
    layout: str,
    command_shape: tuple[int, int],
    phase_sign: float,
    *,
    phase_gain: float = 1.0,
    registration_scale: float = 1.0,
    seed: int = 20261203,
):
    import torch

    command = _command(command_shape, seed)
    ft = grid * 2 if grid <= 704 else grid + 128  # even >= grid, keeps memory sane
    fft_size = ft if ft % 2 == 0 else ft + 1
    fitter = _fitter(
        command,
        grid,
        layout,
        fft_size,
        phase_sign=phase_sign,
        phase_gain=phase_gain,
        registration_scale=registration_scale,
    )
    # Self-calibrate the frozen width to the fitter's exp(log(260)) recovery.
    recovered = fitter.log_width.exp().detach()
    width = (float(recovered[0]), float(recovered[1]))
    frozen = _frozen(
        grid,
        layout,
        fft_size,
        width,
        phase_gain=phase_gain,
        registration_scale=registration_scale,
        phase_sign=phase_sign,
    )
    # The fitter must use the very same z4 the frozen forward sampled.
    fitter.z4 = torch.tensor(frozen.z4.detach().cpu().numpy(), dtype=torch.float32)
    with torch.no_grad():
        expected = frozen.predict(command).numpy()
        actual = fitter.prediction().numpy()
    return expected, actual


#: Element-wise agreement for the parameter sweep below. The twins run the same
#: float32 operations in one process, so the expected residual is 0.0; the small
#: bound only guards against a future reordering of the shared math.
EQUIV_ABS_TOL = 1e-6


@pytest.mark.parametrize(
    ("grid", "layout", "command_shape"),
    [
        (640, "control_grid", (640, 640)),
        (640, "center_padded", (1920, 1920)),
        (640, "center_padded", (480, 480)),
        (1920, "control_grid", (1920, 1920)),
        (1920, "center_padded", (1920, 1920)),
    ],
)
@pytest.mark.parametrize("phase_sign", [1.0, -1.0])
def test_layout_equivalence(
    grid: int, layout: str, command_shape: tuple[int, int], phase_sign: float
) -> None:
    expected, actual = _twins(grid, layout, command_shape, phase_sign)
    assert expected.shape == actual.shape == (1, CAMERA_H, CAMERA_W)
    diff = np.abs(expected - actual)
    assert diff.max() <= EQUIV_ABS_TOL, (
        f"grid={grid} layout={layout} command={command_shape} sign={phase_sign}: "
        f"max abs diff {diff.max():.3e} > {EQUIV_ABS_TOL:.1e}"
    )


def test_gain_and_registration_scale_equivalence() -> None:
    """Non-identity command gain / magnification must match too."""
    expected, actual = _twins(
        640,
        "center_padded",
        (1920, 1920),
        -1.0,
        phase_gain=0.22,
        registration_scale=1.31,
        seed=7,
    )
    assert np.abs(expected - actual).max() <= EQUIV_ABS_TOL


def test_wrong_layout_residual_is_much_worse() -> None:
    """Synthetic recovery: the frozen truth is center-padded; control_grid misses."""
    import torch

    grid, fft_size = 320, 512
    command = _command((grid, grid), seed=99)
    fitter_width = _fitter(
        command,
        grid,
        "center_padded",
        fft_size,
        phase_sign=1.0,
        phase_gain=0.7,
        registration_scale=1.15,
    )
    recovered = fitter_width.log_width.exp().detach()
    width = (float(recovered[0]), float(recovered[1]))
    truth = _frozen(
        grid, "center_padded", fft_size, width, phase_gain=0.7, registration_scale=1.15
    )
    with torch.no_grad():
        images = truth.predict(command).numpy()
    energy = float(np.mean(images**2))

    def _mse(layout: str) -> float:
        model = _fitter(
            command,
            grid,
            layout,
            fft_size,
            phase_sign=1.0,
            phase_gain=0.7,
            registration_scale=1.15,
        )
        model.z4 = torch.tensor(truth.z4.detach().cpu().numpy(), dtype=torch.float32)
        with torch.no_grad():
            predicted = model.prediction().numpy()
        return float(np.mean((predicted - images) ** 2))

    mse_correct = _mse("center_padded")
    mse_wrong = _mse("control_grid")
    assert mse_correct <= 1e-6 * max(energy, 1.0)
    assert mse_wrong > 100.0 * max(mse_correct, 1e-9)
    assert mse_wrong > 1e-3 * energy


def test_center_padded_crops_a_1920_command_to_the_1200_row_panel() -> None:
    """The delivered 1200 rows are ``arr[360:1560]`` — the driver's crop."""
    import torch

    from ao_shaping.algorithm.signal_processing.defocus_forward_core import (
        center_padded_control_grid,
    )

    size = 1920
    command = torch.arange(size * size, dtype=torch.float32).reshape(1, size, size)
    delivered = center_padded_control_grid(torch, command, size)
    # pitch == 1 for size == PANEL_PITCH_PX, so model row i is panel row i and the
    # crop offset is (1920 - 1200) // 2 == 360.
    assert np.array_equal(delivered[0, :1200].numpy(), command[0, 360:1560].numpy())
    # Rows past the 1200-row panel are outside the illuminated region.
    assert delivered.shape == (1, size, size)


def test_high_frequency_command_is_delivered_1_to_1_at_1920() -> None:
    """A 1 px checkerboard survives ``center_padded`` unchanged at 1920.

    This is the reason the control grid was raised to ``PANEL_PITCH_PX``: on the
    640 grid ``center_padded_control_grid`` samples at ``1920 / 640 == 3`` px
    per command pixel (``pitch != 1``), so a command feature finer than 3 px is
    under-sampled — its high-frequency content can fold.  At ``size == 1920``
    the pitch is exactly 1, so every command pixel maps to one panel pixel and
    the full-band content is reproduced pixel-for-pixel, no aliasing.
    """
    import torch

    from ao_shaping.algorithm.signal_processing.defocus_forward_core import (
        center_padded_control_grid,
    )

    size = 1920
    yy, xx = torch.meshgrid(
        torch.arange(size), torch.arange(size), indexing="ij"
    )
    checker = ((yy + xx) % 2).to(torch.float32)  # 1 px checkerboard, full band.
    command = checker.reshape(1, size, size)

    delivered = center_padded_control_grid(torch, command, size)
    # pitch == 1: the delivered top panel rows are the exact command crop, so the
    # checkerboard is reproduced pixel-for-pixel (no 3 px under-sampling/smear).
    # (Rows >= 1200 are the bottom strip sampled past the panel; the illumination
    # mask is applied later, by ``panel_grid`` in ``FrozenDefocusForward.predict``.)
    assert np.array_equal(delivered[0, :1200].numpy(), command[0, 360:1560].numpy())
    assert delivered[0, :1200].numpy().sum() > 0  # content actually delivered

    # Pitch contrast (documents why 1920 was chosen): at 640 the command is
    # sampled at 1920/640 == 3 px per model pixel, so a command column that is
    # *not* on the 3 px lattice is never read.  Column 4 (3j - 280 = 4 has no
    # integer j) is dropped at 640, while at 1920 it is delivered 1:1.
    imp640 = torch.zeros(1, 640, 640, dtype=torch.float32)
    imp640[0, :, 4] = 1.0
    coarse = center_padded_control_grid(torch, imp640, 640)
    assert not coarse.any()  # column 4 falls between lattice points -> lost
    imp1920 = torch.zeros(1, 1920, 1920, dtype=torch.float32)
    imp1920[0, :, 4] = 1.0
    fine = center_padded_control_grid(torch, imp1920, 1920)
    assert fine[0, :1200, 4].any()  # pitch 1 -> delivered at the same column
