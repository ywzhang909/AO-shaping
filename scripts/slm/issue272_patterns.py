"""Issue 272. Pixel coordinates are column right, row down, radius 600 px."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.ndimage import convolve1d

SHAPE = (1200, 1920)
MODES = {
    4: (2, 0),
    5: (2, -2),
    6: (2, 2),
    7: (3, -1),
    8: (3, 1),
    9: (3, -3),
    10: (3, 3),
    11: (4, 0),
}


@lru_cache(maxsize=8)
def _mode(index: int) -> np.ndarray:
    n, m = MODES[index]
    y, x = np.ogrid[-599.5:600, -959.5:960]
    rho = np.hypot(x, y) / 600
    a = abs(m)
    f = math.factorial
    radial = sum(
        (-1) ** k
        * f(n - k)
        / (f(k) * f((n + a) // 2 - k) * f((n - a) // 2 - k))
        * rho ** (n - 2 * k)
        for k in range((n - a) // 2 + 1)
    )
    if m:
        radial *= (np.sin if m < 0 else np.cos)(a * np.arctan2(y, x))
    radial[rho > 1] = 0
    return radial * math.sqrt((n + 1) * (2 if m else 1))


def phase_map(spec: dict[str, Any]) -> np.ndarray:
    phase = sum(v * _mode(int(i)) for i, v in spec["coefficients"].items())
    # Cancel floating residuals on analytic nodal lines before wrapping.
    phase[np.abs(phase) < 1e-14] = 0
    return phase


def render(spec: dict[str, Any], g: int) -> np.ndarray:
    group = spec["group"]
    if group == "flat":
        return np.zeros(SHAPE, np.uint16)
    if group in ("holdout", "defocus"):
        phase = phase_map(spec)
        return np.rint(np.mod(phase, math.tau) / math.tau * g).astype(np.uint16)
    if group not in ("lut", "diff", "branch", "crosstalk", "probe"):
        raise ValueError(group)
    low, high = spec["low"], spec["high"]
    if not 0 <= min(low, high) <= max(low, high) <= g <= 1023:
        raise ValueError("gray outside calibrated interval")
    y, x = np.ogrid[:1200, :1920]
    direction = spec.get("direction_deg", 0)
    if direction in (0, 90):
        u = x if direction == 0 else y
    else:
        u = (y + x if direction == 45 else y - x) / math.sqrt(2)
    period = spec["period"]
    grid = np.where(u % period < period / 2, low, high).astype(np.uint16)
    if spec.get("control") == "smoothed":
        # Separable 3x3 binomial kernel models a local spread of electrode drive.
        # Replicate edges. No inferred voltage law or phase-domain ordering.
        for axis in (0, 1):
            grid = convolve1d(
                grid, [0.25, 0.5, 0.25], axis=axis, mode="nearest", output=np.float64
            )
        grid = np.rint(grid).astype(np.uint16)
    return np.broadcast_to(grid, SHAPE).copy()


def plan(g: int) -> list[dict[str, Any]]:
    if not isinstance(g, int) or not 900 <= g <= 1023:
        raise ValueError("expected a 10-bit 2π reading near 993")
    rows = []
    levels = [round(i * g / 32) for i in range(33)]
    q, m, t = levels[8], levels[16], levels[24]
    for period in (32, 64):
        rows.extend(dict(group="lut", period=period, low=0, high=h) for h in levels)
        for b in levels[4:32:4]:
            for d in (-1, 1):
                rows.append(
                    dict(
                        group="diff", period=period, low=0, high=b + d, base=b, delta=d
                    )
                )
        # Together with reference zero these probe both cosine and quadrature.
        # Sign and winding remain conditional on independent phase calibration.
        for ref in (q, t):
            for h in (0, 1, m, g - 1, g):
                rows.append(dict(group="branch", period=period, low=ref, high=h))
    for a in (-1, -0.5, 0, 0.5, 1):
        rows.append(dict(group="defocus", coefficients={"4": a}))
    for direction in (0, 90, 45, 135):
        for period in (8, 12, 16, 24, 32):
            for low, high in ((0, q), (0, m), (q, t)):
                for control in ("raw", "smoothed"):
                    rows.append(
                        dict(
                            group="crosstalk",
                            period=period,
                            direction_deg=direction,
                            low=low,
                            high=high,
                            control=control,
                            held_out=period == 24,
                        )
                    )
    result = [dict(row, repeat=r) for r in (1, 2, 3) for row in rows]
    rng = np.random.default_rng(27222)
    probes = [{str(i): a} for i in range(5, 12) for a in (0.05, -0.05)]
    probes.extend(
        {str(i): float(rng.uniform(-1, 1)) for i in range(5, 12)} for _ in range(16)
    )
    result.extend(
        dict(group="holdout", probe_id=j, round_id=k, repeat=r, coefficients=c)
        for k in (1, 2)
        for r in (1, 2, 3)
        for j, c in enumerate(probes)
    )
    return result


def schedule(g: int) -> list[dict[str, Any]]:
    frames = []
    for i, row in enumerate(plan(g)):
        if i % 20 == 0:
            frames.append({"group": "flat"})
        frames.append(row)
    return [*frames, {"group": "flat"}]
