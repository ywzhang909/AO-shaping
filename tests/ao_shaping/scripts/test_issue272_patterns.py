"""Independent Cartesian and spatial references for the actual panel buffers."""

from __future__ import annotations
from collections import Counter
import hashlib
import math

import numpy as np
import pytest
from scripts.slm.issue272_patterns import plan, render, schedule

G = 993


def test_repetitions_and_schedule() -> None:
    s = schedule(G)
    assert Counter(r["group"] for r in s) == dict(
        flat=46, lut=198, diff=84, branch=60, crosstalk=360, defocus=15, holdout=180
    )
    pos = [i for i, r in enumerate(s) if r["group"] == "flat"]
    assert pos[0] == 0 and pos[-1] == len(s) - 1 and max(np.diff(pos)) == 21
    rows = plan(G)[:717]
    held = plan(G)[717:]
    for i in range(30):
        probes = held[i::30]
        assert probes == [
            dict(probes[0], round_id=k, repeat=r, probe_id=i)
            for k in (1, 2)
            for r in (1, 2, 3)
        ]
    for i in range(239):
        a, b, c = rows[i::239]
        assert b == dict(a, repeat=2) and c == dict(a, repeat=3) and a["repeat"] == 1
    for g in (899, 1024):
        with pytest.raises(ValueError):
            plan(g)


@pytest.mark.parametrize("g", [993, 1023])
def test_gratings_and_endpoint_observability(g: int) -> None:
    levels = np.rint(np.linspace(0, g, 33)).astype(int)
    for p in (32, 64):
        rows = [
            s
            for s in plan(g)
            if s.get("period") == p and s["group"] in ("diff", "lut", "branch")
        ]
        observed = Counter()
        for s in rows:
            buf = render(s, g)
            assert buf.dtype == np.uint16 and buf.shape == (1200, 1920)
            lo, hi = map(int, buf[0, [0, p // 2]])
            assert (lo, hi) == (s["low"], s["high"])
            assert np.all(
                buf == np.tile(np.repeat([lo, hi], p // 2), 1920 // p).astype("uint16")
            )
            if lo != hi:
                assert np.argmax(abs(np.fft.rfft(buf[0]))[1:]) + 1 == 1920 // p
            observed[s["group"], lo, hi] += 1
        expected = (
            [("lut", 0, x) for x in levels]
            + [("diff", 0, b + d) for b in levels[4:32:4] for d in (-1, 1)]
            + [
                ("branch", r, x)
                for r in (levels[8], levels[24])
                for x in (0, 1, levels[16], g - 1, g)
            ]
        )
        assert observed == Counter(expected * 3)
        # Nominal ideal intensity I0=(1+cos(phi-ref))/2. Opposite quadratures
        # alone are rank deficient. Include zero reference from the LUT.
        refs = np.array([0, levels[8], levels[24]]) * math.tau / g
        design = np.stack([np.cos(refs), np.sin(refs)], axis=1)
        assert np.linalg.cond(design) < 1.5
        eps = math.tau / g
        assert abs(np.cos(eps - refs[1]) - np.cos(-eps - refs[1])) > 0.01
        assert np.allclose(np.cos(refs), np.cos(math.tau - refs))


def test_full_quantized_reference() -> None:
    y, x = np.ogrid[:1200, :1920]
    x = (x - 959.5) / 600
    y = (y - 599.5) / 600
    r2 = x * x + y * y
    ref = {
        "4": np.sqrt(3) * (2 * r2 - 1),
        "5": np.sqrt(6) * 2 * x * y,
        "6": np.sqrt(6) * (x * x - y * y),
        "7": np.sqrt(8) * y * (3 * r2 - 2),
        "8": np.sqrt(8) * x * (3 * r2 - 2),
        "9": np.sqrt(8) * y * (3 * x * x - y * y),
        "10": np.sqrt(8) * x * (x * x - 3 * y * y),
        "11": np.sqrt(5) * (6 * r2**2 - 6 * r2 + 1),
    }
    for z in ref.values():
        z[r2 > 1] = 0
        assert abs(np.mean(z[r2 <= 1] ** 2) - 1) < 0.001
    rows = [
        s
        for s in plan(G)
        if s["repeat"] == 1 and "coefficients" in s and s.get("round_id", 1) == 1
    ]
    assert [s["coefficients"]["4"] for s in rows[:5]] == [-1, -0.5, 0, 0.5, 1]
    hashes = set()
    for row in rows:
        c = row["coefficients"]
        if row["group"] == "holdout" and row["probe_id"] >= 14:
            assert set(c) == set("56789") | {"10", "11"} and all(c.values())
        phase = sum(ref[i] * v for i, v in c.items())
        expected = np.rint((phase / math.tau % 1) * G).astype(np.uint16)
        actual = render(row, G)
        assert np.array_equal(actual, expected)
        hashes.add(hashlib.sha256(actual).digest())
    assert len(hashes) == 35
    assert [r["coefficients"] for r in rows[5:19]] == [
        {str(i): a} for i in range(5, 12) for a in (0.05, -0.05)
    ]


def test_spatial_controls() -> None:
    y, x = np.ogrid[:1200, :1920]
    hashes = set()
    for s in plan(G):
        if s.get("control") != "raw" or s["repeat"] != 1:
            continue
        a = render(s, G)
        b = render(dict(s, control="smoothed"), G)
        p = s["period"]
        assert s["held_out"] == (p == 24)
        u = {0: x, 90: y, 45: (x + y) / np.sqrt(2), 135: (y - x) / np.sqrt(2)}[
            s["direction_deg"]
        ]
        assert np.all(
            a == np.where(np.floor(2 * u / p).astype(int) % 2, s["high"], s["low"])
        )
        assert np.count_nonzero(a != b) > 1000
        assert b.min() >= a.min() and b.max() <= a.max()
        # Independent weighted neighborhood at sampled interior pixels.
        patch = a[50:100, 50:100].astype(float)
        windows = np.lib.stride_tricks.sliding_window_view(patch, (3, 3))
        expected = np.rint(
            (windows * np.outer([1, 2, 1], [1, 2, 1])).sum(axis=(-2, -1)) / 16
        )
        assert np.array_equal(b[51:99, 51:99], expected)
        hashes.update(hashlib.sha256(v).digest() for v in (a, b))
    assert len(hashes) == 120
