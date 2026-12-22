"""Offline checks for the 1064 nm second capture. Run from the repository root."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve, maximum_position

from scripts.slm.issue272_patterns import render

BASE = Path("data/debug/sim2f_issue272_onsite_20261222")
CAP = BASE / "capture_20261222T141240Z"
PERIODS = (32, 64)
HALF_WIDTH = 30


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_files() -> list[dict]:
    sums = CAP / "SHA256SUMS.txt"
    expected = {
        name: h
        for h, name in (line.split("  ", 1) for line in sums.read_text().splitlines())
    }
    if set(expected) != {p.name for p in CAP.iterdir() if p != sums}:
        raise ValueError("Capture inventory changed")
    for name, value in expected.items():
        if digest(CAP / name) != value:
            raise ValueError(name)
    manifest = json.loads((CAP / "manifest.json").read_bytes())
    plan = BASE / "preflight_final_993/preflight.json"
    config = json.loads(plan.read_bytes())
    rows = manifest["frames"]
    if (
        digest(plan) != manifest["config_sha256"]
        or [r["spec"] for r in rows[2:]] != config["frames"]
    ):
        raise ValueError("Plan mismatch")
    for name, value in config["sources"].items():
        if digest(Path(__file__).with_name(name)) != value:
            raise ValueError(name)
    for row in rows:
        for key in ("frame", "gray"):
            if row[key + "_sha256"] != expected[row[key + "_file"]]:
                raise ValueError(row["index"])
        np.testing.assert_array_equal(
            load(row, "gray"), render(row["spec"], config["two_pi_gray"])
        )
    return rows


def load(row: dict, key: str = "frame") -> np.ndarray:
    return np.load(CAP / row[key + "_file"], mmap_mode="r")


def check_modes(rows: list[dict]) -> dict:
    # Cartesian reference independent of the polar factorial implementation.
    y, x = np.ogrid[-599.5:600, -959.5:960]
    y, x = y / 600, x / 600
    r = x * x + y * y
    disk = r <= 1
    modes = [
        np.sqrt(3) * (2 * r - 1),
        np.sqrt(6) * 2 * x * y,
        np.sqrt(6) * (x * x - y * y),
        np.sqrt(8) * y * (3 * r - 2),
        np.sqrt(8) * x * (3 * r - 2),
        np.sqrt(8) * y * (3 * x * x - y * y),
        np.sqrt(8) * x * (x * x - 3 * y * y),
        np.sqrt(5) * (6 * r * r - 6 * r + 1),
    ]
    matrix = np.stack([m[disk] for m in modes])
    gram = matrix @ matrix.T / disk.sum()
    checked = set()
    for row in rows:
        s = row["spec"]
        if s["group"] not in ("defocus", "holdout") or row["gray_sha256"] in checked:
            continue
        phase = sum(v * modes[int(k) - 4] for k, v in s["coefficients"].items())
        phase[~disk | (np.abs(phase) < 1e-14)] = 0
        if s["group"] == "holdout":
            np.testing.assert_allclose(
                np.load(CAP / f"phase_{s['probe_id']:02d}.npy"),
                phase,
                atol=1e-13,
                rtol=0,
            )
        np.testing.assert_array_equal(
            load(row, "gray"), np.rint((phase % (2 * np.pi)) * 993 / (2 * np.pi))
        )
        checked.add(row["gray_sha256"])
    return {
        "distinct": len(checked),
        "rms4": np.sqrt(gram[0, 0]),
        "gram": gram.tolist(),
    }


def measure(rows: list[dict]) -> dict:
    # Locate symmetric orders from the highest contrast region of the gray scan.
    flats = [r for r in rows if r["spec"]["group"] == "flat"]
    center = np.rint(
        np.median([maximum_position(load(r)) for r in flats], axis=0)
    ).astype(int)
    spacing = {}
    for p in PERIODS:
        peaks = []
        for row in rows:
            s = row["spec"]
            if s["group"] == "lut" and s["period"] == p and 400 <= s["high"] <= 600:
                profile = load(row).sum(axis=0)
                shift = round(240 * 32 / p)
                left, right = [center[1] + sign * shift - 40 for sign in (-1, 1)]
                peaks.append(
                    (
                        right
                        + profile[right : right + 81].argmax()
                        - left
                        - profile[left : left + 81].argmax()
                    )
                    / 2
                )
        spacing[p] = float(np.median(peaks))

    def energy(frame: np.ndarray, pos: np.ndarray) -> float:
        y, x = np.rint(pos).astype(int)
        h = HALF_WIDTH
        window = frame[y - h : y + h + 1, x - h : x + h + 1]
        if window.shape != (2 * h + 1,) * 2:
            raise ValueError(pos)
        return float(window.sum())

    response = defaultdict(list)
    pairs = {}
    for row in rows:
        s = row["spec"]
        group = s["group"]
        if group not in ("lut", "diff", "branch", "crosstalk"):
            continue
        p = s["period"]
        angle = s.get("direction_deg", 0)
        a = np.deg2rad(angle)
        shift = spacing.get(p, spacing[32] * 32 / p) * np.array([np.sin(a), np.cos(a)])
        frame = load(row)
        key = (group, p, angle, s["low"], s["high"], s.get("control", ""))
        if group == "crosstalk" and s["repeat"] == 1:
            pairs[key] = row
        extent = np.abs(shift) + HALF_WIDTH
        if np.any(center - extent < 0) or np.any(center + extent >= frame.shape):
            continue
        zero, plus, minus = [energy(frame, center + i * shift) for i in (0, 1, -1)]
        eta = (plus + minus) / (zero + plus + minus)
        response[key].append((s["repeat"], eta, (plus - minus) / (plus + minus)))

    result = {
        "center_yx": center.tolist(),
        "spacing": spacing,
        "diff": [],
        "branch": [],
        "lut": [],
        "pairs": [],
    }
    kernel = np.outer([1, 2, 1], [1, 2, 1]) / 16
    for key, row in pairs.items():
        if key[-1] == "raw":
            other_key = (*key[:-1], "smoothed")
            raw = load(pairs[key], "gray")
            smoothed = load(pairs[other_key], "gray")
            if np.array_equal(raw, smoothed):
                raise ValueError(key)
            np.testing.assert_array_equal(
                smoothed,
                np.rint(convolve(raw, kernel, output=np.float64, mode="nearest")),
            )
    result["checked_pairs"] = len(pairs) // 2
    for key, values in sorted(response.items()):
        group, p, angle, low, high, ctrl = key
        reps, eta, asym = np.array(sorted(values)).T
        np.testing.assert_array_equal(reps, [1, 2, 3])
        if group in ("lut", "branch"):
            result[group].append(
                [
                    p,
                    low,
                    high,
                    eta.mean(),
                    eta.std(ddof=1),
                    asym.mean(),
                    asym.std(ddof=1),
                ]
            )
        elif group == "diff" and (group, p, angle, low, high + 2, ctrl) in response:
            other = np.array(sorted(response[group, p, angle, low, high + 2, ctrl]))[
                :, 1
            ]
            delta = other - eta
            result[group].append(
                [p, high + 1, delta.mean(), delta.std(ddof=1), delta.tolist()]
            )
        elif ctrl == "raw":
            other_key = (*key[:-1], "smoothed")
            other = np.array(sorted(response[other_key]))[:, 1]
            result["pairs"].append(
                [
                    p,
                    angle,
                    low,
                    high,
                    eta.mean(),
                    other.mean(),
                    (other - eta).std(ddof=1),
                ]
            )
    return result


if __name__ == "__main__":
    records = check_files()
    output = {"frames": len(records), "basis": check_modes(records), **measure(records)}
    (BASE / "analysis_v2.json").write_text(
        json.dumps(output, indent=2), encoding="utf8"
    )
