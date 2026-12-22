"""Issue 272 second window. Default operation is entirely offline."""

from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from loguru import logger
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "libs")]
from scripts.slm.issue272_bench import Bench, EXPOSURE_CAP_MS, PEAK_FRACTION_TARGET
from scripts.slm.issue272_patterns import render, schedule, phase_map

BASE = ROOT / "data/debug/sim2f_issue272_onsite_20261222"


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )
    tmp.replace(path)


def history() -> dict:
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", "590881cc", "HEAD"], cwd=ROOT, check=True
    )
    old = BASE / "capture_20261222T0836Z"
    m = json.loads((old / "manifest.json").read_text("utf8"))
    sums = {
        name: d
        for d, name in (
            line.split("  ", 1)
            for line in (old / "SHA256SUMS.txt").read_text("utf8").splitlines()
        )
    }
    verified = {}
    for r in m["frames"]:
        for kind in ("gray", "frame"):
            name = r[kind + "_file"]
            p = old / name
            if (
                _sha(p) != r[kind + "_sha256"]
                or sums[name] != r[kind + "_sha256"]
                or p.stat().st_mode & 0o222
            ):
                raise ValueError(f"historical array changed: {name}")
            verified[name] = sums[name]
    lock = m["lock"]
    current = dict(
        authority_exists=Path(lock["path"]).exists(),
        sentinel_exists=(BASE.parent / "bench.lock").exists(),
        legacy_hex=(BASE.parent / ".device.lock").read_bytes().hex(),
    )
    if (
        len(verified) != 154
        or len(m["frames"]) != 77
        or not lock["released"]
        or lock["lock_exists_after"]
        or lock["sentinel_after"]
        or lock["legacy_dot_device_lock_before"] != lock["legacy_dot_device_lock_after"]
        or lock["legacy_dot_device_lock_after"] != "00"
        or m["slm_close_return"] != 0
    ):
        raise ValueError("historical release or count mismatch")
    return dict(verified=verified, lock=lock, observed=current, checked=_utc())


def freeze(g: int) -> dict:
    rows = schedule(g)
    for row in rows:
        gray = render(row, g)
        if gray.shape != (1200, 1920) or gray.dtype != np.uint16 or gray.max() > g:
            raise ValueError(row)
        row["sha256"] = hashlib.sha256(gray).hexdigest()
    return dict(
        two_pi_gray=g,
        frames=rows,
        groups=dict(Counter(r["group"] for r in rows)),
        frame_count=len(rows),
        sources={
            p.name: _sha(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("issue272_patterns.py"),
                Path(__file__).with_name("issue272_bench.py"),
            )
        },
        interpretation="intensity response only, no phase sign, winding or crosstalk order inferred",
        exposure_cap_ms=EXPOSURE_CAP_MS,
        probe=dict(group="probe", low=0, high=round(g / 2), period=32),
    )


def _save(path: Path, data: np.ndarray) -> str:
    with path.open("xb") as f:
        np.save(f, data, allow_pickle=False)
    os.chmod(path, 0o444)
    return _sha(path)


def capture(out: Path, config: dict, last_close: dt.datetime, bench: Bench) -> int:
    g = config["two_pi_gray"]
    _write(out / "config.json", config)
    os.chmod(out / "config.json", 0o444)
    manifest = out / "manifest.json"
    state: dict[str, Any] = dict(
        start=_utc(),
        command=sys.argv,
        config_sha256=_sha(out / "config.json"),
        frames=[],
        exit_code=None,
    )
    _write(manifest, state)

    def take(spec: dict) -> np.ndarray:
        idx = len(state["frames"])
        gray = render(spec, g)
        digest = hashlib.sha256(gray).hexdigest()
        if digest != spec.get("sha256", digest):
            raise ValueError("command differs from approved image")
        rec = dict(
            index=idx,
            spec=spec,
            command_sha256=digest,
            started=_utc(),
            gray_file=f"{idx:04d}_gray.npy",
            frame_file=f"{idx:04d}_frame.npy",
        )
        rec["gray_sha256"] = _save(out / rec["gray_file"], gray)
        if spec["group"] == "holdout":
            rec["phase_file"] = f"phase_{spec['probe_id']:02d}.npy"
            path = out / rec["phase_file"]
            rec["phase_sha256"] = (
                _sha(path) if path.exists() else _save(path, phase_map(spec))
            )
        state["frames"].append(rec)
        _write(manifest, state)
        bench.show(gray)
        raw, exp, gain = bench.grab()
        rec.update(
            timestamp=_utc(),
            exposure_ms=exp,
            gain=gain,
            peak=int(raw.max()),
            saturated_pixels=int(np.count_nonzero(raw == 255)),
            frame_sha256=_save(out / rec["frame_file"], raw),
        )
        _write(manifest, state)
        if rec["saturated_pixels"]:
            raise RuntimeError("saturation, stop window")
        return raw

    try:
        state["lock"] = bench.acquire(last_close)
        _write(manifest, state)
        state["devices"] = bench.open(g)
        _write(manifest, state)
        lo, hi = state["devices"]["exposure_range_ms"]
        cap = min(hi, EXPOSURE_CAP_MS)
        exp = lo
        while True:
            bench.expose(exp)
            flat = take(dict(group="flat", stage="bracket", requested_ms=exp))
            peak = int(flat.max())
            if peak >= 0.4 * 255 or exp >= cap:
                break
            # Keep the predicted next peak near 60% and use integer microseconds.
            nxt = min(cap, round(exp * min(2, 0.60 * 255 / max(1, peak)), 3))
            if nxt <= exp:
                raise RuntimeError("no legal exposure increment")
            exp = nxt
        if peak < 0.4 * 255 or (peak > PEAK_FRACTION_TARGET * 255 and exp > lo):
            raise RuntimeError("flat outside exposure target")
        state["selected_ms"] = state["frames"][-1]["exposure_ms"]
        probe = take(config["probe"])
        # Require loss of the original focus and a separated peak above background.
        y, x = np.unravel_index(flat.argmax(), flat.shape)
        roi = np.s_[max(0, y - 30) : y + 31, max(0, x - 30) : x + 31]
        if (
            peak - np.median(flat) < 40
            or probe[roi].max() > 0.75 * peak
            or probe.max() < 0.1 * peak
            or probe.max() <= probe[roi].max()
        ):
            raise RuntimeError("modulation not confirmed")
        for spec in config["frames"]:
            take(spec)
        state["exit_code"] = 0
    except BaseException as exc:
        state.update(error=repr(exc), exit_code=3)
        logger.error("window stopped: {}", exc)
    finally:
        try:
            state["cleanup"] = bench.close()
        except BaseException as exc:
            state.update(cleanup=bench.cleanup, cleanup_error=repr(exc), exit_code=3)
        state["finished"] = _utc()
        _write(manifest, state)
        (out / "SHA256SUMS.txt").write_text(
            "".join(
                f"{_sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()
            ),
            encoding="utf8",
        )
    return state["exit_code"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--two-pi-gray", type=int, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument(
        "--capture-after-authorization", type=Path, metavar="APPROVED_PLAN"
    )
    ap.add_argument("--last-close-utc", type=dt.datetime.fromisoformat)
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(BASE.resolve()) or out.parent != BASE.resolve():
        ap.error("use a fresh child of the issue data directory")
    cfg = freeze(args.two_pi_gray)
    if args.capture_after_authorization:
        if (
            args.last_close_utc is None
            or args.last_close_utc.tzinfo is None
            or cfg != json.loads(args.capture_after_authorization.read_text("utf8"))
        ):
            ap.error("need matching reviewed plan and timezone-aware last SLM close")
        out.mkdir()
        return capture(out, cfg, args.last_close_utc, Bench())
    evidence = history()
    out.mkdir()
    _write(out / "history.json", evidence)
    _write(out / "preflight.json", cfg)
    logger.info(
        "offline {} scheduled frames plus bracket and modulation probe, {} historical arrays checked, locks {}",
        cfg["frame_count"],
        len(evidence["verified"]),
        evidence["observed"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
