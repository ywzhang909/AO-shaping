"""Render Task-B supplement spot/phase figures from a recomputed frozen run.

Why a recomputation
-------------------
The frozen supplement stores only scalar rows (``rows.json`` / ``traces.json``),
no phases and no far fields, so a literal replay of a stored arm trajectory is
impossible.  This script therefore re-runs the frozen supplement along its own
ordered path -- one env per condition, every arm in ``ARM_ORDER``, every test
scenario in ``env.select("test")`` order -- and, for one selected scenario per
arm, captures the far-field frame after that arm's final command.

The episode counter is what keys each scenario's screen, and it advances once
per fresh episode, so the arm order matters: re-running a single arm in
isolation would land on a different screen than the archived run.  Walking the
ordered prefix is what makes the recomputed Strehl comparable, and it is
checked: the recomputed start/final Strehl of every traversed episode is
compared with the archived ``rows.json`` (atol 1e-9), and a mismatch aborts the
figure instead of drawing a different result.

No number in the figure text is hand-written: titles carry the recomputed
Strehl and the archived Delta-Strehl read from ``rows.json``.

Usage
-----
    $env:PYTHONPATH='src'
    .venv\\Scripts\\python.exe scripts/ml/jepa/figures_supplement_spot.py \
        --out report/shape_trials/jepa_offline_supplement_20261219/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
HERE = Path(__file__).resolve().parent
for _p in (str(SRC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

from supplement_task_b_disturbances import (  # noqa: E402
    ARM_ORDER,
    DEFAULT_OUT,
    EXPECTED_SPLIT_SHA,
    FROZEN_CONFIG,
    MANIFEST_PATH,
    SPLITS_PATH,
    _filter_dataclass_fields,
    _sha256_file,
    build_arm,
    build_env,
)
from ml.jepa.bench.arms_b import ArmsBConfig  # noqa: E402
from ml.jepa.bench.baselines_b import BaselinesBConfig  # noqa: E402

ATOL = 1e-9
# One drawn scenario per arm, picked to make the comparison legible rather than
# to flatter each arm:
#   * ``clean``: every arm draws the SAME scenario (``--clean-pick``, default
#     ``rms`` = the hardest clean phase in the frozen test split), so the five
#     panels differ only by what each arm did to that one wavefront.
#   * ``strong_static_1e-10``: the same shared scenario read from the heavy-
#     turbulence archive, so the disturbance is strong and its injected phase
#     differs visibly from the clean one.
#   * ``dynamic_screen``: the screen evolves one deterministic frame per paid
#     step; the panel is captured at the LAST paid step's screen with the arm's
#     final command, and screen 0 is the clean screen for the same episode.
#     The same per-episode ordered walk and atol 1e-9 archive check apply, so
#     the start/end Strehl are guaranteed to be the screens actually served.
CONDITIONS = ("clean", "strong_static_1e-10", "dynamic_screen")
CLEAN_PICK = "rms"
# Scenarios drawn side by side, each drawn for every arm: the heaviest phase,
# the lightest, and the family whose screen is strongly non-Kolmogorov.
SCENARIOS_PER_BLOCK = 4
CROP = 25
SHARED_ATOL = ATOL
LABEL = {
    "B0_flat": "B0 flat",
    "B1_spgd": "B1 SPGD",
    "B2_random_search": "B2 random search",
    "B3_acjepa": "B3 AC-JEPA",
    "B4_ablation_no_action": "B4 no-action ablation",
}


def _archived(condition: str) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        arm: {r["key"]: r for r in json.loads(
            (DEFAULT_OUT / condition / arm / "rows.json").read_text(encoding="utf-8"))}
        for arm in ARM_ORDER
    }


def _load_frozen() -> tuple[ArmsBConfig, BaselinesBConfig, dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    weights: dict[str, dict[str, Any]] = {}
    for w in manifest.get("weights", []):
        if w.get("arm") not in ("B3_acjepa", "B4_ablation_no_action"):
            continue
        p = ROOT / str(w["path"])
        actual = _sha256_file(p)
        if actual != w["sha256"]:
            raise RuntimeError(f"weight sha mismatch for {w['arm']}")
        if w.get("split_sha256") != EXPECTED_SPLIT_SHA:
            raise RuntimeError(f"weight {w['arm']} split sha mismatch")
        weights[str(w["arm"])] = {
            "name": str(w["arm"]),
            "abs_path": str(p),
            "relative_path": str(p.relative_to(ROOT)),
            "sha256": actual,
            "manifest_sha256": w["sha256"],
            "manifest_split_sha256": w["split_sha256"],
            "bytes": int(w["bytes"]),
        }
    arms_cfg = ArmsBConfig(
        **_filter_dataclass_fields(ArmsBConfig, {**frozen["arms_config"], "device": "cuda"})
    )
    baseline_cfg = BaselinesBConfig(
        **_filter_dataclass_fields(BaselinesBConfig, frozen["baselines_config"])
    )
    return arms_cfg, baseline_cfg, frozen["env_config"], splits, weights


def _pick_shared_scenarios(
    condition: str, archived: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    """The scenarios every arm draws in this condition, read from the archive.

    Picked on the B0 flat arm so the choice does not depend on any learning arm
    (B0 does not move the DM, so its residual RMS is the phase's own RMS):

    * heaviest phase in the split -- the strongest disturbance available;
    * lightest phase -- the other end of the same split;
    * a second family, where available -- the ``disc`` family (Zernike plus a
      strongly non-Kolmogorov screen) against the ``ring`` family, so the figure
      does not show three near-copies of one screen recipe.
    """
    if CLEAN_PICK != "rms":
        raise ValueError(f"unknown CLEAN_PICK: {CLEAN_PICK}")
    rows = archived["B0_flat"]
    by_rms = sorted(rows, key=lambda k: float(rows[k]["residual_rms_rad"]))
    picked = [by_rms[-1], by_rms[0]]
    # The disc family's own heaviest scenario, if it is not already picked and
    # the condition really does vary the family.
    families = {k.split("_")[0] for k in rows}
    if len(families) > 1:
        for key in reversed(by_rms):
            if key.split("_")[0] != picked[0].split("_")[0] and key not in picked:
                picked.append(key)
                break
    # The rest of the block: heaviest first, skipping what is already drawn.
    for key in reversed(by_rms):
        if len(picked) >= SCENARIOS_PER_BLOCK:
            break
        if key not in picked:
            picked.append(key)
    return picked[:SCENARIOS_PER_BLOCK]


def _walk_condition(
    condition: str,
    *, arms_cfg: ArmsBConfig, baseline_cfg: BaselinesBConfig,
    env_config: dict[str, Any], splits: dict[str, Any], weights: dict[str, Any],
    archived: dict[str, dict[str, dict[str, Any]]], want: list[str],
) -> list[dict[str, Any]]:
    """Re-run the condition in canonical order, capturing the wanted episodes."""
    env = build_env(condition, env_config, device="cuda", splits=splits, seed=0)
    if env.split_sha256() != EXPECTED_SPLIT_SHA:
        raise RuntimeError("split sha mismatch: not the archived split")
    scenarios = env.select("test")
    is_dynamic = hasattr(env, "set_screen_cursor")
    captured: dict[str, dict[str, Any]] = {}

    for arm_name in ARM_ORDER:
        if arm_name in ("B3_acjepa", "B4_ablation_no_action"):
            from jepa_weight_store import load_arm
            arm = load_arm(Path(weights[arm_name]["abs_path"]), arms_cfg, env)
        else:
            arm = build_arm(
                arm_name, baseline_cfg=baseline_cfg, arms_cfg=arms_cfg,
                weight_arms=weights, env=env,
            )
        arm.prepare(env, seed=0)
        for scenario in scenarios:
            result = arm.solve(scenario, env, seed=0 * 100003 + int(scenario.index))
            episode = int(env.episode)
            start_obs = result.history[0]

            env.reset(scenario, episode=episode)
            if is_dynamic:
                env.set_screen_cursor(0)
            start_strehl = float(env.score()["strehl"])
            last = result.history[-1]
            if is_dynamic:
                env.set_screen_cursor(int(last.step))
            final_volts = np.asarray(result.volts, dtype=np.float64)
            env.set_volts(final_volts)
            if not np.allclose(env.volts, final_volts, atol=1e-6):
                raise RuntimeError(f"{condition}/{arm_name}/{scenario.key}: clipped command")
            score = env.score()

            row = archived[arm_name][scenario.key]
            got = (start_strehl, float(score["strehl"]), float(start_obs.objective))
            want3 = (
                float(row["start_strehl"]), float(row["strehl"]), float(row["start_objective"]),
            )
            if max(abs(a - b) for a, b in zip(got, want3)) > ATOL:
                raise RuntimeError(
                    f"{condition}/{arm_name}/{scenario.key}: recomputed {got} != archived {want3}"
                )
            if scenario.key not in want:
                continue

            frame = np.asarray(env.frames(noise=True), dtype=np.float64)
            if frame.ndim == 3:
                frame = frame[0]
            peak = np.unravel_index(int(np.argmax(frame)), frame.shape)
            crop = frame[max(0, peak[0] - CROP // 2):peak[0] + CROP // 2 + 1,
                         max(0, peak[1] - CROP // 2):peak[1] + CROP // 2 + 1]
            captured.setdefault(arm_name, {"arm": arm_name, "panels": {}})["panels"][scenario.key] = {
                "frame": frame,
                "crop": crop,
                "key": scenario.key,
                "start_strehl": got[0],
                "strehl": got[1],
                "delta": float(row["delta_strehl"]),
                "rms": float(row["residual_rms_rad"]),
                "truth": np.asarray(env.truth(), dtype=np.float64),
            }
            logger.info(
                "captured {}/{} {}: Strehl {:.4f} -> {:.4f} (archived match)",
                condition, arm_name, scenario.key, got[0], got[1],
            )
    for arm_name in captured:
        captured[arm_name]["panels"] = {
            k: captured[arm_name]["panels"][k] for k in want
        }
    return [captured[a] for a in ARM_ORDER if a in captured]


def _draw(condition: str, runs: list[dict[str, Any]], out: Path) -> Path:
    """One row per arm, one column per scenario, groups of three scenarios.

    Two things the previous single-scenario layout could not show:

    * *Why* the flat panel looks the same as the others.  The 64x64 window sees
      only the core of an Airy-like far field -- the first dark ring is outside
      it -- so a 10-20 % peak loss is a slightly softer core, not a discernible
      ring.  Each block therefore puts a log-scale central crop (25x25 px, the
      region where Strehl is decided) beside its linear panel.
    * That the disturbance is real.  A block is drawn twice, once per condition,
      and the reader can compare the same scenario and arm under ``clean`` and
      under ``strong_static_1e-10`` on a shared colour scale.

    Columns are the scenarios every arm draws (``SCENARIOS_PER_BLOCK`` per block,
    shared across arms, read from the archive), rows are the arms in
    ``ARM_ORDER``.
    """
    scenarios = list(runs[0]["panels"].keys())
    arms = [r["arm"] for r in runs]
    per = min(SCENARIOS_PER_BLOCK, len(scenarios))
    blocks = [scenarios[i:i + per] for i in range(0, len(scenarios), per)]
    by_arm = {r["arm"]: r["panels"] for r in runs}

    widths = []
    for block in blocks:
        for _ in block:
            widths.extend([1.0, 0.5])
        widths.append(0.22)  # spacer between blocks
    fig, axes = plt.subplots(len(arms), len(widths), figsize=(2.15 * len(widths), 1.85 * len(arms)),
                             gridspec_kw={"width_ratios": widths})
    for row, arm in enumerate(arms):
        col = 0
        for block in blocks:
            for key in block:
                panel = by_arm[arm][key]
                ax, axc = axes[row, col], axes[row, col + 1]
                ax.imshow(panel["frame"], cmap="inferno", vmin=0.0, vmax=panel["frame_vmax"])
                crop = panel["crop"]
                # Normalised per panel: an absolute log scale would make the
                # brighter scenarios dominate and the crop's noise floor would
                # follow the shared peak instead of the panel's own.
                axc.imshow(np.log10(np.maximum(crop, 1.0) / crop.max()),
                           cmap="inferno", vmin=-3.0, vmax=0.0)
                axc.set_xticks([])
                axc.set_yticks([])
                if row == 0:
                    ax.set_title(f"{key}\nRMS {panel['rms']:.2f} rad", fontsize=8)
                    axc.set_title(f"log crop", fontsize=7)
                if col == 0:
                    ax.set_ylabel(f"{LABEL[arm]}\nStrehl {panel['start_strehl']:.3f}"
                                  f" \u2192 {panel['strehl']:.3f}", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
                # Recomputed and archived Delta-Strehl, printed under the linear
                # panel: the difference is a few percent of peak and cannot be
                # read off the image at display scale.
                ax.set_xlabel(f"\u0394Strehl {panel['delta']:+.4f}", fontsize=7)
                col += 2
            axes[row, col].axis("off")
            col += 1
    screen_note = (
        " \u00b7 panels at the LAST paid step's screen (screen 0 = clean)"
        if condition == "dynamic_screen" else ""
    )
    fig.suptitle(
        f"Task B \u00b7 condition: {condition} \u00b7 frozen 64\u00d764 window, linear "
        "and log-scale central crop \u00b7 all rows re-verified against archived rows "
        f"(atol {SHARED_ATOL:g}){screen_note}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.35, w_pad=0.15)
    path = out / f"task_b_supplement_spot_{condition}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(
        ROOT / "report" / "shape_trials" / "jepa_offline_supplement_20261219" / "figures"
    ))
    args = parser.parse_args(argv)
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} {message}", level="INFO")

    arms_cfg, baseline_cfg, env_config, splits, weights = _load_frozen()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        archived = _archived(condition)
        want = _pick_shared_scenarios(condition, archived)
        runs = _walk_condition(
            condition, arms_cfg=arms_cfg, baseline_cfg=baseline_cfg,
            env_config=env_config, splits=splits, weights=weights,
            archived=archived, want=want,
        )
        for r in runs:
            if set(r["panels"]) != set(want):
                raise RuntimeError(f"{condition}/{r['arm']}: panel set {sorted(r['panels'])}")
        # One colour scale over every panel of this condition, so the panels are
        # comparable between arms and between the three scenarios.
        frame_vmax = float(np.percentile(np.stack(
            [p["frame"] for r in runs for p in r["panels"].values()]), 99.99))
        for r in runs:
            for panel in r["panels"].values():
                panel["frame_vmax"] = frame_vmax
        written = _draw(condition, runs, out).resolve()
        try:
            shown = written.relative_to(ROOT.resolve())
        except ValueError:
            shown = written
        logger.info("wrote {}", shown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
