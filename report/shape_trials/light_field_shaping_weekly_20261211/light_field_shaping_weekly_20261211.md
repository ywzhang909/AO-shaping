# Weekly Report: Light-Field Shaping (week of 7–11 Dec 2026)

<!-- provenance:start -->
> **生成脚本**: 人工撰写，无生成脚本
> **运行环境**: 离线
<!-- provenance:end -->

Scope: transfer shaping, phase prediction, and beam quality. Evidence comes from bench captures on 10 Dec, offline analyses from 8–11 Dec, and the planning documents. Hardware serials and network addresses are omitted.

## 1. Summary

- **Bench result is mixed.** On the 10 Dec fair comparison, inverse-derived phase beat the transfer-shaping baseline on all three metrics for the cross shape. For the star shape the result was mixed, with no joint winner. The two unseen shapes disagree, so cross-shape generalisation is **not** established.
- **Offline fit is overstated.** Whole-window correlation is dominated by the beam centre. A flat-field frame scores higher than the model, so that number should not be quoted as accuracy.
- **Root cause of the prediction gap is contested.** Two documents disagree (see section 5).
- **Beam-quality work is planned, not yet tested on hardware.** Two code-side fixes are in place; three items await the bench.

## 2. Metric definitions

- **EE_ROI (frozen):** energy inside the target window divided by E(0), the total energy of the flat-field frame captured at the start of the run (76,259,109 counts). The denominator is not recomputed per frame.
- **EE_ROI (frame-own):** the same numerator divided by each frame's own total. Shown for reference only.
- **Core CV:** standard deviation over mean inside the target core mask, normalised by the flat-field core mean for each shape.
- **Target Pearson:** correlation over a frozen 221×221 window.
- **Joint rule:** inverse wins only if EE_ROI rises, core CV falls, and target Pearson rises together. EE_ROI is never judged alone, because the zero-phase flat frame has the highest EE_ROI of all frames.

Source: `report/shape_trials/target_phase_bench_verify_20261210/`, `data/debug/target_phase_bench_capture_20261209/verify_20261210T055351ZZ/analysis.json`

## 3. Bench verification (10 Dec)

Single run, 0.12 ms exposure, four shape frames plus flat and probe frames. Inverse minus transfer:

| Shape | EE_ROI (frozen) | Core CV | Target Pearson | Joint verdict |
|---|---|---|---|---|
| Cross | 0.003186 → 0.003280 (+0.000093) | 1.984 → 1.887 (−0.097) | 0.2903 → 0.3116 (+0.021) | Inverse wins jointly |
| Star | 0.001812 → 0.002069 (+0.000257) | 0.756 → 1.033 (+0.277) | 0.6655 → 0.5683 (−0.097) | Mixed, no joint winner |

- Frame-own EE_ROI also rose for both shapes (cross 0.2569 → 0.2638; star 0.1437 → 0.1666). Absolute frozen values are small because E(0) includes the whole frame; compare within the table only.
- Diagnostic corrections (pedestal, zero-order removal) do not overturn either verdict.
- Zero-order fraction is about 1.1% of E(0). Zero-order radius is 40 px.
- **Reading:** the inverse route improves energy concentration on both shapes, but the star shape gets a less uniform core and a lower target correlation. This is a falsifying result for the claim that the inverse route generally outperforms transfer shaping.

Figures `fig1_frozen_metrics.png` and `fig2_joint_verdict.png` exist in the run's `figures/` folder. I have not viewed them, and I have not reviewed any CCD frame images, so no visual claims are made here.

## 4. Offline model work

- **Forward baseline (stage 3, 6 shapes × 8 amplitudes, 48 frames):** development-set Pearson median 0.532; holdout 0.482. But the outer-region model-to-measured correlation is only 0.078 (dev) and 0.084 (holdout). The flat-field frame alone scores 0.980 on the whole window. The report's own conclusion: the stage-3 data gave no testable shaping signal, and whole-window Pearson should not be cited as accuracy.
- **Recalibration:**
  - Cross-exposure normalisation ratio is 0.8007 (warn), a systematic ~20% bias that must be fixed on the measurement side.
  - The stored PSF sigma was half the true Gaussian sigma. Corrected sigma is (6.79, 5.94) CCD px.
  - Pupil radius is 262.0 panel px. 90.8–95.7% of command phase falls outside the illuminated disc.
  - After the fixes, modelled window energy fraction moved from ~0.10–0.13 to ~0.04–0.07, against measured 0.26–0.32. The model is further from measurement, not closer. Gating alone does not restore energy; in-pupil phase and amplitude calibration is still needed.
- **Origin alignment:** replacing the checkpoint origin (1224.57, 1102.68 px) with the flat-field peak (1234, 1107 px) raised pilot correlation from −0.025 to 0.481 offline. Fixed transfer phases do not adapt to the new origin, so the transfer prediction gets worse after alignment.
- **Closed-loop A/B attribution (8 Dec):** the 40×40 energy hard gate failed. ΔEE was −0.0081 (0.2116 → 0.2035), core CV improved 2.403 → 2.255, and the low-frequency fraction rose 0.617 → 0.646.

## 5. Open discrepancies

1. **Root cause.** The beam-quality plan (11 Dec) says the gap is caused by a missing pupil gate. The revised root-cause analysis (10 Dec) says that conclusion was overturned: the model fits well inside r < 100 px and decorrelates outside it. I read only the first 55 lines of that document. Resolve this before citing either.
2. **Test counts.** The beam-quality plan cites 173 passing tests; the recalibration report cites 28 targeted tests. Confirm which is current.
3. **Robustness scan (11 Dec).** Cross wins at 10 of 10 radii. Star wins at 7 of 10 and loses at 180, 220 and 262 px. Its one win at 487 px is thin (ΔPearson +0.0045). The author calls the star result conditional, not robust. The 487 px value is a sweep point, not a measured radius.
4. **Pupil-gate radius is undecided.** Pre-registered criteria were frozen on 11 Dec: primary outer-region Pearson ≥ 0.15 with a lift ≥ 0.05 over the ungated baseline; peak ratio ≤ 0.20; energy outside the pupil ≤ 0.08. Gain is fixed at 1.0, and the capture needs at least 80 frames.

## 6. Beam-quality optimisation plans (11 Dec)

| # | Plan | Status |
|---|---|---|
| 1 | Forward-model recalibration (PSF split, pupil-gate geometry, exposure normalisation) | Code landed; awaiting bench |
| 2 | Forward-model origin alignment | Offline pass; awaiting bench |
| 3 | Pupil-gate constraint | Blocked on radius decision; not applied |
| 4 | Closed-loop route comparison on held-out shapes | One bench round, mixed; repeat needed |
| 5 | Exposure and capture calibration | Bias quantified; awaiting bench |

Frozen acceptance criteria (not to be relaxed): response factor β ∈ [0.75, 1.25]; direction cosine ≥ 0.8; differential SNR ≥ 6; reference drift ≤ 1 px; saturated frames = 0.

## 7. Limitations

- One verification run; no repeats yet.
- Planning documents dated 11 Dec describe the bench as awaiting restoration. Confirm its current state before scheduling new captures.
- Partly read: `forward_model_gap_rootcause_20261210.md` (lines 56 onward), `forward_recalib_apply_20261210.md` (line 81 onward), and the bench verification report beyond its first 75 lines.
- `forward_recalib_20261208/` contains figures only; I have not viewed them.
