"""Replay the evidence for each claimed improvement in the 2026-12-03 route-(b) work.

Read-only: checks the working-tree diff against HEAD, the written geometry JSON,
and the analysis result of the hardware short loop. Prints one PASS/FAIL line per
claim so the answer to "where is the improvement" is executable, not prose.

    python scripts/slm/replay_improvement_evidence_20261203.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "src/ao_shaping/optimizer/wfless/model_in_loop_shaping.py"
GEO = ROOT / "data/model_in_loop_hw/bench_geometry.json"
BAK = ROOT / "data/model_in_loop_hw/bench_geometry.json.bak_20261203"
ANALYSIS = ROOT / "report/shape_trials/pupil_b_shortloop_20261203/analysis.json"
CHECK = ROOT / "data/model_in_loop_hw_shortloop_20261203/shortloop_check.json"
WRITE_SCRIPT = ROOT / "scripts/slm/write_bench_geometry_20261203.py"


def head_diff(path: Path) -> str:
    return subprocess.run(
        ["git", "diff", "-U0", "HEAD", "--", str(path.relative_to(ROOT))],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    ).stdout


def main() -> None:
    results: list[tuple[str, bool, str]] = []
    diff = head_diff(MODEL)

    # 1. aperture 门控字段：schema + 默认值 + GATE 脚本 + 写入值
    has_field = "aperture_radius_panel_px: float = 0.0" in diff
    geo = json.loads(GEO.read_text(encoding="utf-8"))
    gate_src = WRITE_SCRIPT.read_text(encoding="utf-8")
    in_gate = "240 <= aperture <= 270" in gate_src
    passed = has_field and in_gate and geo["aperture_radius_panel_px"] == 262.0
    results.append((
        "aperture_radius_panel_px 门控", passed,
        f"diff字段={has_field} GATE断言={in_gate} 运行值={geo['aperture_radius_panel_px']}",
    ))

    # 2. tilt 三元组 + 推荐 scale 进入 notes（不自动改 geometry）
    triple = "-> tuple[float, float, float]" in diff
    rec = "RECOMMENDED corrected focal scale {:.4f}" in diff
    notes = geo["calibration_notes"]
    rec_value = rec and "7.2531" in notes and "UNTRUSTWORTHY" in notes
    not_used = geo["camera_px_per_model_px"] == 0.9231234723925487
    results.append((
        "tilt 越界只告警/推荐不改尺度", triple and rec and rec_value and not_used,
        f"三元组={triple} 推荐写入notes={rec_value} ramp尺度未变={not_used}",
    ))

    # 3. FOV cross-check 修复：去掉 2592 因子
    fov_fix = "fov_ratio = p_fft / camera_pixel_m" in diff and "2592.0 * camera_pixel_m" in diff
    fov_ok = "FOV cross-check 0.901" in notes
    results.append((
        "FOV cross-check 因子修复", fov_fix and fov_ok,
        f"diff修正={fov_fix} notes含0.901={fov_ok}",
    ))

    # 4. 包裹相位：只在 sweep 模型拟合路径，不在 _zernike_phase 本身
    mod_in_fit = "np.mod(" in diff and "_zernike_phase(" in diff
    source = MODEL.read_text(encoding="utf-8")
    zp = source[source.index("def _zernike_phase("):]
    zp = zp[: zp.index("\ndef ")] if "\ndef " in zp else zp
    no_mod_in_helper = "np.mod" not in zp
    results.append((
        "sweep 模型相位 mod 2π（范围仅拟合路径）", mod_in_fit and no_mod_in_helper,
        f"拟合处mod={mod_in_fit} _zernike_phase内无mod={no_mod_in_helper}",
    ))

    # 5. 写入可回溯：备份存在 + 几何写入值 + round-trip 自检通过
    bak = json.loads(BAK.read_text(encoding="utf-8"))
    check = json.loads(CHECK.read_text(encoding="utf-8"))
    roundtrip = check.get("stage_shape_dry_run") == "ok" and not check.get("device_opened")
    backup_differs = bak.get("beam_waist_panel_px") != geo.get("beam_waist_panel_px") or \
        bak.get("camera_px_per_model_px") != geo.get("camera_px_per_model_px")
    results.append((
        "几何写入 + 备份 + round-trip", bak is not None and roundtrip and backup_differs,
        f"备份存在={BAK.exists()} roundtrip={roundtrip} 备份/现值不同={backup_differs}",
    ))

    # 6. 设备效果：CV/flat 改善；EE 未改善（如实记录）
    a = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    mb, ms = a["metrics"]["before"], a["metrics"]["shaped"]
    cv_better = ms["uniformity_cv"] < mb["uniformity_cv"]
    flat_better = ms["flatness_factor"] > mb["flatness_factor"]
    ee_worse = ms["encircled_energy"] < mb["encircled_energy"]
    results.append((
        "设备效果如实判读（CV/flat 改善、EE 下降）", cv_better and flat_better and ee_worse,
        f"CV {mb['uniformity_cv']:.4f}->{ms['uniformity_cv']:.4f}; "
        f"flat {mb['flatness_factor']:.4f}->{ms['flatness_factor']:.4f}; "
        f"EE {mb['encircled_energy']:.5f}->{ms['encircled_energy']:.5f}",
    ))

    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not all(ok for _, ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
