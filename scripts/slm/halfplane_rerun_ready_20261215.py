"""Offline readiness check for the #267 half-plane (y axis) rerun.

The laser is down: this module never touches SLM / CCD / laser, never acquires
``bench.lock`` and never runs the device path of the acquisition script.  It only
reads frozen artifacts, checks that the acquisition script still matches the
frozen pre-registration, and emits a rerun command checklist.

Outputs (written only under data/debug/target_phase_next_capture_20261215/):
  * halfplane_rerun_ready.json
  * halfplane_rerun_ready.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_REL = "scripts/slm/hwverify_halfplane_20261214.py"
PLAN_REL = "report/beam-shaping/logs/plans/issue267_halfplane_pupil_edge_20261214.md"
PRECHECK_REL = "data/capture/modulation_precheck_postrotation_20261215/manifest.json"
Y_RUN_REL = "data/capture/halfplane_boundary_20261215_y"
OUT_REL = "data/debug/target_phase_next_capture_20261215"

# Frozen constants transcribed from report/beam-shaping/logs/plans/issue267_halfplane_pupil_edge_20261214.md
# (§1.1, §2, §3).  These are checked against the *source text* of the acquisition
# script; the check deliberately refuses to pass if a threshold was relaxed.
FROZEN_CONSTANTS: list[tuple[str, str, str]] = [
    ("panel_hw", r"PANEL_H,\s*PANEL_W\s*=\s*1200,\s*1920", "1920x1200 panel"),
    ("period", r"\bPERIOD\s*=\s*32\b", "PERIOD = 32 px"),
    ("encoding", r"\bENCODING_SCALE\s*=\s*993\b", "2pi grey encoding 993"),
    ("first_order_half", r"\bFIRST_ORDER_HALF\s*=\s*64\b", "first-order half window 64 cam px"),
    ("pupil_centre", r"PUPIL_CENTRE_PANEL\s*=\s*\(1320\.0,\s*824\.5\)", "post-rotation centre (1320.0, 824.5)"),
    ("centre_tol", r"\bCENTRE_PRIOR_TOL\s*=\s*80\.0\b", "C6 centre tolerance 80 px"),
    ("sweep_x", r"SWEEP_X\s*=\s*\(780\.0,\s*1860\.0,\s*15\.0\)", "x sweep (780, 1860, 15)"),
    ("sweep_y", r"SWEEP_Y\s*=\s*\(420\.0,\s*1190\.0,\s*15\.0\)", "y sweep (420, 1190, 15)"),
    ("exposure_cap", r"\bEXPOSURE_CAP_MS\s*=\s*0\.1\b", "exposure cap 0.1 ms"),
    ("two_pass_r_tol", r"\bTWO_PASS_R_TOL\s*=\s*4\.0\b", "two-pass |dR| <= 4.0 px"),
    ("two_pass_dstar_tol", r"\bTWO_PASS_DSTAR_TOL\s*=\s*4\.0\b", "two-pass |dd*| <= 4.0 px"),
    ("dstar_level", r"\bDSTAR_LEVEL_FRAC\s*=\s*0\.05\b", "d* at 95% drop"),
    ("precheck_gate_hi", r"\bMOD_RATIO_GATE_HI\s*=\s*0\.95\b", "precheck centre ratio < 0.95"),
    ("precheck_radius", r"\bPRECHECK_RADIUS\s*=\s*360\.0\b", "precheck half-disc R=360"),
    ("min_shift", r"\bMIN_SHIFT_CAM\s*=\s*150\.0\b", "C2 first-order separation 150 cam px"),
    ("signal_min_range", r"\bSIGNAL_MIN_RANGE\s*=\s*500\.0\b", "C3 signal range 500 counts"),
    ("signal_min_snr", r"\bSIGNAL_MIN_SNR\s*=\s*20\.0\b", "C3 SNR >= 20"),
    ("mono_reversal", r"\bMONO_MAX_REVERSAL\s*=\s*0\.10\b", "C4 reversal <= 0.10"),
    ("fit_max_resid", r"\bFIT_MAX_RESID\s*=\s*0\.05\b", "C5 RMS residual <= 0.05 x range"),
    ("fit_stab_r", r"\bFIT_STABILITY_R_TOL\s*=\s*0\.10\b", "C5b R quad/lin <= 10%"),
    ("fit_stab_cx", r"\bFIT_STABILITY_CX_TOL\s*=\s*40\.0\b", "C5b cx quad/lin <= 40 px"),
]

RERUN_OUT = "data/capture/halfplane_boundary_20261215_y_rerun1"
X_OUT = "data/capture/halfplane_boundary_20261215_x_rerun1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少必需证据文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _cmd(out: str, axis: str) -> str:
    return (
        '.venv\\Scripts\\python.exe scripts/slm/hwverify_halfplane_20261214.py '
        f'--out {out} --axis {axis} --exposure-ms 0.02 '
        '--wait-until-idle 900 --post-acquire-delay-s 210 '
        '--precheck-manifest data/capture/modulation_precheck_postrotation_20261215/manifest.json'
    )


def build_report() -> dict[str, Any]:
    script_path = REPO_ROOT / SCRIPT_REL
    plan_path = REPO_ROOT / PLAN_REL
    precheck_path = REPO_ROOT / PRECHECK_REL
    ydir = REPO_ROOT / Y_RUN_REL

    src = script_path.read_text(encoding="utf-8")
    checks: dict[str, bool] = {}
    for key, pattern, _desc in FROZEN_CONSTANTS:
        checks[key] = bool(re.search(pattern, src))

    precheck = _load_json(precheck_path)
    pc_checks = dict((precheck.get("judge") or {}).get("checks") or {})
    r_post = float(precheck.get("R_post", float("nan")))
    pre_exposure = float((precheck.get("exposure") or {}).get("final_ms", float("nan")))
    precheck_ok = bool(
        precheck.get("verdict") == "PASS"
        and all(pc_checks.get(k) is True for k in ("P1", "P2", "P3", "P4", "P5", "R0_pair"))
        and 0.05 < r_post < 0.95
        and pre_exposure <= 0.1
    )

    summary = _load_json(ydir / "summary.json")
    manifest = _load_json(ydir / "halfplane_manifest.json")
    ycfg = _load_json(ydir / "config.json")
    release = _load_json(ydir / "device_release.json")
    frames = sorted((ydir / "frames").glob("*.npy"))
    axis_y = ((summary.get("axis_status") or {}).get("y") or {})

    diff_r = float(axis_y.get("two_pass_diff_px", float("nan")))
    diff_d = float(axis_y.get("two_pass_dstar_diff_px", float("nan")))
    hard_fail_preserved = bool(
        summary.get("verdict") == "PUPIL_RADIUS_HARD_FAIL"
        and axis_y.get("status") == "hard_fail"
        and axis_y.get("two_pass_r_ok") is False
        and diff_r > 4.0
        and axis_y.get("two_pass_dstar_ok") is True
        and diff_d <= 4.0
        and "y.C5b_fit_stability" in (summary.get("criterion_fails") or [])
    )
    release_ok = bool(
        release.get("slm_closed") is True
        and release.get("camera_closed") is True
        and release.get("lock_released") is True
        and all((manifest.get("cleanup") or {}).get(k) is True for k in ("slm_closed", "camera_closed", "lock_released"))
    )

    watched = {
        "script": script_path,
        "plan": plan_path,
        "precheck_manifest": precheck_path,
        "y_summary": ydir / "summary.json",
        "y_manifest": ydir / "halfplane_manifest.json",
        "y_config": ydir / "config.json",
        "y_release": ydir / "device_release.json",
    }
    return {
        "schema": "halfplane-rerun-ready/1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device_touched": False,
        "note": "激光下线；本检查全程离线，不打开设备、不获取锁、不重采；hard_fail 结论不改写。",
        "frozen_constants": {
            "all_match": all(checks.values()),
            "checks": checks,
            "source_sha256": _sha256(script_path),
            "plan_sha256": _sha256(plan_path),
        },
        "precheck": {
            "pass": precheck_ok,
            "verdict": precheck.get("verdict"),
            "checks": pc_checks,
            "R_post": r_post,
            "exposure_final_ms": pre_exposure,
            "sha256": _sha256(precheck_path),
        },
        "existing_y_hard_fail": {
            "preserved_unchanged": hard_fail_preserved,
            "verdict": summary.get("verdict"),
            "status": axis_y.get("status"),
            "R_pass1_px": axis_y.get("R_pass1"),
            "R_pass2_px": axis_y.get("R_pass2"),
            "abs_dR_px": diff_r,
            "two_pass_r_tol_px": 4.0,
            "two_pass_r_ok": axis_y.get("two_pass_r_ok"),
            "dstar_pass1_px": axis_y.get("d_star_pass1_px"),
            "dstar_pass2_px": axis_y.get("d_star_pass2_px"),
            "abs_ddstar_px": diff_d,
            "two_pass_dstar_ok": axis_y.get("two_pass_dstar_ok"),
            "criterion_fails": summary.get("criterion_fails"),
            "frame_count": len(frames),
            "centre_deviation_px": summary.get("centre_deviation_px"),
            "exposure_ms": (manifest.get("exposure") or {}).get("final_ms"),
            "release_ok": release_ok,
            "config_sha256": _sha256(ydir / "config.json"),
            "summary_sha256": _sha256(ydir / "summary.json"),
            "manifest_sha256": _sha256(ydir / "halfplane_manifest.json"),
        },
        "watched_sha256": {k: _sha256(v) for k, v in watched.items()},
        "next_capture_command_y": _cmd(RERUN_OUT, "y"),
        "next_capture_command_x_optional": _cmd(X_OUT, "x"),
        "preconditions": [
            "设备放行后确认 SLM #1 驱动板入口可用、Daheng CCD/1064 nm 激光空闲、bench.lock 可取。",
            "使用全新 --out 目录（脚本不会拒绝非空目录，禁止覆盖 y hard_fail 证据）。",
            "曝光 --exposure-ms 0.02 <= 冻结上限 0.1 ms；峰值远离 4095，饱和像素数必须为 0。",
            "新几何调制预检 manifest 必须为 PASS（P1–P5、R0_pair 全真，0.05<R_post<0.95）。",
            "两遍独立参考帧、独立扫描；|ΔR|<=4.0 px 与 |Δd*|<=4.0 px 同时满足才接受。",
            "采集后确认 device_release.json 三个 true，且 config.json 在采集前冻结。",
            "本次 y hard_fail 不因重跑自动翻案；新结果须单独判定并如实记录。",
        ],
        "x_axis_note": (
            "x 轴在 2026-12-14 的旧运行中于调制预检阶段硬失败（中心强度比 0.959 > 0.95），"
            "新几何预检通过后尚未成功采集；如放行且时间允许可用 --axis x 单独重跑，门限完全相同。"
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    y = report["existing_y_hard_fail"]
    pc = report["precheck"]
    lines = [
        "# #267 半平面边界扫描（y 轴）重跑就绪检查",
        "",
        "> 激光下线：本次为纯离线核对，不打开 SLM/CCD/激光、不获取 bench.lock、不重采。",
        "> **既有 y 轴结论保持 `PUPIL_RADIUS_HARD_FAIL`（hard_fail），门限未放宽、未重采、不改写。**",
        "",
        "## 1. 冻结脚本与计划一致性",
        "",
        f"- 脚本常量与冻结预注册一致：{'是' if report['frozen_constants']['all_match'] else '否'}",
        f"- 核验脚本 SHA256：`{report['frozen_constants']['source_sha256']}`",
        f"- 冻结计划 SHA256：`{report['frozen_constants']['plan_sha256']}`",
        "- 关键门：R 两遍差 ≤4.0 px、d* 两遍差 ≤4.0 px、曝光 ≤0.1 ms、中心先验 (1320.0, 824.5)。",
        "",
        "## 2. 前置预检（解锁条件）",
        "",
        f"- 结论：{pc['verdict']}（通过={pc['pass']}），R_post={pc['R_post']:.6f}，曝光={pc['exposure_final_ms']} ms。",
        f"- manifest SHA256：`{pc['sha256']}`。",
        "",
        "## 3. 既有 y 轴硬失败证据（原样保留）",
        "",
        f"- verdict={y['verdict']}，status={y['status']}，保留完整={y['preserved_unchanged']}。",
        f"- R1={y['R_pass1_px']:.4f}、R2={y['R_pass2_px']:.4f}，|ΔR|={y['abs_dR_px']:.6f} px > 4.0 → 半径门不过。",
        f"- d*1={y['dstar_pass1_px']:.4f}、d*2={y['dstar_pass2_px']:.4f}，|Δd*|={y['abs_ddstar_px']:.6f} px ≤ 4.0 → 位移门通过。",
        f"- criterion_fails={json.dumps(y['criterion_fails'], ensure_ascii=False)}，帧数={y['frame_count']}，设备释放三 true={y['release_ok']}。",
        f"- config SHA256：`{y['config_sha256']}`。",
        "",
        "## 4. 下次上机命令（本次不执行）",
        "",
        "```powershell",
        report["next_capture_command_y"],
        "```",
        "",
        "x 轴可选（同样门限，旧运行只到预检即硬失败）：",
        "",
        "```powershell",
        report["next_capture_command_x_optional"],
        "```",
        "",
        "## 5. 前置检查清单",
        "",
    ]
    lines.extend(f"- {item}" for item in report["preconditions"])
    lines.extend(["", report.get("x_axis_note", ""), ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT_REL, help="输出目录（默认本轮 debug 目录）")
    parser.add_argument("--check", action="store_true", help="仅检查并打印结论，不写文件")
    args = parser.parse_args(argv)

    report = build_report()
    ok = bool(
        report["frozen_constants"]["all_match"]
        and report["precheck"]["pass"]
        and report["existing_y_hard_fail"]["preserved_unchanged"]
        and report["existing_y_hard_fail"]["release_ok"]
        and report["existing_y_hard_fail"]["frame_count"] == 104
    )
    print(f"halfplane rerun readiness: {'READY' if ok else 'NOT_READY'}")
    print(f"frozen constants match: {report['frozen_constants']['all_match']}")
    print(f"precheck PASS: {report['precheck']['pass']}")
    print(f"y hard_fail preserved: {report['existing_y_hard_fail']['preserved_unchanged']}")
    print(f"command: {report['next_capture_command_y']}")
    if args.check:
        return 0 if ok else 1

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "halfplane_rerun_ready.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "halfplane_rerun_ready.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote: {out / 'halfplane_rerun_ready.json'}")
    print(f"wrote: {out / 'halfplane_rerun_ready.md'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
