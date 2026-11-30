"""下一实验（B-1 / B-2）的离线就绪预检。

只读归档产物与脚本，**不 import `ao_shaping.drivers`、不打开设备、不下发相位**。
退出码 0 = 离线就绪（可进入书面许可流程）；非 0 = 有 FAIL 项，逐条打印。

检查项
------
1. 物理预测模型 ``forward_fit.json`` 存在，含 ``models.M1_defocus`` 与 ``ramp_matrix``；
   用该模型对全零相位 ``predict`` 一次，确认输出可裁剪成 ``CROP×CROP``。
2. 三档归档 ladder（amp 0.02 / 0.05 / 0.10）目录与 ``pass1``/``pass2`` 的
   ``manifest.json`` 齐全——新采集沿用同一落盘结构。
3. 四个离线脚本的 ``--self-test`` 全部通过。
4. 四份报告 JSON 存在且 schema 非空。
5. 打印 B-1 采集参数块（模式 / 幅度 / 帧数 / 重复 / 相位约定 / 判据）。

用法::

    python scripts/slm/next_bench_precheck_20261130.py
    python scripts/slm/next_bench_precheck_20261130.py --self-test
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(ROOT / "src")):
    if _entry not in sys.path:  # pragma: no cover - 直接运行脚本时
        sys.path.insert(0, _entry)

from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    FrozenDefocusParameters,
)

FIT = ROOT / "data/debug/slm_transfer/defocus_forward_20261107_focus_r2_fit/forward_fit.json"
DBG = ROOT / "data/debug/slm_transfer"
LADDERS = {
    0.02: DBG / "issue234_amp02_screen_20261107",
    0.05: DBG / "issue234_amp05_screen_20261107",
    0.10: DBG / "issue234_single_mode_screen_20261107",
}
PASSES = ("pass1", "pass2")
CROP = 128
MODES = tuple(range(5, 12))
B1_CRITERION = (0.8, 1.25)

SELF_TEST_SCRIPTS = (
    "scripts/slm/efficiency_match_overlap_recompute_20261130.py",
    "scripts/slm/paired_baseline_comparison_20261130.py",
    "scripts/slm/closed_loop_gain_calibration_20261130.py",
    "scripts/slm/single_mode_response_ratio_20261130.py",
)
REPORTS = (
    "report/shape_trials/efficiency_match_overlap_recompute_20261130/window_table.json",
    "report/shape_trials/c0_paired_baseline_20261130/c0_paired_baseline.json",
    "report/shape_trials/closed_loop_gain_calibration_20261130/gain_calibration.json",
    "report/shape_trials/single_mode_response_ratio_20261130/response_ratio.json",
)


@dataclass
class Check:
    """一条预检结果。"""

    name: str
    ok: bool
    detail: str = ""
    soft: bool = field(default=False)


def build_forward() -> tuple[FrozenDefocusForward, tuple[float, float]]:
    """按 ``single_mode_response_ratio_20261130.py`` 同口径构建冻结前向。"""
    fit = json.loads(FIT.read_text(encoding="utf-8"))
    model = fit["models"]["M1_defocus"]
    ramp = fit["ramp_matrix"]
    import numpy as np

    origin = np.asarray(model["origin"], dtype=np.float64)
    params = FrozenDefocusParameters(
        defocus_diopter=model["defocus_diopter"],
        origin_xy=(float(origin[0]), float(origin[1])),
        amplitude_center_xy=tuple(model["amplitude_center"]),
        amplitude_width_xy=tuple(model["amplitude_width"]),
        residual_noll_radians={},
        gain=model["gain"],
        background=model["background"],
        sigma_ccd_px=0.0,
        ramp_matrix=((ramp[0][0], ramp[0][1]), (ramp[1][0], ramp[1][1])),
        phase_sign=-1.0,
        phase_sign_scope="command",
    )
    yy, xx = np.mgrid[:CROP, :CROP].astype(np.float64)
    camera_xy = np.stack([xx + origin[0] - CROP / 2, yy + origin[1] - CROP / 2], axis=-1)
    return FrozenDefocusForward(params, camera_xy, device="cpu"), (float(origin[0]), float(origin[1]))


def check_model() -> list[Check]:
    """物理预测模型可加载、可预测。"""
    checks: list[Check] = []
    if not FIT.is_file():
        return [Check("物理预测模型文件", False, f"缺少 {FIT.relative_to(ROOT)}")]
    fit = json.loads(FIT.read_text(encoding="utf-8"))
    ok = "M1_defocus" in fit.get("models", {}) and "ramp_matrix" in fit
    checks.append(Check("forward_fit.json 结构", ok, "models.M1_defocus + ramp_matrix"))
    if not ok:
        return checks

    import numpy as np

    try:
        forward, origin = build_forward()
        out = np.asarray(forward.predict(np.zeros((CROP, CROP), dtype=np.float32)))
        shape_ok = out.ndim == 3 and out.shape[-2:] == (CROP, CROP)
        checks.append(Check("M1_defocus predict 形状", shape_ok, f"{tuple(out.shape)}"))
        checks.append(
            Check(
                "origin 裁剪 (r0/r1 参考)",
                True,
                f"origin = ({origin[0]:.2f}, {origin[1]:.2f})；P0-1 窗口 r0=48/r1=60 仅作对照",
            )
        )
    except Exception as exc:
        checks.append(Check("M1_defocus predict", False, repr(exc)))
    return checks


def check_ladders() -> list[Check]:
    """三档 ladder 的落盘结构齐全（新采集沿用）。"""
    checks: list[Check] = []
    for amp, run in sorted(LADDERS.items()):
        if not run.is_dir():
            checks.append(Check(f"ladder amp={amp:.2f}", False, f"缺少 {run.relative_to(ROOT)}"))
            continue
        missing = [
            f"{run_pass}/manifest.json"
            for run_pass in PASSES
            if not (run / run_pass / "manifest.json").is_file()
        ]
        checks.append(
            Check(
                f"ladder amp={amp:.2f}",
                not missing,
                "pass1/pass2 manifest 齐全" if not missing else f"缺 {', '.join(missing)}",
            )
        )
    return checks


def check_self_tests() -> list[Check]:
    """四个离线脚本的 --self-test。"""
    checks: list[Check] = []
    for script in SELF_TEST_SCRIPTS:
        path = ROOT / script
        if not path.is_file():
            checks.append(Check(f"self-test {Path(script).name}", False, "脚本缺失"))
            continue
        proc = subprocess.run(
            [sys.executable, script, "--self-test"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        tail = (proc.stdout + proc.stderr).strip().splitlines()
        checks.append(
            Check(
                f"self-test {Path(script).name}",
                proc.returncode == 0,
                tail[-1] if tail else f"rc={proc.returncode}",
            )
        )
    return checks


def check_reports() -> list[Check]:
    """四份报告 JSON 存在且可解析。"""
    checks: list[Check] = []
    for rel in REPORTS:
        path = ROOT / rel
        if not path.is_file():
            checks.append(Check(f"报告 {Path(rel).parent.name}", False, "缺失"))
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            checks.append(Check(f"报告 {Path(rel).parent.name}", False, f"JSON 解析失败: {exc}"))
            continue
        schema = data.get("schema")
        checks.append(Check(f"报告 {Path(rel).parent.name}", bool(schema), str(schema)))
    return checks


def b1_block() -> list[str]:
    """B-1 采集参数块（打印给操作者）。"""
    low, high = B1_CRITERION
    return [
        "B-1 单模响应标定（A7 实验闭环）",
        f"  物理预测模型 : {FIT.relative_to(ROOT)}（models.M1_defocus / ramp_matrix）",
        f"  模式     : Z{MODES[0]}–Z{MODES[-1]}（{len(MODES)} 个）",
        "  幅度     : ±0.10 rad（单档；三档仅作线性检查）",
        "  帧数     : 每相位 5 帧",
        "  重复     : ABBA 交替 6 次；± 两相位紧邻交替以压漂移",
        "  相位约定 : phase_sign = -1.0，phase_sign_scope = \"command\"，crop 128×128 居中于 origin",
        "  落盘     : 每相位 NPZ 含 model_phase + 逐帧 raw_frames；manifest 含 label/file/exposure_ms/saturation_pixels",
        f"  判据     : response_ratio ∈ {low}–{high}；β·amp 三档恒定；先验方向 corr ≥ 0.5",
    ]


def run_checks() -> list[Check]:
    """全部检查。"""
    return (
        check_model()
        + check_ladders()
        + check_self_tests()
        + check_reports()
    )


def self_test() -> int:
    """合成自检：判定逻辑与参数块。"""
    assert Check("x", True).ok
    checks = [Check("a", True), Check("b", False), Check("c", False, soft=True)]
    hard_fail = [c for c in checks if not c.ok and not c.soft]
    assert len(hard_fail) == 1
    block = "\n".join(b1_block())
    assert "±0.10 rad" in block and "ABBA" in block and "response_ratio" in block
    assert len(MODES) == 7 and MODES[0] == 5 and MODES[-1] == 11
    print("self-test: all checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true", help="运行合成自检")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    checks = run_checks()
    width = max(len(c.name) for c in checks)
    print("离线就绪预检（B-1 / B-2；未占用设备）")
    print("-" * (width + 40))
    for check in checks:
        mark = "PASS" if check.ok else ("WARN" if check.soft else "FAIL")
        print(f"[{mark}] {check.name:<{width}}  {check.detail}")
    print("-" * (width + 40))
    for line in b1_block():
        print(line)

    hard_fail = [c for c in checks if not c.ok and not c.soft]
    print()
    if hard_fail:
        print(f"结果：FAIL（{len(hard_fail)} 项）—— 先修复再申请实验许可。")
        return 1
    print("结果：PASS —— 离线就绪；设备连通性与实验许可另行按 hardware_discipline.md 执行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
