#!/usr/bin/env python3
"""多形状验收 pilot 的实验采集驱动（2026-11-28）。

**只做两件事**：把已有加锁外壳
(``scripts/slm/validate_transfer_shapes_hardware.py --wait-until-idle --execute``)
按 pilot 参数调起来；跑完后用离线探针
(``scripts/slm/pilot_multishape_acceptance_probe_20261128.py``) 判读本次运行，
按形状给出 ``seed`` / ``final`` 的 ``target_pearson`` / ``ee_roi`` / ``cv``。

本脚本**不直接打开相机或 SLM**，不新增加锁逻辑——设备访问全部经外壳完成，
因此 ``device_lock.json`` 仍由外壳写进本次 ``--out``。

pilot ≠ 验收：输出只用于判断阈值可否达，不产出通过/不通过结论。阈值冻结流程见
``docs/dev/transfer_multishape_acceptance_prereg_20261128.md``。

用法::

    # 1) 空跑：打印将要执行的外壳命令并做前置自检（不碰设备）
    python scripts/slm/pilot_multishape_acceptance_live_20261128.py \
        --checkpoint data/slm_models/<SLM 序列号>/latest/frozen_parameters.json \
        --out data/debug/slm_transfer/pilot_multishape_20261129

    # 2) 只判读一个已归档运行（纯离线，可反复跑）
    python scripts/slm/pilot_multishape_acceptance_live_20261128.py \
        --from-run data/debug/slm_transfer/live_no_gs_cv_20261024 \
        --report data/debug/pilot_multishape_live_20261024.json

    # 3) 实验：先做六步光路探测并读当日 agent_notes，再执行
    python scripts/slm/pilot_multishape_acceptance_live_20261128.py \
        --checkpoint data/slm_models/<SLM 序列号>/latest/frozen_parameters.json \
        --out data/debug/slm_transfer/pilot_multishape_20261129 \
        --execute --wait-until-idle 900
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
HARDWARE_WRAPPER = HERE / "validate_transfer_shapes_hardware.py"
PROBE_SCRIPT = HERE / "pilot_multishape_acceptance_probe_20261128.py"
ANALYZE_SCRIPT = HERE / "analyze_pilot_run_20261128.py"

PILOT_SHAPES = ("square", "triangle", "circle", "star")
CHAMPION_NAME = "{shape}_champion.json"

# 与离线探针一致：先验参考线，未冻结，仅用于判断可达性。
PILOT_REFERENCE: dict[str, float] = {
    "target_pearson_min": 0.85,
    "ee_roi_min": 0.70,
    "cv_max": 0.30,
}


def _load_probe() -> Any:
    """把离线探针脚本按路径导入（同目录脚本，非包内模块）。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "pilot_multishape_acceptance_probe_20261128", PROBE_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法导入探针脚本：{PROBE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _with_default_bit_depth(forwarded: list[str]) -> list[str]:
    """默认按 12-bit 采集；``forwarded`` 里显式给了 ``--bit-depth`` 则尊重调用方。

    2026-11-28 实验实测：不传该参数时链路跑在 8-bit（``full_scale=255``），
    ``fixed_exposure_ms=2.0`` 直接把目标打满 255 触发饱和门禁；12-bit 下
    0.2 ms 峰值 1781/4095、零饱和。
    """
    if "--bit-depth" in forwarded:
        return list(forwarded)
    return ["--bit-depth", "12", *forwarded]


def _with_default_recording(forwarded: list[str]) -> list[str]:
    """默认打开逐形状/逐块/逐迭代记录（``validate.py`` 的两个开关）。

    ``--dump-history`` 写 ``history/<shape>.jsonl``（每步 ``gradient_norm`` /
    ``increment_rms`` / ``phase_rms`` 等 ``terms``），``--timing-out`` 写
    ``timing.jsonl``（每形状迭代数、墙钟、末态 ``model_cv``）。2026-11-28 的
    pilot 没传这两个开关，事后只能靠 ``iterations.pkl`` 反推时间线。
    """
    out = list(forwarded)
    for flag in ("--dump-history", "--timing-out"):
        if flag not in out:
            out.append(flag)
    return out


def _build_wrapper_command(
    checkpoint: Path, out: Path, shapes: list[str], forwarded: list[str]
) -> list[str]:
    """构成外壳命令；``--wait-until-idle`` 与 ``--execute`` 由调用方决定。"""
    cmd = [
        sys.executable,
        str(HARDWARE_WRAPPER),
        "--execute",
        "--checkpoint",
        str(checkpoint),
        "--out",
        str(out),
        "--shapes",
        *shapes,
    ]
    cmd.extend(_with_default_bit_depth(_with_default_recording(forwarded)))
    return cmd


def _run_offline_analysis(run_dir: Path, device: str | None = None) -> int:
    """采集结束后立刻离线复盘（只读运行目录，不碰设备）。

    产出 ``<run>/offline_analysis.json``：物理预测模型 vs 实测逐标签比对 + 各阶段
    墙钟 + 逐迭代模型侧 cv / ee_roi / target_pearson。失败不算采集失败。
    """
    if not ANALYZE_SCRIPT.is_file():
        print(f"跳过离线复盘：找不到 {ANALYZE_SCRIPT}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(ANALYZE_SCRIPT), "--run", str(run_dir)]
    if device:
        cmd.extend(["--device", device])
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return proc.returncode


def _preflight(
    checkpoint: Path | None,
    out: Path | None,
    shapes: list[str],
    forwarded: list[str] | None = None,
) -> list[str]:
    """返回阻断性问题（空列表表示可以实验）。"""
    problems: list[str] = []
    if checkpoint is None:
        problems.append("缺 --checkpoint（冻结参数 frozen_parameters.json）")
    elif not checkpoint.is_file():
        problems.append(f"--checkpoint 不存在：{checkpoint}")
    if out is None:
        problems.append("缺 --out（本次运行目录）")
    elif out.exists() and any(out.iterdir()):
        problems.append(f"--out 已存在且非空：{out}（pilot 不得与旧运行混目录）")
    unknown = [s for s in shapes if s not in PILOT_SHAPES]
    if unknown:
        problems.append(f"未知形状 {unknown}，pilot 只接受 {list(PILOT_SHAPES)}")
    if forwarded is not None and "--zero-xy" not in forwarded:
        # validate_transfer_shapes.py 把 --zero-xy 声明为必填；缺了会以 exit 2
        # 在 argparse 阶段直接失败，设备白占一次锁。
        problems.append(
            "缺 --zero-xy（validate 必填；取当日光路探测的 0 级质心，形如 "
            "--forward --zero-xy X Y）"
        )
    if not HARDWARE_WRAPPER.is_file():
        problems.append(f"缺加锁外壳：{HARDWARE_WRAPPER}")
    if not PROBE_SCRIPT.is_file():
        problems.append(f"缺离线探针：{PROBE_SCRIPT}")
    return problems


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _stage_stats(
    rows: list[dict[str, Any]], shape: str, stage: str
) -> dict[str, Any] | None:
    """某形状某阶段（``seed`` / ``final``）的帧级指标汇总。"""
    wanted = f"{shape}_{stage}"
    entries = [r for r in rows if r["label"] == wanted]
    if not entries:
        return None
    per_frame = [f for e in entries for f in e["per_frame"]]
    out: dict[str, Any] = {"rows": len(entries), "frames": len(per_frame)}
    for field in ("target_pearson", "ee_roi", "cv"):
        values = [float(f[field]) for f in per_frame if f.get(field) is not None]
        out[field] = (
            {
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
            }
            if values
            else None
        )
    out["clipped_px"] = sum(int(e["clipped_px"]) for e in entries)
    return out


def _champion_best_cv(run: Path, shape: str) -> float | None:
    path = run / CHAMPION_NAME.format(shape=shape)
    if not path.is_file():
        return None
    payload = _read_json(path)
    value = payload.get("best_cv") if isinstance(payload, dict) else None
    return float(value) if isinstance(value, (int, float)) else None


def _row_full_scale(row: dict[str, Any], fallback: float | None) -> float | None:
    """逐行解析饱和满量程：CLI 优先，其次用采集时记进 manifest 的那一份。

    2026-11-28 pilot 复盘发现：不传 ``--full-scale`` 时探针只能按帧最大值猜，
    12-bit 装在 uint16 容器里会被猜成 65535，于是 ``clipped_px`` 恒为 0。
    manifest 里本来就有采集端写下的 ``full_scale``（本 run 为 4095），用它最诚实。
    """
    if fallback is not None:
        return float(fallback)
    recorded = row.get("full_scale")
    return float(recorded) if isinstance(recorded, (int, float)) else None


def _judge_run(run: Path, full_scale: float | None) -> dict[str, Any]:
    """用离线探针判读一次运行，输出 seed/final 对照。"""
    probe = _load_probe()
    manifest = run / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"运行目录缺 manifest.json：{run}")

    rows = [
        probe._probe_row(run, row, _row_full_scale(row, full_scale))
        for row in _load_json_rows(manifest)
        if probe._shape_of(str(row.get("label", ""))) is not None
    ]

    per_shape: dict[str, Any] = {}
    for shape in PILOT_SHAPES:
        seed = _stage_stats(rows, shape, "seed")
        final = _stage_stats(rows, shape, "final")
        if seed is None and final is None:
            continue
        entry: dict[str, Any] = {"seed": seed, "final": final}
        entry["champion_best_cv"] = _champion_best_cv(run, shape)
        if seed and final and seed["cv"] and final["cv"]:
            entry["cv_gain"] = seed["cv"]["median"] - final["cv"]["median"]
            entry["cv_gain_relative"] = (
                entry["cv_gain"] / seed["cv"]["median"]
                if seed["cv"]["median"]
                else None
            )
        per_shape[shape] = entry

    return {
        "pilot_only": True,
        "note": (
            "pilot 可达性判读，不是验收结论；阈值未冻结，见 "
            "docs/dev/transfer_multishape_acceptance_prereg_20261128.md"
        ),
        "run": str(run),
        "pilot_reference": PILOT_REFERENCE,
        "per_shape": per_shape,
        "reachability": _reachability(per_shape),
        "rows": rows,
    }


def _load_json_rows(manifest: Path) -> list[dict[str, Any]]:
    rows = _read_json(manifest)
    if not isinstance(rows, list):
        raise ValueError(f"manifest.json 不是列表：{manifest}")
    return rows


def _reachability(per_shape: dict[str, Any]) -> dict[str, Any]:
    """逐形状判「final 是否落在先验参考线内」——仅用于 pilot 讨论。"""
    verdict: dict[str, Any] = {}
    for shape, entry in per_shape.items():
        final = entry.get("final")
        if not final:
            verdict[shape] = {"note": "缺 final 采集，无法判断"}
            continue
        pearson = final.get("target_pearson")
        ee = final.get("ee_roi")
        cv = final.get("cv")
        verdict[shape] = {
            "pearson_ok": None
            if pearson is None
            else pearson["median"] >= PILOT_REFERENCE["target_pearson_min"],
            "ee_ok": None
            if ee is None
            else ee["median"] >= PILOT_REFERENCE["ee_roi_min"],
            "cv_ok": None if cv is None else cv["median"] <= PILOT_REFERENCE["cv_max"],
            "no_clipping": int(final.get("clipped_px", 0)) == 0,
        }
    return verdict


def _print_report(report: dict[str, Any]) -> None:
    print(f"\n=== pilot 判读：{report['run']} ===")
    header = f"{'shape':<10}{'stage':<8}{'pearson':>10}{'ee_roi':>10}{'cv':>10}{'clipped':>9}"
    print(header)
    print("-" * len(header))
    for shape, entry in report["per_shape"].items():
        for stage in ("seed", "final"):
            stats = entry.get(stage)
            if not stats:
                continue
            cells = []
            for field in ("target_pearson", "ee_roi", "cv"):
                value = stats.get(field)
                cells.append("n/a" if value is None else f"{value['median']:.3f}")
            print(
                f"{shape:<10}{stage:<8}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}"
                f"{stats.get('clipped_px', 0):>9}"
            )
        if entry.get("cv_gain_relative") is not None:
            print(
                f"{'':<10}{'Δcv':<8}{'':>10}{'':>10}{entry['cv_gain_relative']:>+10.1%}"
            )
    print(
        f"\npilot 参考线（未冻结）：pearson ≥ {PILOT_REFERENCE['target_pearson_min']}, "
        f"ee_roi ≥ {PILOT_REFERENCE['ee_roi_min']}, cv ≤ {PILOT_REFERENCE['cv_max']}, 零饱和"
    )
    print("pilot 结论只回答「阈值可否达」，不是验收。")


def _write(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"报告已写入：{path}")


def _run_hardware(cmd: list[str], wait_s: float) -> int:
    full = [cmd[0], cmd[1], "--wait-until-idle", f"{wait_s:g}", *cmd[2:]]
    print("执行：" + " ".join(full))
    proc = subprocess.run(full, cwd=str(REPO_ROOT), check=False)
    print(f"外壳退出码：{proc.returncode}")
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="多形状验收 pilot：调用加锁外壳采集，再用离线探针判读（不产出验收结论）。",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--from-run",
        type=Path,
        default=None,
        help="只判读已归档运行目录（纯离线，不需要设备参数）。",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="冻结参数 frozen_parameters.json（实验模式必需）。",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="本次运行目录（实验模式必需）。"
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=list(PILOT_SHAPES),
        help=f"pilot 形状（默认 {list(PILOT_SHAPES)}）。",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="判读报告输出路径（默认写到运行目录下的 pilot_report.json）。",
    )
    parser.add_argument(
        "--full-scale",
        type=float,
        default=None,
        help="饱和满量程覆盖（12-bit 相机装在 uint16 容器时传 4095）。",
    )
    parser.add_argument(
        "--execute", action="store_true", help="真正调用外壳开设备；缺省只做空跑自检。"
    )
    parser.add_argument(
        "--wait-until-idle",
        type=float,
        default=900.0,
        metavar="SECONDS",
        help="传给外壳的设备等待预算（默认 900 s）。0 表示不等待不加锁。",
    )
    parser.add_argument(
        "--forward",
        nargs=argparse.REMAINDER,
        default=[],
        help="其余参数原样转发给 validate_transfer_shapes.py。",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="采集后不跑离线复盘（默认跑：写 offline_analysis.json 并打印阶段时间线）。",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="离线复盘用的设备（cpu / cuda / auto；默认 auto）。",
    )
    args = parser.parse_args(argv)

    if args.from_run is not None:
        report = _judge_run(args.from_run, args.full_scale)
        _print_report(report)
        target = args.report or (args.from_run / "pilot_report.json")
        _write(report, target)
        if not args.skip_analysis:
            _run_offline_analysis(args.from_run, args.device)
        return 0

    problems = _preflight(args.checkpoint, args.out, args.shapes, args.forward)
    cmd = (
        _build_wrapper_command(args.checkpoint, args.out, args.shapes, args.forward)
        if args.checkpoint is not None and args.out is not None
        else None
    )
    if cmd is not None:
        print("外壳命令（未执行）：")
        print(
            "  "
            + " ".join(
                [
                    cmd[0],
                    cmd[1],
                    "--wait-until-idle",
                    f"{args.wait_until_idle:g}",
                    *cmd[2:],
                ]
            )
        )

    if problems:
        print("\n前置自检未通过：", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    print("\n前置自检通过。实验前仍须：")
    print("  1) 读最新 docs/dev/agent_notes_*.md 确认光路与设备状态")
    print("  2) 走 docs/dev/../libs/skills/ao-optical-path-calibration 六步探测")
    print(
        "  3) 确认没有其他车道占用 SLM/CCD（外壳会 wait_until_idle 并留 device_lock.json）"
    )

    if not args.execute:
        print("\n未传 --execute：空跑结束，未碰设备。")
        return 0

    assert cmd is not None
    code = _run_hardware(cmd, args.wait_until_idle)
    if code != 0:
        print(f"外壳失败（exit {code}），不做判读。", file=sys.stderr)
        return code

    assert args.out is not None
    report = _judge_run(args.out, args.full_scale)
    _print_report(report)
    _write(report, args.report or (args.out / "pilot_report.json"))
    if not args.skip_analysis:
        analysis_code = _run_offline_analysis(args.out, args.device)
        if analysis_code != 0:
            print(
                f"离线复盘失败（exit {analysis_code}），采集数据完整，可稍后重跑 "
                f"{ANALYZE_SCRIPT.name} --run {args.out}",
                file=sys.stderr,
            )

    lock = args.out / "device_lock.json"
    print(
        "设备锁证据：" + (str(lock) if lock.is_file() else "缺失（外壳未写，须核查）")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
