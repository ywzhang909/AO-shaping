"""两份旧效率匹配结果的统一窗口口径复算（#254 P0-1，只读离线）。

``88c4d134`` 给 ``efficiency_match_analyze_20261123.py`` 加了 ``window_overlap``
与 ``ratios`` 两段，但 ``20261123_050735Z`` / ``20261127_effmatch_unified_0p04``
两份旧 ``analysis.json`` 是此之前生成的。本脚本只做三件事，不改采集目录里的
原始帧、不改阈值、不 import 任何设备驱动：

* **复算校对**：对每个采集目录重跑 ``analyze_dir``（同一 bootstrap / seed），
  与已落盘 ``analysis.json`` 逐字段比较（``created_utc`` 除外），把最大绝对差
  写进报告；差不为 0 就显式失败，不给"基本一致"留口子。
* **窗口级表**：冻结窗口几何 + 零级窗与 +1 级窗交叠率、干净窗面积上限、
  零级占比 ``G0/F0``、``+1`` 占比 ``G1/F0``、同 ROI 配对 ``d = eta_s - eta_d``
  逐轮值、``eta_d`` 的交叠面积上限值。
* **排除记录**：journal 里被跳过的非帧事件、能量口径上不可用的暗帧、饱和帧、
  因漂移被剔除出 F0 均值的 flat 帧，逐项落到 JSON，便于复核。

用法::

    python scripts/slm/efficiency_match_overlap_recompute_20261130.py
    python scripts/slm/efficiency_match_overlap_recompute_20261130.py --self-test
    python scripts/slm/efficiency_match_overlap_recompute_20261130.py \\
        --dir <采集目录> --dir <采集目录> --out-dir <输出目录>

口径边界：``clean_cap_multiplier`` 是**面积口径**上限，乘 ``eta_d`` 得到干净窗
上界；交叠区通量密度高于窗均值，真实干净份额只会更低，不会更高。``eta_s`` 为
负时该轮 ``eta_s`` 不是可读的效率，任何配对结论都只能记"本比较式下不可判定"。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

ANALYZE_SCRIPT = ROOT / "scripts/slm/efficiency_match_analyze_20261123.py"
DEFAULT_DIRS: tuple[Path, ...] = (
    ROOT / "data/debug/efficiency_match/20261123_050735Z",
    ROOT / "data/debug/efficiency_match/20261127_effmatch_unified_0p04",
)
DEFAULT_OUT = ROOT / "report/shape_trials/efficiency_match_overlap_recompute_20261130"
SCHEMA = "efficiency_match_overlap_recompute_v1"


def load_analyze_module() -> ModuleType:
    """加载分析脚本模块（复用同一 ``analyze_dir``，不复制口径）。"""
    return importlib.import_module("scripts.slm.efficiency_match_analyze_20261123")


def git_head() -> str:
    """当前 HEAD 短哈希；失败时返回 ``unknown``（报告仍可写）。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # pragma: no cover - 无 git 环境
        return "unknown"
    return out.stdout.strip() or "unknown"


def strip_volatile(payload: dict[str, Any]) -> dict[str, Any]:
    """去掉每次运行必然变化的字段，用于逐字段复算校对。"""
    clone = json.loads(json.dumps(payload, ensure_ascii=False))
    clone.pop("created_utc", None)
    if isinstance(clone.get("input_dir"), str):
        clone["input_dir"] = Path(clone["input_dir"]).name
    return clone


def diff_numbers(
    old: Any, new: Any, path: str = ""
) -> tuple[float, list[dict[str, Any]]]:
    """返回 ``(max_abs_diff, mismatches)``；非数值差异按 ``inf`` 记。"""
    worst = 0.0
    mismatches: list[dict[str, Any]] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            if key not in old or key not in new:
                mismatches.append({"path": f"{path}/{key}", "reason": "key_missing"})
                worst = math.inf
                continue
            sub_worst, sub_mismatch = diff_numbers(old[key], new[key], f"{path}/{key}")
            mismatches.extend(sub_mismatch)
            worst = max(worst, sub_worst)
        return worst, mismatches
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            mismatches.append({"path": f"{path}.len", "reason": "length"})
            return math.inf, mismatches
        for index, (lhs, rhs) in enumerate(zip(old, new, strict=True)):
            sub_worst, sub_mismatch = diff_numbers(lhs, rhs, f"{path}[{index}]")
            mismatches.extend(sub_mismatch)
            worst = max(worst, sub_worst)
        return worst, mismatches
    if isinstance(old, bool) or isinstance(new, bool):
        if old is not new:
            mismatches.append({"path": path, "reason": "bool"})
            return math.inf, mismatches
        return 0.0, mismatches
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        delta = abs(float(old) - float(new))
        if delta > 0.0:
            mismatches.append(
                {"path": path, "reason": "float", "old": old, "new": new}
            )
        return delta, mismatches
    if old != new:
        mismatches.append({"path": path, "reason": "value", "old": old, "new": new})
        return math.inf, mismatches
    return 0.0, mismatches


def exclusion_record(
    directory: Path, analysis: dict[str, Any]
) -> dict[str, Any]:
    """journal 与帧表里的排除项：非帧事件、暗帧、饱和帧、漂移剔除的 flat。"""
    journal_path = directory / "journal.jsonl"
    entries: list[dict[str, Any]] = []
    if journal_path.is_file():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
    module = load_analyze_module()
    role_ids = set(module.ROLE_BY_ID)
    skipped: Counter[str] = Counter()
    for entry in entries:
        if "id" not in entry:
            if entry.get("event"):
                skipped[str(entry["event"])] += 1
            continue
        # 第二遍槽位带 ``_r2`` 后缀，去掉后才是分析脚本认识的帧 id。
        base_id = str(entry["id"]).removesuffix("_r2")
        if base_id not in role_ids:
            skipped[str(entry["id"])] += 1
    dark_ineligible = [
        frame["id"]
        for frame in analysis.get("frames", [])
        if frame.get("role") == "dark"
    ]
    saturated = [
        frame["id"] for frame in analysis.get("frames", []) if frame.get("saturated")
    ]
    drift_labels = list(analysis.get("drift", {}).get("drift_flat_labels") or [])
    flat_total = sum(
        1
        for frame in analysis.get("frames", [])
        if frame.get("role") in {"flat_pre", "flat_mid", "flat_post"}
    )
    return {
        "journal_entries": len(entries),
        "skipped_non_frame_events": dict(skipped),
        "dark_frames_energy_ineligible": dark_ineligible,
        "saturated_frames": saturated,
        "flat_frames_total": flat_total,
        "flats_excluded_from_f0_mean_by_drift": drift_labels,
        "stable_flat_frames": flat_total - len(drift_labels),
    }


def run_row(directory: Path, analysis: dict[str, Any]) -> dict[str, Any]:
    """把一个采集目录的 analysis 整理成窗口级行。"""
    window = analysis.get("window_overlap")
    ratios = analysis.get("ratios")
    if not isinstance(window, dict) or not isinstance(ratios, dict):
        raise SystemExit(
            f"{directory}: analysis.json 缺 window_overlap/ratios —— "
            "先跑 efficiency_match_analyze_20261123.py --overwrite"
        )
    cap = float(window["clean_cap_multiplier"])
    rounds: list[dict[str, Any]] = []
    for entry in analysis["stats"]["rounds"]:
        eta_s = float(entry["eta_s"])
        eta_d = float(entry["eta_d"])
        rounds.append(
            {
                "pass": entry["pass"],
                "blaze_frame": entry["blaze_frame"],
                "shaping_frame": entry["shaping_frame"],
                "eta_s": eta_s,
                "eta_d": eta_d,
                "eta_d_area_cap": eta_d * cap,
                "d_eta_s_minus_eta_d": eta_s - eta_d,
            }
        )
    eta_s_values = [row["eta_s"] for row in rounds]
    eta_d_values = [row["eta_d"] for row in rounds]
    return {
        "dir": str(directory),
        "run": directory.name,
        "exposure_ms": analysis["config"].get("exposure_ms"),
        "panel_shape": analysis["config"].get("panel_shape"),
        "camera_full_scale": analysis["config"].get("camera_full_scale"),
        "roi_frozen_source": analysis["thresholds"].get("roi_frozen_source"),
        "window": {
            "r0_px": window["r0_px"],
            "r1_px": window["r1_px"],
            "side_px": analysis["thresholds"].get("side_px"),
            "separation_px": window["separation_px"],
            "overlap_frac_of_r1_window": window["overlap_frac_of_r1_window"],
            "clean_cap_multiplier": cap,
            "clean": window["clean"],
        },
        "shares": {
            "f0_denominator_counts": analysis["photometry"]["f0_mean"],
            "f0_sd_counts": analysis["photometry"]["f0_sd"],
            "flat_box_over_f0": ratios["summary"].get("flat_box_over_f0"),
            "zero_order_g0_over_f0": ratios["summary"].get("zero_order_g0_over_f0"),
            "plus1_over_f0_mean": ratios["summary"].get("plus1_over_f0_mean"),
        },
        "rounds": rounds,
        "summary": {
            "mean_eta_s": sum(eta_s_values) / len(eta_s_values),
            "mean_eta_d": sum(eta_d_values) / len(eta_d_values),
            "mean_eta_d_area_cap": sum(eta_d_values) / len(eta_d_values) * cap,
            "mean_d": float(analysis["stats"]["mean_d"]),
            "ci95_low": float(analysis["stats"]["ci95_low"]),
            "ci95_high": float(analysis["stats"]["ci95_high"]),
            "sd_eta_s": float(analysis["stats"]["sd_eta_s"]),
            "sd_eta_d": float(analysis["stats"]["sd_eta_d"]),
            "match_abs_d": float(analysis["thresholds"]["match_abs_d"]),
            "match_ci95_high": float(analysis["thresholds"]["match_ci95_high"]),
        },
        "gates_fired": sorted(
            key for key, value in analysis["gates"].items() if value
        ),
        "verdict": analysis["verdict"],
        "reasons": analysis["reasons"],
        "exclusions": exclusion_record(directory, analysis),
    }


def cross_run(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """两跑之间的共同口径与可用性判定（全部由数值算出，不写结论句）。"""
    geometries = {
        (
            row["window"]["r0_px"],
            row["window"]["r1_px"],
            row["window"]["separation_px"],
        )
        for row in runs
    }
    caps = {row["window"]["clean_cap_multiplier"] for row in runs}
    eta_s_all_negative = all(
        round_["eta_s"] < 0.0 for row in runs for round_ in row["rounds"]
    )
    match_within = all(
        abs(row["summary"]["mean_d"]) <= row["summary"]["match_abs_d"] for row in runs
    )
    verdicts = {row["verdict"] for row in runs}
    return {
        "same_frozen_geometry": len(geometries) == 1,
        "clean_cap_multipliers": sorted(caps),
        "eta_s_all_negative": eta_s_all_negative,
        "match_within_abs_d": match_within,
        "verdicts": sorted(verdicts),
        "usable_as_efficiency_evidence": bool(
            len(geometries) == 1
            and not eta_s_all_negative
            and "undeterminable" not in verdicts
        ),
        "boundary": (
            "clean_cap_multiplier 为面积口径上限；交叠区通量密度高于窗均值，"
            "真实干净份额不高于 eta_d x cap。"
        ),
    }


def build_report(
    directories: list[Path],
    bootstrap: int = 2000,
    seed: int = 0,
    recompute: bool = True,
) -> dict[str, Any]:
    """跑完复算、拼出整份报告结构。"""
    module = load_analyze_module() if recompute else None
    per_run_repro: list[dict[str, Any]] = []
    analyses: list[dict[str, Any]] = []
    for directory in directories:
        stored = json.loads(
            (directory / "analysis.json").read_text(encoding="utf-8")
        )
        analyses.append(stored)
        if module is None:
            per_run_repro.append({"run": directory.name, "recomputed": False})
            continue
        fresh = module.analyze_dir(directory, bootstrap=bootstrap, seed=seed)
        worst, mismatches = diff_numbers(
            strip_volatile(stored), strip_volatile(fresh)
        )
        per_run_repro.append(
            {
                "run": directory.name,
                "recomputed": True,
                "bootstrap": bootstrap,
                "seed": seed,
                "max_abs_diff": worst if math.isfinite(worst) else "inf",
                "fields_mismatched": len(mismatches),
                "first_mismatches": mismatches[:10],
            }
        )
        if mismatches:
            logger.error(f"{directory.name}: 复算与落盘 analysis.json 不一致")
    runs = [run_row(directory, analysis) for directory, analysis in zip(
        directories, analyses, strict=True)]
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git_head(),
        "analyze_script": str(ANALYZE_SCRIPT.relative_to(ROOT)),
        "reproducibility": per_run_repro,
        "runs": runs,
        "cross_run": cross_run(runs),
        "conventions": {
            "eta_s": "eta_s = (S - S0) / F0",
            "eta_d": "eta_d = G1 / F0（+1 级 R1 圆盘积分，含零级交叠残余）",
            "d": "d = eta_s - eta_d（同 ROI、同分母配对）",
            "overlap": "circle_intersection_area(r0, r1, separation) / pi / r1^2",
        },
    }


def _md_table(header: list[str], rows: list[list[Any]]) -> str:
    """最小 Markdown 表。"""
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    """把报告结构排成中文 Markdown（数字全部来自 JSON）。"""
    lines = [
        "# 效率匹配两份旧结果的统一窗口口径复算",
        "",
        f"- 生成时间（UTC）：{report['created_utc']}",
        f"- 分析脚本：`{report['analyze_script']}`",
        f"- HEAD：`{report['git_head']}`",
        "",
        "## 1. 复算校对",
        "",
        _md_table(
            ["run", "重跑", "bootstrap", "seed", "max_abs_diff", "不一致字段"],
            [
                [
                    item["run"],
                    "是" if item.get("recomputed") else "否",
                    item.get("bootstrap", "-"),
                    item.get("seed", "-"),
                    item.get("max_abs_diff", "-"),
                    item.get("fields_mismatched", "-"),
                ]
                for item in report["reproducibility"]
            ],
        ),
        "",
        "## 2. 窗口与占比",
        "",
        _md_table(
            [
                "run", "r0", "r1", "sep", "交叠率", "干净窗上限乘子",
                "S0/F0", "G0/F0", "G1/F0", "F0", "稳定 flat 数",
            ],
            [
                [
                    row["run"],
                    row["window"]["r0_px"],
                    row["window"]["r1_px"],
                    row["window"]["separation_px"],
                    f"{row['window']['overlap_frac_of_r1_window']:.6f}",
                    f"{row['window']['clean_cap_multiplier']:.6f}",
                    f"{row['shares']['flat_box_over_f0']:.4f}",
                    f"{row['shares']['zero_order_g0_over_f0']:.4f}",
                    f"{row['shares']['plus1_over_f0_mean']:.4f}",
                    f"{row['shares']['f0_denominator_counts']:.1f}",
                    row["exclusions"]["stable_flat_frames"],
                ]
                for row in report["runs"]
            ],
        ),
        "",
        "## 3. 同 ROI 配对逐轮",
        "",
        _md_table(
            [
                "run", "pass", "shaping 帧", "eta_s", "eta_d",
                "eta_d x 面积上限", "d = eta_s - eta_d",
            ],
            [
                [
                    row["run"],
                    item["pass"],
                    item["shaping_frame"],
                    f"{item['eta_s']:.6f}",
                    f"{item['eta_d']:.6f}",
                    f"{item['eta_d_area_cap']:.6f}",
                    f"{item['d_eta_s_minus_eta_d']:.6f}",
                ]
                for row in report["runs"]
                for item in row["rounds"]
            ],
        ),
        "",
        _md_table(
            [
                "run", "mean eta_s", "mean eta_d", "mean eta_d x 上限",
                "mean d", "CI95", "sd eta_s", "sd eta_d", "判定", "门禁",
            ],
            [
                [
                    row["run"],
                    f"{row['summary']['mean_eta_s']:.6f}",
                    f"{row['summary']['mean_eta_d']:.6f}",
                    f"{row['summary']['mean_eta_d_area_cap']:.6f}",
                    f"{row['summary']['mean_d']:.6f}",
                    f"[{row['summary']['ci95_low']:.6f}, "
                    f"{row['summary']['ci95_high']:.6f}]",
                    f"{row['summary']['sd_eta_s']:.6f}",
                    f"{row['summary']['sd_eta_d']:.6f}",
                    row["verdict"],
                    "、".join(row["gates_fired"]) or "无",
                ]
                for row in report["runs"]
            ],
        ),
        "",
        "## 4. 排除记录",
        "",
    ]
    for row in report["runs"]:
        exclusions = row["exclusions"]
        lines.extend(
            [
                f"### {row['run']}",
                "",
                f"- journal 条目：{exclusions['journal_entries']}；"
                f"被跳过的非帧事件：{exclusions['skipped_non_frame_events'] or '无'}",
                f"- 暗帧（能量口径不可用）："
                f"{exclusions['dark_frames_energy_ineligible'] or '无'}",
                f"- 饱和帧：{exclusions['saturated_frames'] or '无'}",
                f"- flat 帧总数 {exclusions['flat_frames_total']}，"
                f"因漂移剔除 {len(exclusions['flats_excluded_from_f0_mean_by_drift'])}，"
                f"进入 F0 均值 {exclusions['stable_flat_frames']}；"
                f"剔除名单：{exclusions['flats_excluded_from_f0_mean_by_drift'] or '无'}",
                "",
            ]
        )
    cross = report["cross_run"]
    lines.extend(
        [
            "## 5. 跨跑结论（由数值算出）",
            "",
            f"- 冻结几何一致：{cross['same_frozen_geometry']}；"
            f"干净窗乘子：{cross['clean_cap_multipliers']}",
            f"- `eta_s` 全部为负：{cross['eta_s_all_negative']}",
            f"- `|mean d| <= match_abs_d`：{cross['match_within_abs_d']}",
            f"- 判定集合：{cross['verdicts']}",
            f"- 可作为效率证据：{cross['usable_as_efficiency_evidence']}",
            f"- 边界：{cross['boundary']}",
            "",
        ]
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 自检：不依赖采集数据
# --------------------------------------------------------------------------- #


def _fake_analysis(cap_frac: float) -> dict[str, Any]:
    """构造一份最小 analysis 结构（数值可手算核对）。"""
    return {
        "config": {"exposure_ms": 0.04, "panel_shape": [1200, 1920],
                   "camera_full_scale": 4095.0},
        "thresholds": {"side_px": 61.2, "roi_frozen_source": "roi_frozen",
                       "match_abs_d": 0.05, "match_ci95_high": 0.08},
        "photometry": {"f0_mean": 1000.0, "f0_sd": 0.0},
        "window_overlap": {
            "r0_px": 48.0, "r1_px": 60.0, "separation_px": 59.1,
            "overlap_frac_of_r1_window": cap_frac,
            "clean_cap_multiplier": 1.0 - cap_frac, "clean": False,
        },
        "ratios": {"summary": {"flat_box_over_f0": 0.95,
                               "zero_order_g0_over_f0": 0.5,
                               "plus1_over_f0_mean": 0.4}},
        "stats": {
            "rounds": [
                {"pass": 1, "blaze_frame": "1:blaze#0",
                 "shaping_frame": "1:shaping#0", "eta_s": -0.1, "eta_d": 0.5},
                {"pass": 1, "blaze_frame": "1:blaze#1",
                 "shaping_frame": "1:shaping#1", "eta_s": -0.2, "eta_d": 0.4},
            ],
            "mean_d": -0.6, "ci95_low": -0.7, "ci95_high": -0.5,
            "sd_eta_s": 0.07, "sd_eta_d": 0.07,
        },
        "gates": {"energy_out_of_range": True, "group_sd": False},
        "verdict": "undeterminable", "reasons": ["energy_out_of_range"],
        "frames": [
            {"id": "dark", "role": "dark", "saturated": False},
            {"id": "flat_pre", "role": "flat_pre", "saturated": False},
        ],
        "drift": {"drift_flat_labels": []},
    }


def self_test() -> int:
    """用合成目录结构核对表拼接口径。"""
    import tempfile

    frac = 0.25
    analysis = _fake_analysis(frac)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "fake_run"
        directory.mkdir()
        (directory / "journal.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"id": "flat_pre"}),
                    json.dumps({"id": "dark", "usable_for_energy": False}),
                    json.dumps({"event": "cooldown_after_dark"}),
                ]
            ),
            encoding="utf-8",
        )
        row = run_row(directory, analysis)
    assert abs(row["window"]["clean_cap_multiplier"] - 0.75) < 1e-12
    assert abs(row["rounds"][0]["eta_d_area_cap"] - 0.375) < 1e-12
    assert abs(row["rounds"][1]["d_eta_s_minus_eta_d"] - (-0.6)) < 1e-12
    assert abs(row["summary"]["mean_eta_d"] - 0.45) < 1e-12
    assert abs(row["summary"]["mean_eta_d_area_cap"] - 0.3375) < 1e-12
    assert abs(row["summary"]["mean_eta_s"] - (-0.15)) < 1e-12
    assert row["exclusions"]["skipped_non_frame_events"] == {
        "cooldown_after_dark": 1
    }
    assert row["exclusions"]["dark_frames_energy_ineligible"] == ["dark"]
    assert row["exclusions"]["stable_flat_frames"] == 1
    cross = cross_run([row])
    assert cross["same_frozen_geometry"] is True
    assert cross["eta_s_all_negative"] is True
    assert cross["match_within_abs_d"] is False
    assert cross["usable_as_efficiency_evidence"] is False
    worst, mismatches = diff_numbers({"a": 1.0, "b": [1, 2]}, {"a": 1.0, "b": [1, 3]})
    assert abs(worst - 1.0) < 1e-12 and mismatches
    logger.info("self-test: all checks passed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dir", dest="dirs", action="append", type=Path,
        help="采集目录（可重复；缺省为两份旧效率匹配 run）",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                        help="报告输出目录")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="复算 bootstrap 次数（默认 2000，与落盘一致）")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap 种子")
    parser.add_argument("--skip-recompute", action="store_true",
                        help="只读已落盘 analysis.json，不重跑复算校对")
    parser.add_argument("--self-test", action="store_true", help="跑合成自检")
    return parser


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    directories = [path.resolve() for path in (args.dirs or DEFAULT_DIRS)]
    report = build_report(
        directories,
        bootstrap=args.bootstrap,
        seed=args.seed,
        recompute=not args.skip_recompute,
    )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "window_table.json"
    md_path = out_dir / "window_table.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    failed = [
        item for item in report["reproducibility"] if item.get("fields_mismatched")
    ]
    logger.info(
        f"写出 {json_path.relative_to(ROOT)} / {md_path.relative_to(ROOT)}；"
        f"复算不一致 {len(failed)} 个 run"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
