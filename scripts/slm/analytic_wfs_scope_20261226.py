"""只读重算两轮WFS中位波前图。缺失的强度掩膜、单帧和软件统计不作插补。"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEBUG = ROOT / "data/debug"
SOURCE = DEBUG / "zernike_correction_20261224"
OUTPUT = DEBUG / "analytic_init_evidence_20261226"
RUNS = ("20261224_095634", "20261224_193554")
GRID = (23, 23)


def stats(values: np.ndarray) -> dict[str, float]:
    """在选出的有限点上去活塞，按总体标准差计算RMS。"""
    if not values.size:
        raise ValueError("统计范围内无有效点")
    return {"rms": float(np.std(values, dtype=np.float64)), "pv": float(np.ptp(values))}


def compare(before: np.ndarray, best: np.ndarray) -> dict:
    """共同有限点只用于同轮诊断，不能代替缺光掩膜。"""
    if before.shape != GRID or best.shape != GRID:
        raise ValueError("需要23×23子孔径网格")
    common = np.isfinite(before) & np.isfinite(best)
    initial, selected = stats(before[common]), stats(best[common])
    return {
        "points": int(common.sum()),
        "before": initial,
        "best_iteration": selected,
        "rms_drop_pct": 100 * (1 - selected["rms"] / initial["rms"])
        if initial["rms"]
        else None,
    }


def recalculate(source: Path, run: str) -> dict:
    """以报告选择的最佳迭代为准，单独保留该轮官方复测。"""
    inputs: dict[str, str] = {}

    def record(path: Path) -> Path:
        inputs[path.relative_to(source).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        return path

    report = json.loads(
        record(source / f"report_{run}.json").read_text(encoding="utf-8")
    )
    loop = report["closed_loop"]
    grid = report["closed_loop_grid"]
    chosen = next(
        g for g in grid if (g["gain"], g["leak"]) == (loop["gain"], loop["leak"])
    )
    folder = source / f"debug_{run}/closed_loop"
    if len(grid) > 1:
        folder /= f"g{chosen['gain']:g}_l{chosen['leak']:g}"
    rows, maps = [], {}
    for directory in sorted(folder.glob("iter*")):
        metrics = json.loads(
            record(directory / "metrics.json").read_text(encoding="utf-8")
        )
        iteration = metrics["iter"]
        wave = np.load(record(directory / "wavefront.npy"), allow_pickle=False).astype(
            np.float64
        )
        if wave.shape != GRID or iteration in maps:
            raise ValueError(f"波前尺寸或迭代编号异常 {directory}")
        maps[iteration] = wave
        finite = wave[np.isfinite(wave)]
        rows.append(
            {
                "run": run,
                "iter": iteration,
                "grid_points": wave.size,
                "finite_points": finite.size,
                **stats(finite),
                "driver_rms": metrics["rms"],
                "driver_pv": metrics["pv"],
                "mask57_rms": None,
                "mask57_pv": None,
                "entire_area_rms": None,
                "entire_area_pv": None,
            }
        )
    mask_log = None
    if run == RUNS[1]:
        log = record(source / "run_round_log.txt").read_text(encoding="utf-8")
        mask_log = next(line for line in log.splitlines() if "57/529" in line)
    return {
        "run": run,
        "inputs_sha256": inputs,
        "mask_log": mask_log,
        "best_iter": chosen["best_iter"],
        "iterations": rows,
        "common_finite": compare(maps[0], maps[chosen["best_iter"]]),
        "driver_baseline_and_retest": {
            k: loop[k] for k in ("before_rms", "after_rms", "before_pv", "after_pv")
        },
        "wfs": {
            k: report["device"]["wfs"][k] for k in ("exposure_time_ms", "master_gain")
        },
    }


def main() -> None:
    results = [recalculate(SOURCE, run) for run in RUNS]
    evidence = {
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "unit": "沿用驱动及原报告标注的waves，未独立校验DLL单位",
        "scope": "wavefront.npy为多帧中位图。rms为有限点总体标准差，pv为极差。仅共同有限点计算同轮降幅。driver为逐帧统计均值，复测另列。",
        "missing": "未找到原始逐帧图、57点索引或原始强度图、同轮软件entire area导出。空项不可替代或跨轮拼接。",
        "runs": results,
    }
    output = OUTPUT / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    (output / "wfs_scope.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    with (output / "wfs_scope.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]["iterations"][0]))
        writer.writeheader()
        for result in results:
            writer.writerows(result["iterations"])
    print(output)


if __name__ == "__main__":
    main()
