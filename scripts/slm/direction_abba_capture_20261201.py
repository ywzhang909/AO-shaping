# -*- coding: utf-8 -*-
"""方向自适应 ABBA 采集（2026-12-01）：前 3 个经验去相关方向 + 模型 M2 对照。

为什么这样采
------------
B-1（`single_mode_abba_20261130`）逐 Zernike 均匀采了 168 探针，判读显示
``direction_corr_median=0.0137``：实测差分与模型预测差分几乎不相关，冻结模型
的绝对尺度与符号都不可信。均匀逐模式采样因此浪费在「模型侧强、器件侧弱」的
模式上，而这 7 个模式的响应矩阵有效秩只有 2.66（见
``direction_abba_design_20261201.py``），逐模式探针本身高度冗余。

本脚本改采**经验去相关方向**：把 B-1 实测响应矩阵做 SVD，取前 ``--directions``
个左奇异向量 E1..En（互为正交方向，预测差分余弦 ≈ 0），外加模型 SVD 的 u2
（M2）作为「模型方向能否迁移到器件」的对照。振幅按「目标单块差分 RMS」
反算，使每个方向的单块信噪比可比。

自适应 ABBA
-----------
每个方向按 ``(+ - - +)`` 回文块采集，块内 4 探针紧邻交替（同一设备会话内，
配对时漂移按回文抵消）。**采集过程中**在线判读：

* 第 1 块是筛查块：``diff_snr < --screen-snr``（默认 2）判为不可测，该方向
  放弃补采；
* 否则持续补块，直到 ``diff_snr >= --target-snr``（默认 6）或到达
  ``--max-blocks``（默认 8）；达到 target 后仍至少采 ``--min-blocks``（默认 2）
  块——单块无法估计块间重复性，也就无法验证「补采是否真的提升 SNR」。

实现方式：不重写硬件流程，只 patch ``capture.probes`` 交出**有状态生成器**。
``capture.capture`` 在主循环里逐探针消费该生成器，且每个探针结束后才取下一个，
所以生成器在每次 resume 时都能读到刚落盘的 npz 与 ``manifest.json``，据此决定
下一块是否追加。设备只 open/close 一次，避开 SLM 背对背 open/close 假死。

用法::

    python scripts/slm/direction_abba_capture_20261201.py \
        --design report/shape_trials/direction_abba_20261201/direction_design.json \
        --out data/debug/slm_transfer/direction_abba_20261201
    python scripts/slm/direction_abba_capture_20261201.py --design <json> --out <dir> --execute
    python scripts/slm/direction_abba_capture_20261201.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ao_shaping.tools.slm.transfer import capture
from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

PLAN_NAME = "probe_plan.json"
LOCK_EVIDENCE_NAME = "device_lock.json"
ADAPTIVE_LOG_NAME = "adaptive_log.json"

#: ABBA 回文：同一次采集内 + - - + 紧邻交替。
SIGN_PATTERN: tuple[int, ...] = (1, -1, -1, 1)
SCHEMA = "direction_abba_capture/1"


def _utc_now() -> str:
    """返回微秒精度的 UTC 时间戳字符串。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def load_design(path: Path) -> dict[str, Any]:
    """读入方向设计 JSON，并校验判读所需的字段。"""
    doc = json.loads(path.read_text(encoding="utf-8"))
    directions = doc.get("directions")
    if not isinstance(directions, list) or not directions:
        raise SystemExit(f"{path}: 缺少 directions")
    for direction in directions:
        coeffs = direction.get("zernike_coefficients")
        if not isinstance(coeffs, list):
            raise SystemExit(
                f"{path}: {direction.get('name')} 缺少 zernike_coefficients"
            )
        if float(direction.get("amp_rad", 0.0)) <= 0.0:
            raise SystemExit(f"{path}: {direction.get('name')} 的 amp_rad 必须为正")
    if "crop_origin_xy" not in doc or "noise_rms_median" not in doc:
        raise SystemExit(f"{path}: 缺少 crop_origin_xy / noise_rms_median")
    return doc


def choose_directions(
    doc: dict[str, Any], names: list[str] | None
) -> list[dict[str, Any]]:
    """按 ``--names`` 过滤方向；默认取全部经验方向 + 对照方向。"""
    directions = [dict(item) for item in doc["directions"]]
    if names:
        wanted = {name.strip() for name in names}
        picked = [item for item in directions if str(item["name"]) in wanted]
        missing = wanted - {str(item["name"]) for item in picked}
        if missing:
            raise SystemExit(f"设计中找不到方向: {sorted(missing)}")
        return picked
    return directions


def direction_phase(direction: dict[str, Any], grid: int) -> np.ndarray:
    """把一个方向的 Zernike 系数（乘振幅）合成为相位图。"""
    amp = float(direction["amp_rad"])
    coefficients = {
        int(index) + 5: amp * float(value)
        for index, value in enumerate(direction["zernike_coefficients"])
    }
    phase = generate_zernike_phase(coefficients, (grid, grid))
    return np.nan_to_num(np.asarray(phase, dtype=np.float32), nan=0.0)


def block_label(name: str, block: int, step: int, sign: int) -> str:
    """块内探针标签：``d{E1}_b01_p0_+``。

    ``step`` 是块内位次。ABBA 回文里符号会重复出现（``+ - - +``），只靠
    ``(方向, 块, 符号)`` 无法唯一标识探针，而 ``measure_block`` 要按标签取
    4 个不同的 npz。
    """
    return f"d{name}_b{block:02d}_p{step}_{'+' if sign > 0 else '-'}"


def block_labels(name: str, block: int) -> list[str]:
    """某方向某块的 4 个标签（顺序即 ``SIGN_PATTERN``）。"""
    return [
        block_label(name, block, step, sign) for step, sign in enumerate(SIGN_PATTERN)
    ]


def _load_probe_arrays(
    out_dir: Path, row: dict[str, Any], origin: tuple[int, int], crop: int
) -> tuple[np.ndarray, np.ndarray]:
    """返回（单位曝光均值图，均值图的逐像素噪声方差图）。"""
    with np.load(out_dir / str(row["file"])) as state:
        raw = np.asarray(state["raw_frames"], dtype=np.float64)
    y0, x0 = int(origin[1]), int(origin[0])
    box = raw[:, y0 : y0 + crop, x0 : x0 + crop] / float(row["exposure_ms"])
    mean = box.mean(axis=0)
    var_of_mean = box.var(axis=0, ddof=1) / box.shape[0] if box.shape[0] > 1 else None
    if var_of_mean is None:
        var_of_mean = np.zeros_like(mean)
    return mean, np.asarray(var_of_mean, dtype=np.float64)


def measure_block(
    out_dir: Path,
    rows: list[dict[str, Any]],
    labels: list[str],
    predicted: np.ndarray,
    origin: tuple[int, int],
    crop: int,
) -> dict[str, Any]:
    """用刚落盘的 4 个探针算一块的差分 RMS / 噪声 / SNR / 与预测的余弦。

    ``rows`` 是 ``manifest.json`` 的样本行；按 ``label`` 取本轮 4 个探针。
    差分 = 两个 ``+`` 的均值 − 两个 ``-`` 的均值，全部按曝光归一（counts/ms），
    方差逐像素传播后开方取 RMS，得到与预测同尺度的噪声水平。
    """
    by_label = {str(row.get("label")): row for row in rows}
    picked = [by_label[label] for label in labels if label in by_label]
    if len(picked) != len(labels):
        return {"status": "incomplete", "found": len(picked), "expected": len(labels)}
    images: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    for row in picked:
        mean, var_of_mean = _load_probe_arrays(out_dir, row, origin, crop)
        images.append(mean)
        variances.append(var_of_mean)
    signs = np.asarray([1.0 if label.endswith("+") else -1.0 for label in labels])
    plus = np.mean([img for img, sign in zip(images, signs) if sign > 0], axis=0)
    minus = np.mean([img for img, sign in zip(images, signs) if sign < 0], axis=0)
    diff = plus - minus
    diff_var = np.mean(variances, axis=0)
    diff_rms = float(np.sqrt(np.mean(diff**2)))
    noise_rms = float(np.sqrt(np.mean(diff_var)))
    snr = diff_rms / noise_rms if noise_rms > 0 else float("inf")
    pred = np.asarray(predicted, dtype=np.float64).reshape(diff.shape)
    denom = float(np.linalg.norm(diff) * np.linalg.norm(pred))
    cosine = float(diff.ravel() @ pred.ravel() / denom) if denom > 0 else float("nan")
    return {
        "status": "ok",
        "diff_rms": diff_rms,
        "noise_rms": noise_rms,
        "diff_snr": snr,
        "cosine_vs_predicted": cosine,
        "probe_labels": labels,
        "probe_files": [str(row["file"]) for row in picked],
        "exposure_ms": [float(row["exposure_ms"]) for row in picked],
        "spot_xy": [list(map(float, row["spot_xy"])) for row in picked],
        "measured_at_utc": _utc_now(),
    }


def read_manifest_rows(out_dir: Path) -> list[dict[str, Any]]:
    """读 ``manifest.json``；采集进行中可能短暂不可解析，返回空表由调用方重试。"""
    path = out_dir / "manifest.json"
    if not path.exists():
        return []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    # 生产 ``capture`` 直接落 **list**（每元素一个探针行）；旧格式/兼容路径可能是
    # ``{"samples": [...]}``。两种都要认，否则块间判读永远拿不到探针。
    if isinstance(doc, list):
        samples = doc
    else:
        samples = doc.get("samples") if isinstance(doc, dict) else None
    return (
        [row for row in samples if isinstance(row, dict)]
        if isinstance(samples, list)
        else []
    )


def make_probes(
    cfg: dict[str, Any],
    log: list[dict[str, Any]],
    state: dict[str, Any],
):
    """返回替换 ``capture.probes`` 的**有状态**生成器工厂。

    标定段照抄 ``single_mode_abba_capture_20261130.make_probes``（
    ``reference_start`` + 带符号 ramp，末尾补零相位 ``reference_end``）。
    方向段按块展开，每次 resume 时判读上一块并决定继续/停止。
    """
    original = capture.probes
    directions: list[dict[str, Any]] = list(cfg["directions"])
    grid = int(cfg["grid"])
    out_dir: Path = cfg["out"]
    crop = int(cfg["crop"])
    origin = (int(cfg["origin"][0]), int(cfg["origin"][1]))
    predicted: dict[str, np.ndarray] = cfg["predicted"]
    screen = float(cfg["screen_snr"])
    target = float(cfg["target_snr"])
    max_blocks = int(cfg["max_blocks"])
    min_blocks = int(cfg.get("min_blocks", 1))

    def probes(size: int, count: int, seed_arg: int, periods=(64, 128)):
        del count  # 计划由本生成器决定
        yield from list(original(size, 0, seed_arg, periods))[:-1]
        for direction in directions:
            name = str(direction["name"])
            phase = direction_phase(direction, grid)
            entry: dict[str, Any] = {
                "name": name,
                "kind": str(direction.get("kind", "")),
                "amp_rad": float(direction["amp_rad"]),
                "expected_diff_rms": float(
                    direction.get("expected_diff_rms", float("nan"))
                ),
                "blocks": [],
                "stopped_by": None,
            }
            state["directions"].append(entry)
            block = 0
            while block < max_blocks:
                block += 1
                labels = block_labels(name, block)
                for sign, label in zip(SIGN_PATTERN, labels):
                    yield label, "test", phase if sign > 0 else -phase
                metric = measure_block(
                    out_dir,
                    read_manifest_rows(out_dir),
                    labels,
                    predicted[name],
                    origin,
                    crop,
                )
                entry["blocks"].append({"block": block, **metric})
                log.append({"direction": name, "block": block, **metric})
                if metric.get("status") != "ok":
                    entry["stopped_by"] = "incomplete_block"
                    break
                if block == 1 and float(metric["diff_snr"]) < screen:
                    entry["stopped_by"] = "screen_below_threshold"
                    break
                if float(metric["diff_snr"]) >= target and block >= min_blocks:
                    entry["stopped_by"] = "target_reached"
                    break
                if block >= max_blocks:
                    entry["stopped_by"] = "max_blocks"
            write_adaptive_log(out_dir, cfg, state, log)
        yield "reference_end", "calibration", np.zeros((grid, grid), np.float32)

    return probes


def write_adaptive_log(
    out_dir: Path, cfg: dict[str, Any], state: dict[str, Any], log: list[dict[str, Any]]
) -> None:
    """把自适应判读日志写到采集目录（尽力而为，不打断采集）。"""
    doc = {
        "schema": SCHEMA,
        "design": str(cfg["design_path"]),
        "screen_snr": float(cfg["screen_snr"]),
        "target_snr": float(cfg["target_snr"]),
        "max_blocks": int(cfg["max_blocks"]),
        "min_blocks": int(cfg.get("min_blocks", 1)),
        "rules": "块 1 为筛查块；diff_snr<screen 放弃补采；之后补块至 target（且不少于 min_blocks）或 max_blocks",
        "directions": state["directions"],
        "blocks": log,
        "written_utc": _utc_now(),
    }
    try:
        (out_dir / ADAPTIVE_LOG_NAME).write_text(
            json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:  # pragma: no cover - 面向操作者的保护
        print(f"WARNING: 无法写自适应日志: {exc}", file=sys.stderr)


def build_plan_doc(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """落盘计划文档：设计来源、方向振幅、自适应规则、预算。"""
    per_block = len(SIGN_PATTERN)
    budget = sum(per_block for _ in cfg["directions"])  # 每方向至少 1 块
    worst = per_block * int(args.max_blocks) * len(cfg["directions"])
    return {
        "schema": SCHEMA,
        "design": str(cfg["design_path"]),
        "grid": int(args.grid),
        "frames": int(args.frames),
        "sign_pattern": list(SIGN_PATTERN),
        "screen_snr": float(args.screen_snr),
        "target_snr": float(args.target_snr),
        "max_blocks": int(args.max_blocks),
        "min_blocks": int(args.min_blocks),
        "directions": [
            {
                "name": str(item["name"]),
                "kind": str(item.get("kind", "")),
                "amp_rad": float(item["amp_rad"]),
                "zernike_coefficients": [
                    float(v) for v in item["zernike_coefficients"]
                ],
                "expected_diff_rms": float(item.get("expected_diff_rms", float("nan"))),
            }
            for item in cfg["directions"]
        ],
        "budget_probes_min": budget,
        "budget_probes_max": worst,
        "written_utc": _utc_now(),
    }


def write_lock_evidence(
    out: Path,
    wait_until_idle_s: float,
    device_wait: dict[str, object],
    lock_record: dict[str, object],
) -> Path | None:
    """把设备锁的等待/获取/释放证据写到 ``config.json`` 旁边（尽力而为）。"""
    doc = {
        "schema": f"{SCHEMA}/device_lock",
        "wait_until_idle_s": wait_until_idle_s,
        "device_wait": device_wait,
        "lock": lock_record,
        "written_utc": _utc_now(),
    }
    path = out / LOCK_EVIDENCE_NAME
    try:
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:  # pragma: no cover - 面向操作者的保护
        print(f"WARNING: 无法写设备锁证据 {path}: {exc}", file=sys.stderr)
        return None
    return path


def self_test() -> int:
    """合成自检：标签唯一、± 相位互为负、筛选用例判据正确。"""
    design = (
        Path(__file__).resolve().parents[2]
        / "report/shape_trials/direction_abba_20261201/direction_design.json"
    )
    if not design.exists():
        print(f"self-test SKIP: 缺少设计文件 {design}", file=sys.stderr)
        return 0
    doc = load_design(design)
    directions = choose_directions(doc, None)
    names = [str(item["name"]) for item in directions]
    plan = [block_labels(name, block) for block in (1, 2) for name in names]
    flat = [label for block in plan for label in block]
    if len(flat) != len(set(flat)):
        raise SystemExit("self-test FAIL: 标签重复")
    grid = 128
    phase = direction_phase(directions[0], grid)
    if not np.isfinite(phase).all():
        raise SystemExit("self-test FAIL: 相位含 NaN")
    negated = dict(directions[0])
    negated["zernike_coefficients"] = [
        -float(value) for value in directions[0]["zernike_coefficients"]
    ]
    neg_phase = direction_phase(negated, grid)
    if float(np.abs(phase + neg_phase).max()) != 0.0:
        raise SystemExit("self-test FAIL: ± 相位不互为负")
    # 判据逻辑：伪造 4 个均值图，SNR 应等于 diff_rms / sqrt(mean(diff_var))。
    tmp = Path(__file__).resolve().parents[2] / ".self_test_direction_abba"
    tmp.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261201)
    for index, label in enumerate(block_labels("E1", 1)):
        sign = 1.0 if label.endswith("+") else -1.0
        base = np.full((134, 134), 1000.0) + sign * 50.0
        raw = np.repeat(base[None], 5, axis=0) + rng.normal(
            0.0, 2.0, size=(5, 134, 134)
        )
        np.savez_compressed(
            tmp / f"sample_{index:04d}.npz", raw_frames=raw.astype(np.uint16)
        )
        rows.append(
            {
                "label": label,
                "file": f"sample_{index:04d}.npz",
                "exposure_ms": 1.0,
                "spot_xy": [60.0, 60.0],
            }
        )
    (tmp / "manifest.json").write_text(json.dumps({"samples": rows}), encoding="utf-8")
    metric = measure_block(
        tmp, rows, block_labels("E1", 1), np.full((128, 128), 1.0), (3, 3), 128
    )
    # 每探针均值图方差 = σ²/n = 4/5；ABBA 差分 = 四个均值图按 ±½ 组合，
    # 传播后 diff 方差 = σ²/n = 0.8 → noise_rms = sqrt(0.8)。
    expected_noise = math.sqrt(4.0 / 5.0)
    if metric.get("status") != "ok":
        raise SystemExit(f"self-test FAIL: 合成块判读失败 {metric}")
    if abs(float(metric["diff_rms"]) - 100.0) > 6.0:
        raise SystemExit(f"self-test FAIL: diff_rms 偏离 100: {metric['diff_rms']}")
    if abs(float(metric["noise_rms"]) - expected_noise) / expected_noise > 0.35:
        raise SystemExit(
            f"self-test FAIL: noise_rms 偏离解析值 {expected_noise}: {metric['noise_rms']}"
        )
    if (
        abs(float(metric["diff_snr"]) - 100.0 / expected_noise)
        / (100.0 / expected_noise)
        > 0.35
    ):
        raise SystemExit(f"self-test FAIL: SNR 偏离解析值: {metric['diff_snr']}")
    for item in rows:
        (tmp / str(item["file"])).unlink(missing_ok=True)
    (tmp / "manifest.json").unlink(missing_ok=True)
    try:
        tmp.rmdir()
    except OSError:
        pass
    print(
        f"self-test OK: directions={names} labels={len(flat)} noise={expected_noise:.3f}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI 定义；默认 plan-only，``--execute`` 才打开硬件。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", type=Path, required=True, help="方向设计 JSON")
    parser.add_argument("--out", type=Path, help="采集输出目录（--execute 时须不存在）")
    parser.add_argument(
        "--names",
        nargs="+",
        default=None,
        metavar="NAME",
        help="只采这些方向（默认全部）",
    )
    parser.add_argument("--target-snr", type=float, default=6.0)
    parser.add_argument("--screen-snr", type=float, default=2.0)
    parser.add_argument("--max-blocks", type=int, default=8)
    parser.add_argument(
        "--min-blocks",
        type=int,
        default=2,
        help="达到 target 后仍至少采这么多块（默认 2：单块无法估计块间重复性）",
    )
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--seed", type=int, default=120121)
    parser.add_argument(
        "--bit-depth", type=int, default=12, choices=(8, 12, 16), metavar="BITS"
    )
    parser.add_argument("--camera", default="daheng")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--slm-number", type=int, default=1)
    parser.add_argument("--exposure-ms", type=float, default=None)
    parser.add_argument("--exposure-max-steps", type=int, default=6)
    parser.add_argument("--wait-until-idle", type=float, default=120.0, metavar="S")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    """CLI 入口：plan-only 打印预算，``--execute`` 才打开 SLM/CCD。"""
    args = build_parser().parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    if args.max_blocks < 2:
        raise SystemExit("--max-blocks 至少为 2（块 1 是筛查块）")
    if not 1 <= args.min_blocks <= args.max_blocks:
        raise SystemExit("--min-blocks 必须落在 [1, --max-blocks]")
    if args.frames < 2:
        raise SystemExit("--frames 至少为 2（噪声需帧间散布）")
    if args.out is None and args.execute:
        raise SystemExit("--execute 需要 --out")
    doc = load_design(args.design)
    directions = choose_directions(doc, args.names)
    predicted = {}
    design_npz = args.design.with_suffix(".npz")
    if design_npz.exists():
        with np.load(design_npz) as state:
            names = [str(value) for value in state["direction_names"]]
            stack = np.asarray(state["predicted_diff"], dtype=np.float64)
        predicted = {name: stack[index] for index, name in enumerate(names)}
    missing = [
        str(item["name"]) for item in directions if str(item["name"]) not in predicted
    ]
    if missing:
        raise SystemExit(f"{design_npz} 中没有方向预测差分: {missing}")

    cfg: dict[str, Any] = {
        "design_path": args.design,
        "directions": directions,
        "grid": int(args.grid),
        "crop": int(doc.get("crop", 128)),
        "origin": [int(v) for v in doc["crop_origin_xy"]],
        "predicted": predicted,
        "screen_snr": args.screen_snr,
        "target_snr": args.target_snr,
        "max_blocks": args.max_blocks,
        "min_blocks": args.min_blocks,
        "out": args.out,
    }
    plan_doc = build_plan_doc(cfg, args)
    per_block = len(SIGN_PATTERN)
    print(
        f"directions={[str(item['name']) for item in directions]} "
        f"blocks≤{args.max_blocks} probes≤{per_block * args.max_blocks * len(directions)} "
        f"frames≤{per_block * args.max_blocks * len(directions) * args.frames}"
    )
    for item in directions:
        print(
            f"  {item['name']:<3s} amp={float(item['amp_rad']):.4f} rad "
            f"expected_diff_rms={float(item.get('expected_diff_rms', float('nan'))):.0f} "
            f"coeff={[round(float(v), 4) for v in item['zernike_coefficients']]}"
        )
    print(
        f"rules: screen(diff_snr<{args.screen_snr:g}) -> drop; else top-up until "
        f"diff_snr>={args.target_snr:g} (>= {args.min_blocks} blocks) or {args.max_blocks} blocks"
    )
    if not args.execute:
        print(f"Resolved --out: {args.out}")
        print(
            "NOTE: --execute requires a fresh --out directory (capture uses exist_ok=False)."
        )
        return

    namespace = SimpleNamespace(
        out=args.out,
        execute=True,
        camera=args.camera,
        cam_id=args.cam_id,
        bit_depth=args.bit_depth,
        slm_number=args.slm_number,
        grid=args.grid,
        ramp_periods=(64, 128),
        count=0,
        frames=args.frames,
        seed=args.seed,
        exposure_max_steps=args.exposure_max_steps,
        exposure_ms=args.exposure_ms,
        save_dataset=True,
        device=None,
        checkpoint=None,
    )

    from ao_shaping.tools.kernels.device_mutex import DeviceLock
    from ao_shaping.tools.kernels.device_mutex import wait_until_idle as wait_devices

    lock = None
    device_wait: dict[str, object] = {
        "budget_s": 0.0,
        "status": "skipped",
        "waited_s": 0.0,
        "own_process_tree": False,
        "holder_pid": None,
        "holder_cmdline": None,
        "detail": "waiting disabled (--wait-until-idle 0)",
        "remedy": "",
    }
    if args.wait_until_idle > 0:
        wait_kwargs: dict[str, object] = {
            "slm_number": args.slm_number,
            "cam_id": args.cam_id,
            "cam_type": args.camera,
            "own_paths": [Path(__file__).resolve()],
        }
        if args.exposure_ms is not None:
            wait_kwargs["exposure_ms"] = float(args.exposure_ms)
        verdict = wait_devices(args.wait_until_idle, **wait_kwargs)
        device_wait = {
            "budget_s": args.wait_until_idle,
            "status": verdict.status,
            "waited_s": round(verdict.waited_s, 3),
            "own_process_tree": verdict.holder_is_me,
            "holder_pid": verdict.holder.pid if verdict.holder is not None else None,
            "holder_cmdline": verdict.holder.cmdline
            if verdict.holder is not None
            else None,
            "detail": verdict.detail,
            "remedy": verdict.remedy,
        }
        if not verdict.ok:
            headline = verdict.reason or verdict.detail or verdict.status
            raise SystemExit(
                f"device unavailable ({verdict.kind or verdict.status}): {headline} -- {verdict.remedy}"
            )
        if verdict.lock is not None:
            lock = verdict.lock
        else:
            lock = DeviceLock.default()
            if not lock.acquire(timeout=0.0):
                raise SystemExit(
                    "device lock could not be acquired right after the idle wait"
                )

    lock_record: dict[str, object] = {
        "path": str(lock.path) if lock is not None else None,
        "held": lock.is_locked() if lock is not None else False,
        "acquired_utc": _utc_now() if lock is not None else None,
        "held_s": None,
        "released": None,
        "release_error": None,
    }

    def release_lock() -> None:
        """释放设备锁，并把持有/释放结果写进证据记录。"""
        if lock_record["acquired_utc"] is not None:
            lock_record["held_s"] = round(
                (
                    datetime.now(timezone.utc)
                    - datetime.fromisoformat(str(lock_record["acquired_utc"]))
                ).total_seconds(),
                3,
            )
        if lock is None:
            lock_record["released_utc"] = _utc_now()
            return
        try:
            lock.release()
            lock_record["released"] = True
        except Exception as exc:  # pragma: no cover - 面向操作者的保护
            lock_record["release_error"] = repr(exc)
            print(
                f"WARNING: device lock release failed: {lock_record['release_error']}",
                file=sys.stderr,
            )
        finally:
            lock_record["released_utc"] = _utc_now()

    log: list[dict[str, Any]] = []
    state: dict[str, Any] = {"directions": []}
    try:
        with patch.object(capture, "probes", make_probes(cfg, log, state)):
            capture.capture(namespace)
    finally:
        release_lock()
        args.out.mkdir(parents=True, exist_ok=True)
        write_lock_evidence(args.out, args.wait_until_idle, device_wait, lock_record)
        write_adaptive_log(args.out, cfg, state, log)
    (args.out / PLAN_NAME).write_text(
        json.dumps(plan_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Acquisition complete -> {args.out}")


if __name__ == "__main__":
    main()
