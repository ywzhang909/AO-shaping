# -*- coding: utf-8 -*-
"""ABBA 采集帧间稳定性诊断 / 采集后质检（2026-12-03）。

用途
----
对同方向多幅值 ABBA 采集（``direction_amplitude_abba_capture_20261201.py``）
的每一个探针，在 ``amplitude_abba_analysis.json`` 给出的裁切窗内统计 5 帧的：

* ``peak_std_over_mean``：逐帧峰值（窗内 max）的 std / mean；
* ``sum_std_over_mean``：逐帧窗内总和的 std / mean；
* ``noise_rms_counts``：由 ``var_of_mean`` 推出的单帧噪声 RMS（raw counts），
  口径与 ``direction_amplitude_abba_analysis_20261201.py`` 的 ``Probe.var_of_mean``
  完全一致：``var_of_mean = box.var(axis=0, ddof=1) / n_frames``，
  ``noise_rms = sqrt(mean(var_of_mean))``；
* ``noise_rms_per_ms``：上式再除以 ``manifest.json`` 的 ``exposure_ms``，
  便于跨曝光档比较；``manifest.json`` 缺失时记为 ``None``。

探针 → 块 → 方向逐层汇总。块的 ``peak_std_over_mean`` 取该块 4 个探针的平均
（与 run6 verdict 的 ``stdev_over_mean`` 同口径），并同时报告最差探针值。

判定
----
块的 ``peak_std_over_mean > --frame-stability-max``（默认 ``0.03``）即标 ``FAIL``，
并列出所有超标块。经验阈值：run3 约 ``0.010–0.021``（稳定），
run6 约 ``0.063–0.116``（6–11% 起伏，不稳定）。

两种退出模式
------------
* 默认：只打印表格与 FAIL 清单，**退出 0**（离线取证回放用)；
* ``--strict``：任一超标块即 **退出 2**（采集后质检门禁，供 run7 链在采集后
  立即拦截低质量数据）。``--self-test`` 恒退出 0。

本脚本只读取 npz / json，**不 import 任何相机 / SLM SDK、不加设备锁、不建设备连接**。

用法::

    python scripts/slm/abba_frame_stability_20261203.py --self-test
    python scripts/slm/abba_frame_stability_20261203.py \
        --run report/shape_trials/direction_amplitude_abba_20261201/run6
    python scripts/slm/abba_frame_stability_20261203.py \
        --run report/shape_trials/direction_amplitude_abba_20261201/run7 --strict \
        --json report/shape_trials/direction_amplitude_abba_20261201/run7/frame_stability.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "abba-frame-stability/1"
ANALYSIS_NAME = "amplitude_abba_analysis.json"
MANIFEST_NAME = "manifest.json"
DEFAULT_FRAME_STABILITY_MAX = 0.03


class StabilityError(RuntimeError):
    """输入目录 / JSON / npz 不满足最低要求，由 CLI 转成清晰错误。"""


@dataclass(frozen=True)
class ProbeStability:
    """单个探针（一个 npz 的 N 帧）在裁切窗内的帧间稳定性指标。"""

    label: str
    file: str
    n_frames: int
    exposure_ms: float | None
    peak_std_over_mean: float
    sum_std_over_mean: float
    noise_rms_counts: float
    noise_rms_per_ms: float | None

    def as_dict(self) -> dict[str, Any]:
        """转成可直接 ``json.dumps`` 的字典（非有限值写 ``None``）。"""
        return {
            "label": self.label,
            "file": self.file,
            "n_frames": self.n_frames,
            "exposure_ms": _jsonable(self.exposure_ms),
            "peak_std_over_mean": _jsonable(self.peak_std_over_mean),
            "sum_std_over_mean": _jsonable(self.sum_std_over_mean),
            "noise_rms_counts": _jsonable(self.noise_rms_counts),
            "noise_rms_per_ms": _jsonable(self.noise_rms_per_ms),
        }


@dataclass(frozen=True)
class BlockStability:
    """一个「方向 × 幅值 × 块」的汇总（4 个 ABBA 探针）。"""

    direction: str
    amp_rad: float
    block: int
    probe_count: int
    peak_std_over_mean: float
    worst_probe_peak_std_over_mean: float
    sum_std_over_mean: float
    noise_rms_counts: float
    noise_rms_per_ms: float | None
    passed: bool
    probes: tuple[ProbeStability, ...]

    @property
    def name(self) -> str:
        """块的短名，用于 FAIL 清单。"""
        return f"{self.direction}@amp{self.amp_rad:.3f}_b{self.block:02d}"

    def as_dict(self) -> dict[str, Any]:
        """转成可直接 ``json.dumps`` 的字典。"""
        return {
            "name": self.name,
            "direction": self.direction,
            "amp_rad": self.amp_rad,
            "block": self.block,
            "probe_count": self.probe_count,
            "peak_std_over_mean": _jsonable(self.peak_std_over_mean),
            "worst_probe_peak_std_over_mean": _jsonable(
                self.worst_probe_peak_std_over_mean
            ),
            "sum_std_over_mean": _jsonable(self.sum_std_over_mean),
            "noise_rms_counts": _jsonable(self.noise_rms_counts),
            "noise_rms_per_ms": _jsonable(self.noise_rms_per_ms),
            "passed": self.passed,
            "probes": [p.as_dict() for p in self.probes],
        }


@dataclass(frozen=True)
class StabilityReport:
    """整次 run 的帧间稳定性报告。"""

    run: str
    origin_xy: tuple[int, int]
    crop: int
    threshold: float
    blocks: tuple[BlockStability, ...]
    passed: bool
    failing_blocks: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """转成报告 JSON（UTF-8 无 BOM 写出由调用方负责）。"""
        return {
            "schema": SCHEMA,
            "run": self.run,
            "origin_xy": list(self.origin_xy),
            "crop": self.crop,
            "frame_stability_max": self.threshold,
            "passed": self.passed,
            "failing_blocks": list(self.failing_blocks),
            "blocks": [b.as_dict() for b in self.blocks],
        }


def _jsonable(value: Any) -> Any:
    """numpy 标量 / NaN / inf 转成严格 JSON 可序列化的值。"""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _read_json(path: Path) -> dict[str, Any] | list[Any]:
    """读 JSON；文件缺失或非法时抛 ``StabilityError``。"""
    if not path.is_file():
        raise StabilityError(f"缺少文件: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise StabilityError(f"无法解析 JSON {path}: {exc}") from exc


def _exposure_map(run_dir: Path) -> dict[str, float]:
    """从 ``manifest.json`` 建 ``file -> exposure_ms`` 映射；缺失时返回空表。"""
    manifest_path = run_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return {}
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, list):
        return {}
    out: dict[str, float] = {}
    for row in manifest:
        if not isinstance(row, dict):
            continue
        name = row.get("file")
        if not isinstance(name, str):
            continue
        try:
            value = float(row.get("exposure_ms", 0.0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0.0:
            out[name] = value
    return out


def probe_metrics(raw: np.ndarray, origin_xy: tuple[int, int], crop: int) -> dict[str, float]:
    """在裁切窗内算单探针的峰值起伏 / 总和起伏 / 噪声 RMS。

    ``raw`` 形状须为 ``(frames, H, W)``。``noise_rms_counts`` 的口径与离线分析
    脚本的 ``var_of_mean`` 完全一致（``ddof=1`` 且除以帧数）。
    """
    raw = np.asarray(raw)
    if raw.ndim != 3:
        raise StabilityError(f"raw_frames 维度应为 (frames, H, W)，实得 {raw.shape}")
    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    if raw.shape[1] < y0 + crop or raw.shape[2] < x0 + crop:
        raise StabilityError(
            f"窗口越界 origin_xy=({x0}, {y0}) crop={crop} 超出 frame shape={raw.shape[1:]}"
        )
    box = raw[:, y0 : y0 + crop, x0 : x0 + crop].astype(np.float64)
    n_frames = box.shape[0]
    peaks = box.max(axis=(1, 2))
    sums = box.sum(axis=(1, 2))
    # 与 direction_amplitude_abba_analysis_20261201.py:631-633 同口径：
    if n_frames > 1:
        peak_std = float(np.std(peaks, ddof=1))
        sum_std = float(np.std(sums, ddof=1))
        var_of_mean = box.var(axis=0, ddof=1) / n_frames
        noise_rms = float(np.sqrt(np.mean(var_of_mean)))
    else:
        peak_std = sum_std = noise_rms = 0.0
    peak_mean = float(np.mean(peaks))
    sum_mean = float(np.mean(sums))
    return {
        "peak_std_over_mean": peak_std / peak_mean if peak_mean > 0.0 else float("nan"),
        "sum_std_over_mean": sum_std / sum_mean if sum_mean > 0.0 else float("nan"),
        "noise_rms_counts": noise_rms,
    }


def analyze_run(run_dir: Path, threshold: float) -> StabilityReport:
    """读 run 目录的 analysis JSON 与 sample npz，逐块汇总帧间稳定性。"""
    analysis = _read_json(run_dir / ANALYSIS_NAME)
    if not isinstance(analysis, dict):
        raise StabilityError(f"{ANALYSIS_NAME} 顶层须为对象")
    try:
        origin_raw = analysis["origin_xy"]
        crop = int(analysis["crop"])
        directions = analysis["directions"]
    except KeyError as exc:
        raise StabilityError(f"{ANALYSIS_NAME} 缺少字段 {exc}") from exc
    if not isinstance(origin_raw, (list, tuple)) or len(origin_raw) != 2:
        raise StabilityError(f"origin_xy 非法: {origin_raw!r}")
    origin_xy = (int(origin_raw[0]), int(origin_raw[1]))
    if crop <= 0 or not isinstance(directions, list):
        raise StabilityError(f"crop / directions 非法: crop={crop}")

    exposure = _exposure_map(run_dir)
    blocks: list[BlockStability] = []
    for direction in directions:
        if not isinstance(direction, dict):
            continue
        dname = str(direction.get("name", "?"))
        amps = direction.get("amps", [])
        if not isinstance(amps, list):
            continue
        for amp_entry in amps:
            if not isinstance(amp_entry, dict):
                continue
            try:
                amp = float(amp_entry["amp_rad"])
            except (KeyError, TypeError, ValueError):
                continue
            for block_entry in amp_entry.get("blocks", []):
                if not isinstance(block_entry, dict):
                    continue
                block_no = int(block_entry.get("block", 0))
                files = block_entry.get("probe_files", [])
                labels = block_entry.get("probe_labels", [])
                if not isinstance(files, list) or not files:
                    continue
                probes: list[ProbeStability] = []
                for index, file_name in enumerate(files):
                    name = str(file_name)
                    npz_path = run_dir / name
                    if not npz_path.is_file():
                        raise StabilityError(f"缺少探针 npz: {npz_path}")
                    try:
                        with np.load(npz_path) as data:
                            if "raw_frames" not in data:
                                raise StabilityError(f"{npz_path} 缺少 raw_frames")
                            raw = data["raw_frames"]
                            metrics = probe_metrics(raw, origin_xy, crop)
                    except StabilityError:
                        raise
                    except (OSError, ValueError) as exc:
                        raise StabilityError(f"无法读取 {npz_path}: {exc}") from exc
                    label = str(labels[index]) if index < len(labels) else name
                    ems = exposure.get(name)
                    per_ms = (
                        metrics["noise_rms_counts"] / ems
                        if ems is not None and ems > 0.0
                        else None
                    )
                    probes.append(
                        ProbeStability(
                            label=label,
                            file=name,
                            n_frames=int(raw.shape[0]),
                            exposure_ms=ems,
                            peak_std_over_mean=metrics["peak_std_over_mean"],
                            sum_std_over_mean=metrics["sum_std_over_mean"],
                            noise_rms_counts=metrics["noise_rms_counts"],
                            noise_rms_per_ms=per_ms,
                        )
                    )
                peak_values = [p.peak_std_over_mean for p in probes]
                sum_values = [p.sum_std_over_mean for p in probes]
                nr_values = [p.noise_rms_counts for p in probes]
                per_ms_values = [p.noise_rms_per_ms for p in probes]
                peak_mean = float(np.mean(peak_values))
                valid_per_ms = [v for v in per_ms_values if v is not None]
                blocks.append(
                    BlockStability(
                        direction=dname,
                        amp_rad=amp,
                        block=block_no,
                        probe_count=len(probes),
                        peak_std_over_mean=peak_mean,
                        worst_probe_peak_std_over_mean=float(np.max(peak_values)),
                        sum_std_over_mean=float(np.mean(sum_values)),
                        noise_rms_counts=float(np.mean(nr_values)),
                        noise_rms_per_ms=(
                            float(np.mean(valid_per_ms)) if valid_per_ms else None
                        ),
                        passed=bool(peak_mean <= threshold),
                        probes=tuple(probes),
                    )
                )

    if not blocks:
        raise StabilityError(f"{ANALYSIS_NAME} 里找不到任何含 probe_files 的块")
    failing = tuple(b.name for b in blocks if not b.passed)
    return StabilityReport(
        run=str(run_dir),
        origin_xy=origin_xy,
        crop=crop,
        threshold=float(threshold),
        blocks=tuple(blocks),
        passed=not failing,
        failing_blocks=failing,
    )


def format_table(report: StabilityReport) -> str:
    """打印「方向 / 幅值 / 块 / 指标 / 判定」表 + FAIL 清单。"""
    lines = [
        f"[frame-stability] run={report.run}",
        f"[frame-stability] origin_xy={list(report.origin_xy)} crop={report.crop} "
        f"threshold(peak_std/mean)={report.threshold:.4f}",
        "",
        "| 方向 | amp(rad) | 块 | 探针数 | peak_std/mean | 最差探针 | sum_std/mean | "
        "noise_rms(counts) | noise_rms(counts/ms) | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for block in report.blocks:
        per_ms = (
            "n/a"
            if block.noise_rms_per_ms is None
            else f"{block.noise_rms_per_ms:.2f}"
        )
        verdict = "PASS" if block.passed else "FAIL"
        lines.append(
            f"| {block.direction} | {block.amp_rad:.3f} | {block.block} | "
            f"{block.probe_count} | {block.peak_std_over_mean:.4f} | "
            f"{block.worst_probe_peak_std_over_mean:.4f} | "
            f"{block.sum_std_over_mean:.5f} | {block.noise_rms_counts:.3f} | "
            f"{per_ms} | {verdict} |"
        )
    lines.append("")
    if report.failing_blocks:
        lines.append(f"[frame-stability] FAIL 块数={len(report.failing_blocks)}:")
        for name in report.failing_blocks:
            lines.append(f"  - {name}")
        lines.append(
            "[frame-stability] 结论：帧间起伏超标，不满足 diff_snr≥6 的验证前提；"
            "请按 run7 链先排查 SLM 相位保持 / 控制器状态后重采。"
        )
    else:
        lines.append("[frame-stability] 全部块 PASS：帧间稳定性满足阈值。")
    return "\n".join(lines)


def _synthetic_npz(path: Path, *, jitter: bool, n_frames: int, crop: int, seed: int) -> None:
    """写一个合成探针 npz：稳定帧或大幅抖动帧，用于 ``--self-test``。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:crop, 0:crop]
    spot = 1000.0 * np.exp(-(((xx - crop / 2) ** 2 + (yy - crop / 2) ** 2) / 40.0))
    frames = np.empty((n_frames, crop, crop), dtype=np.float64)
    for index in range(n_frames):
        scale = rng.uniform(0.8, 1.2) if jitter else 1.0
        frames[index] = np.clip(spot * scale + rng.normal(0.0, 2.0, (crop, crop)), 0, None)
    np.savez(path, raw_frames=frames.astype(np.uint16))


def self_test() -> int:
    """内置合成数据自检：稳定帧 PASS、抖动帧 FAIL、噪声 RMS 解析值一致。"""
    n_frames = 5
    crop = 32
    seed = 20261203
    with tempfile.TemporaryDirectory(prefix="abba_frame_stability_self_test_") as tmp:
        root = Path(tmp)
        for tag, jitter in (("stable", False), ("jitter", True)):
            run_dir = root / tag
            run_dir.mkdir()
            files: list[str] = []
            labels: list[str] = []
            for index in range(4):
                name = f"sample_{index:04d}.npz"
                _synthetic_npz(
                    run_dir / name,
                    jitter=jitter,
                    n_frames=n_frames,
                    crop=crop,
                    seed=seed + index,
                )
                files.append(name)
                labels.append(f"test_{tag}_p{index}")
            analysis = {
                "schema": "self-test",
                "origin_xy": [0, 0],
                "crop": crop,
                "directions": [
                    {
                        "name": "E1",
                        "amps": [
                            {
                                "amp_rad": 0.03,
                                "blocks": [
                                    {
                                        "block": 1,
                                        "probe_files": files,
                                        "probe_labels": labels,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
            manifest = [
                {"file": name, "exposure_ms": 0.08} for name in files
            ]
            (run_dir / ANALYSIS_NAME).write_text(
                json.dumps(analysis, ensure_ascii=False), encoding="utf-8"
            )
            (run_dir / MANIFEST_NAME).write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
            )
            report = analyze_run(run_dir, DEFAULT_FRAME_STABILITY_MAX)
            if jitter:
                if report.passed:
                    raise SystemExit("self-test FAIL: 抖动帧未被判为 FAIL")
                print(
                    f"self-test PASS: 抖动帧 peak_std/mean="
                    f"{report.blocks[0].peak_std_over_mean:.4f} > "
                    f"{DEFAULT_FRAME_STABILITY_MAX:.4f} -> FAIL"
                )
            else:
                if not report.passed:
                    raise SystemExit("self-test FAIL: 稳定帧被误判为 FAIL")
                print(
                    f"self-test PASS: 稳定帧 peak_std/mean="
                    f"{report.blocks[0].peak_std_over_mean:.4f} <= "
                    f"{DEFAULT_FRAME_STABILITY_MAX:.4f} -> PASS"
                )

        # 解析校验：纯高斯噪声 sigma=1、n=5 帧时 noise_rms = sigma / sqrt(n)。
        rng = np.random.default_rng(seed + 999)
        clean = np.full((n_frames, crop, crop), 500.0)
        noisy = clean + rng.normal(0.0, 1.0, clean.shape)
        metrics = probe_metrics(noisy, (0, 0), crop)
        expected = 1.0 / math.sqrt(n_frames)
        if abs(metrics["noise_rms_counts"] - expected) > 0.02:
            raise SystemExit(
                f"self-test FAIL: noise_rms {metrics['noise_rms_counts']:.4f} "
                f"偏离解析值 {expected:.4f}"
            )
        print(
            f"self-test PASS: noise_rms={metrics['noise_rms_counts']:.4f} "
            f"~ 解析值 {expected:.4f} (sigma/sqrt(n))"
        )
    print("self-test 全部通过")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI：默认只出报告；``--strict`` 才把 FAIL 变成非零退出码。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="采集 run 目录（含 analysis JSON 与 sample npz）")
    parser.add_argument(
        "--frame-stability-max",
        type=float,
        default=DEFAULT_FRAME_STABILITY_MAX,
        help=f"峰值 std/mean 的 FAIL 阈值（默认 {DEFAULT_FRAME_STABILITY_MAX}）",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="任一 FAIL 即退出 2（采集后质检门禁；默认关闭，只报告不拦截）",
    )
    parser.add_argument("--json", type=Path, help="可选：把报告 JSON 写到该路径")
    parser.add_argument("--self-test", action="store_true", help="内置合成数据自检")
    return parser


def main(argv: list[str] | None = None) -> int:
    """入口：自检 / 回放 / 采集后质检。"""
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.run is None:
        print("ERROR: 需给 --run <run目录> 或 --self-test", file=sys.stderr)
        return 2
    if not args.run.is_dir():
        print(f"ERROR: --run 不是目录: {args.run}", file=sys.stderr)
        return 2
    if not math.isfinite(args.frame_stability_max) or args.frame_stability_max <= 0.0:
        print("ERROR: --frame-stability-max 须为正有限数", file=sys.stderr)
        return 2
    try:
        report = analyze_run(args.run, args.frame_stability_max)
    except StabilityError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_table(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[frame-stability] 报告已写: {args.json}")
    if args.strict and not report.passed:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
