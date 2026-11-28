#!/usr/bin/env python3
"""采集降时离线验证（2026-11-28）。

对已归档的采集会话做离线校验：统计每轮采集的丢帧数、保存帧数、单轮耗时，
并模拟 discard_frames 3→2 对总采集墙钟的影响。纯离线，不碰硬件、不改采集代码。

用法：
    python scripts/slm/offline_capture_timing_validation_20261128.py \
        --session data/debug/slm_transfer/20261118_transfer_mil_zernike_probe_v1 \
        [--session ...]
    python scripts/slm/offline_capture_timing_validation_20261128.py \
        --session data/debug/slm_transfer/20261118_transfer_mil_zernike_probe_v1 \
        --discard-from 3 --discard-to 2

输出：终端表格 + JSON 报告。
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _load_manifest(session: Path) -> list[dict[str, Any]]:
    manifest_path = session / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺 manifest.json：{manifest_path}")
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"manifest.json 不是列表：{manifest_path}")
    return rows


def _load_session(session: Path) -> dict[str, Any]:
    session_path = session / "session.json"
    if not session_path.is_file():
        return {}
    return json.loads(session_path.read_text(encoding="utf-8"))


def _extract_round_stats(row: dict[str, Any], index: int) -> dict[str, Any]:
    """从单条 manifest 行提取采集统计。"""
    frames: list[dict[str, Any]] = row.get("frames", [])
    probe_clocks: list[dict[str, Any]] = row.get("exposure_probe_clocks", [])
    exposure_setting: dict[str, Any] = row.get("exposure_setting", {})

    measure_frames = len(frames)
    probe_count = len(probe_clocks)
    # manifest 不一定记录 discard_frames；不要把 probe 帧数差当成实测丢帧数。
    explicit_discard = row.get("discard_frames")
    if explicit_discard is None:
        explicit_discard = exposure_setting.get("discard_frames")

    monotonic_ns: list[float] = []
    end_monotonic_ns: list[float] = []
    for fr in frames:
        start = fr.get("monotonic_ns")
        end = fr.get("end_monotonic_ns")
        if start is not None and end is not None:
            monotonic_ns.append(float(start))
            end_monotonic_ns.append(float(end))

    round_duration_ms = (
        (end_monotonic_ns[-1] - monotonic_ns[0]) / 1e6
        if monotonic_ns and end_monotonic_ns
        else 0.0
    )
    per_frame_ms = (
        [(e - s) / 1e6 for s, e in zip(monotonic_ns, end_monotonic_ns, strict=False)]
        if monotonic_ns and end_monotonic_ns
        else []
    )

    return {
        "index": index,
        "file": row.get("file", ""),
        "label": row.get("label", ""),
        "exposure_ms": row.get("exposure_ms", exposure_setting.get("exposure_ms")),
        "measure_frames": measure_frames,
        "probe_clocks": probe_count,
        "discard_frames": explicit_discard,
        "round_duration_ms": round_duration_ms,
        "per_frame_ms": per_frame_ms,
        "exposure_status": exposure_setting.get("status", ""),
        "exposure_reads": exposure_setting.get("reads", 0),
    }


def _simulate_discard_change(
    stats: list[dict[str, Any]], from_discard: int, to_discard: int
) -> dict[str, Any]:
    """模拟 discard_frames 变化后的总采集耗时。

    每轮节省 = (from_discard - to_discard) × 该轮单帧均值。
    该模拟假设所有轮次都按同一 discard 参数采集，用于评估参数改动的理论收益。
    """
    if from_discard == to_discard:
        return {"changed": False, "delta_ms": 0.0}

    per_frame_ms_all: list[float] = []
    discard_savings = 0.0
    applicable_rounds = 0

    for s in stats:
        if s["per_frame_ms"]:
            mean_frame = statistics.mean(s["per_frame_ms"])
            per_frame_ms_all.extend(s["per_frame_ms"])
            savings = (from_discard - to_discard) * mean_frame
            discard_savings += savings
            applicable_rounds += 1

    return {
        "changed": True,
        "delta_ms": discard_savings,
        "applicable_rounds": applicable_rounds,
        "mean_per_frame_ms": (
            statistics.mean(per_frame_ms_all) if per_frame_ms_all else 0.0
        ),
    }


def _format_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "idx",
        "label",
        "exposure",
        "discard",
        "measure",
        "duration_ms",
    ]
    widths = [max(len(h), *(len(str(r.get(h, ""))) for r in rows)) for h in headers]
    sep = "  ".join("-" * w for w in widths)
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=False)), sep]
    for r in rows:
        cells = [
            str(r["index"]),
            r["label"],
            f"{r['exposure_ms']:.3f}" if r["exposure_ms"] is not None else "?",
            str(r["discard_frames"]) if r["discard_frames"] is not None else "未记录",
            str(r["measure_frames"]),
            f"{r['round_duration_ms']:.1f}",
        ]
        lines.append("  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=False)))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="采集降时离线验证：统计帧数与耗时，模拟 discard_frames 改动影响。"
    )
    parser.add_argument(
        "--session",
        action="append",
        required=True,
        help="采集会话目录（含 manifest.json），可多次传入。",
    )
    parser.add_argument(
        "--discard-from",
        type=int,
        default=3,
        help="模拟的起点 discard_frames（默认 3）。",
    )
    parser.add_argument(
        "--discard-to",
        type=int,
        default=2,
        help="模拟的终点 discard_frames（默认 2）。",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON 报告输出路径（默认打印到终端）。",
    )
    args = parser.parse_args()

    all_stats: list[dict[str, Any]] = []
    session_meta: list[dict[str, Any]] = []

    for session_str in args.session:
        session = Path(session_str)
        try:
            rows = _load_manifest(session)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[跳过] {session}：{exc}")
            continue

        stats = [_extract_round_stats(row, i) for i, row in enumerate(rows)]
        all_stats.extend(stats)

        sinfo = _load_session(session)
        async_write = sinfo.get("async_capture_write")
        session_meta.append(
            {
                "session": session.name,
                "samples": len(rows),
                "async_capture_write": async_write,
            }
        )

        if not stats:
            continue
        total_ms = sum(s["round_duration_ms"] for s in stats)
        mean_ms = total_ms / len(stats) if stats else 0.0
        print(f"\n=== {session.name} ===")
        print(_format_table(stats))
        print(
            f"轮次：{len(stats)}  总采集：{total_ms:.1f} ms  均值：{mean_ms:.1f} ms/轮"
        )
        if async_write is not None:
            print(f"async_capture_write：{async_write}")
        else:
            print("async_capture_write：未记录（默认 False）")

    if not all_stats:
        print("\n没有可校验的会话。")
        return 1

    simulation = _simulate_discard_change(all_stats, args.discard_from, args.discard_to)

    report = {
        "sessions": session_meta,
        "per_round": all_stats,
        "discard_simulation": {
            "from": args.discard_from,
            "to": args.discard_to,
            **simulation,
        },
    }

    if simulation["changed"]:
        total_ms = sum(s["round_duration_ms"] for s in all_stats)
        savings_pct = (simulation["delta_ms"] / total_ms * 100) if total_ms else 0.0
        print(
            f"\n=== discard_frames {args.discard_from}→{args.discard_to} 模拟 ===\n"
            f"节省：{simulation['delta_ms']:.1f} ms（{savings_pct:.1f}%）\n"
            f"受影响轮次：{simulation['applicable_rounds']}  "
            f"单帧均值：{simulation['mean_per_frame_ms']:.1f} ms"
        )
    else:
        print(f"\n=== discard_frames 不变（{args.discard_from}），无模拟结果 ===")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"报告已写入：{args.out}")
    else:
        print("\nJSON 报告（前 2000 字符）：")
        print(json.dumps(report, indent=2, ensure_ascii=False)[:2000])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
