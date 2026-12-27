"""只读核验历史吞吐与串扰。直接按文件执行，拒绝路径只依赖标准库。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

_RECORD = (
    Path(__file__).resolve().parents[5]
    / "data/debug/dynamic_closed_loop_20261223/stage234_20261223T125302Z/record.json"
)
_DIGEST = "7856ebb93c17de3da23521e9a77183ed055a54a2abd59f1cae5478c31fec1b94"


def preflight() -> dict[str, Any]:
    """历史记录只能估算耗时，不能充当冻结的设备授权配置。"""
    raw = _RECORD.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("原始压测记录校验失败")
    stage = json.loads(raw)["stage3_throughput"]
    stress = stage["stress_100_rounds"]
    sweep = stage["sweep"]
    return dict(
        hardware=False,
        authorized=False,
        source=str(_RECORD),
        sha256=_DIGEST,
        reason="没有通过串扰门的冻结配置，禁止获取设备锁、打开设备或下发相位",
        measured_config=stage["selected_fast_cfg"],
        tested=len(sweep),
        min_rel_l2=min(item["crosstalk_rel_l2_max"] for item in sweep),
        passed=sum(item["pass_zero_crosstalk"] for item in sweep),
        serial_pair_estimate_ms=2 * stress["median_round_ms"],
        conservative_pair_budget_ms=2 * stress["p95_round_ms"],
        note="两次单轮统计量相加，仅作预算，不代表双轮实测分位数或物理极限。未计入求解与评价。",
        required=[
            "独占台架锁，核对设备身份、标定、固定增益和曝光回读",
            "关联目标版本、相位回读、帧号及曝光时间，持久化原始帧和逐轮时序",
            "全部目标反馈复测通过且最慢不超过1000ms，同曝光ABBA确认",
            "归零后关闭SLM、关闭相机、释放锁并核验释放记录",
        ],
    )


def execute() -> None:
    """尚无可执行的冻结配置。任意外部参数均不能绕过拒绝。"""
    raise PermissionError("真机拒绝执行，缺少冻结合格配置及可取消的采集接口")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="仅核查历史记录与预算")
    args = parser.parse_args()
    try:
        if not args.dry_run:
            execute()
        print(json.dumps(preflight(), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        print(
            json.dumps(
                dict(authorized=False, hardware=False, error=str(exc)),
                ensure_ascii=False,
            )
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
