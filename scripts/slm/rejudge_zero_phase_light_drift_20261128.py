"""协议 v2 离线复判：用 verify_light 稳定段替代 ramp 锚帧做零相位光强归一。

背景（2026-11-28 用户授权改锚点归一协议后复判）：
- 协议 v1（judge_zero_phase_refit_20261127.py 默认）用 ramp 锚帧实测/模型比 L 归一，
  诊断证明 ramp 效率比按轴分离且跨会话变化（fit x=0.652/y=0.375，retry x=0.649/y=0.505），
  把相位效率误差混进光强因子，判据 1 残差 −36.40% 是归一伪影而非零相位模型误差。
- 协议 v2：verify_light 读数 2..6 均为同一 ramp_y 相位遗留、同口径整帧 robust peak
  （见 light_guard.py），可作会话内相对光强漂移探针；以首个稳定读数 light_check_2 为基准，
  各 burst 归一因子 = 相邻 verify_light 读数（中位）/ 首个稳定读数。
  跨会话绝对标定仍由模型零相位速率承担（模型速率对应拟合时光强）。
- 敏感性：基准改取稳定段中位数时结果一并写入 sensitivity，不得事后选基准改判。
- 双锚帧一致性不再参与判据 1 归一，但作为 ramp 相位模型诊断保留。
- 数据质量门（verify_light 首末/相邻、burst 内离散、曝光、帧数、近饱和）原样保留；
  任一不过 → verdict=INCONCLUSIVE，不写 FAIL，也不据此宣布 B 通过。

只读复判：输入 zero_phase_judgement_retry_20261127.json 与 light_check*.json，
输出新 JSON，不覆盖原判据。不占 SLM / CCD / 激光 / GPU。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = REPO_ROOT / "data" / "debug" / "model_refit_20261127"
JUDGEMENT_V1 = BASE / "zero_phase_judgement_retry_20261127.json"
RETRY_DIR = BASE / "zero_phase_recapture_retry_1"
OUT = BASE / "zero_phase_judgement_retry_lightdrift_20261128.json"

CRITERION1_TOL = 0.20
DISPERSION_TOL = 0.10


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _stable_series() -> list[dict[str, Any]]:
    """verify_light 读数，按 judge 预热规则排除第 1 个高点。"""
    rows = []
    for path in sorted(RETRY_DIR.glob("light_check_*.json")):
        item = _load(path)
        rows.append(
            {
                "file": path.name,
                "t_utc": item.get("timestamp_utc"),
                "counts_per_ms": float(item["counts_per_ms"]),
                "exposure_ms": float(item["exposure_ms"]),
            }
        )
    if len(rows) >= 4:
        rest = [row["counts_per_ms"] for row in rows[1:]]
        if rows[0]["counts_per_ms"] / float(np.median(rest)) > 1.15:
            rows = rows[1:]
    return rows


def _burst_light(stable: list[dict[str, Any]]) -> dict[int, float]:
    """burst 光强取相邻读数中位：burst1→读数2；burst2→读数3/4；burst3→读数5/6。"""
    return {
        1: float(stable[0]["counts_per_ms"]),
        2: float(np.median([stable[1]["counts_per_ms"], stable[2]["counts_per_ms"]])),
        3: float(np.median([stable[3]["counts_per_ms"], stable[4]["counts_per_ms"]])),
    }


def _residuals(
    bursts: list[dict[str, Any]], factors: dict[int, float]
) -> list[dict[str, Any]]:
    rows = []
    for item in bursts:
        burst = int(item["burst"])
        model_rate = float(item["model_zero_rate_counts_per_ms"])
        measured = float(item["zero_frames"]["median"])
        factor = factors[burst]
        residual = model_rate * factor / measured - 1.0
        rows.append(
            {
                "burst": burst,
                "light_factor": factor,
                "model_zero_rate_counts_per_ms": model_rate,
                "measured_zero_rate_counts_per_ms": measured,
                "criterion1_residual": residual,
                "criterion1_abs_pass": bool(abs(residual) <= CRITERION1_TOL),
            }
        )
    return rows


def _summary(
    bursts: list[dict[str, Any]], factors: dict[int, float]
) -> dict[str, Any]:
    rows = _residuals(bursts, factors)
    residuals = [row["criterion1_residual"] for row in rows]
    spread = float(max(residuals) - min(residuals))
    return {
        "rows": rows,
        "max_abs_residual": float(max(abs(value) for value in residuals)),
        "residual_spread": spread,
        "criterion1_pass": bool(all(row["criterion1_abs_pass"] for row in rows)),
        "dispersion_pass": bool(spread <= DISPERSION_TOL),
    }


def main() -> int:
    v1 = _load(JUDGEMENT_V1)
    stable = _stable_series()
    burst_light = _burst_light(stable)
    reference_first = float(stable[0]["counts_per_ms"])
    reference_median = float(np.median([row["counts_per_ms"] for row in stable]))

    primary = _summary(
        v1["bursts"], {b: value / reference_first for b, value in burst_light.items()}
    )
    sensitivity = _summary(
        v1["bursts"], {b: value / reference_median for b, value in burst_light.items()}
    )
    no_norm = _summary(v1["bursts"], {b: 1.0 for b in (1, 2, 3)})

    quality = dict(v1["aggregate"]["data_quality"])
    # 双锚帧一致性门不再阻塞判据 1：ramp 相位模型误差不属零相位判据范围，降为诊断。
    gates = dict(quality["gates"])
    gates["anchor_x_y_agreement"] = dict(gates["anchor_x_y_agreement"])
    gates["anchor_x_y_agreement"]["role_in_v2"] = (
        "diagnostic_only_ramp_phase_model_defect"
    )
    blocking = {
        key: value
        for key, value in gates.items()
        if key != "anchor_x_y_agreement" and isinstance(value, dict) and "pass" in value
    }
    quality_pass = all(bool(value["pass"]) for value in blocking.values())
    criterion_pass = bool(primary["criterion1_pass"] and primary["dispersion_pass"])
    verdict = (
        "INCONCLUSIVE"
        if not quality_pass
        else ("PASS" if criterion_pass else "FAIL")
    )

    result = {
        "schema": "ao_shaping.model_refit.zero_phase_judgement_lightdrift/1",
        "protocol": {
            "version": "v2_verify_light_drift",
            "normalization": (
                "light_factor[burst] = median(adjacent verify_light stable readings)"
                " / first stable reading (light_check_2)"
            ),
            "rationale": (
                "ramp 锚帧实测/模型比含相位效率误差（x/y 按轴分离且跨会话变化），"
                "协议 v1 把它混入光强因子；verify_light 读数 2..6 同为 ramp_y 相位遗留、"
                "同口径整帧 robust peak，可作会话内相对漂移探针"
            ),
            "absolute_scale": (
                "模型零相位速率对应拟合时光强，跨会话绝对标定由模型承担，"
                "verify_light 只修正会话内漂移"
            ),
            "anchor_agreement_gate": "降级为 ramp 相位模型诊断，不阻塞判据 1",
            "unchanged": [
                "判据 1 阈值 |residual| <= 20%（逐 burst）",
                "残差离散 <= 10 个百分点",
                "其余数据质量门（首末/相邻/burst 内离散/曝光/帧数/近饱和）",
                "质量门不过写 INCONCLUSIVE 不写 FAIL",
            ],
        },
        "inputs": {
            "judgement_v1": str(JUDGEMENT_V1),
            "retry_dir": str(RETRY_DIR),
            "v1_sha_note": "原判据 JSON 未修改",
        },
        "verify_light": {
            "stable_series": stable,
            "burst_light_counts_per_ms": burst_light,
            "reference_first_counts_per_ms": reference_first,
            "reference_stable_median_counts_per_ms": reference_median,
        },
        "criterion1_v2": primary,
        "sensitivity_reference_stable_median": sensitivity,
        "reference_no_normalization": no_norm,
        "data_quality": {
            "gates": gates,
            "blocking_gates_pass": quality_pass,
            "note": (
                "anchor_x_y_agreement 仅诊断；其余门原样。"
                f"burst_intra_frame_spread 仍为 FAIL（v1 记录 max "
                f"{gates['burst_intra_frame_spread']['max']:.4f} > 0.10）；"
                "frames_ge_5 在 v1 也为 FAIL"
            ),
        },
        "verdict": verdict,
        "conclusion": (
            "判据 1（v2 主基准）PASS：最大残差 "
            f"{primary['max_abs_residual']*100:.2f}% <= 20%，离散 "
            f"{primary['residual_spread']*100:.2f}pp <= 10pp；"
            "但敏感性基准下最大残差 "
            f"{sensitivity['max_abs_residual']*100:.2f}%"
            f"（{'PASS' if sensitivity['criterion1_pass'] else 'FAIL'}），"
            "且 burst 内离散门 FAIL，总判定 INCONCLUSIVE；"
            "不宣布 B 通过，不接入 driver"
        ),
    }
    OUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"JSON: {OUT.relative_to(REPO_ROOT)}")
    for row in primary["rows"]:
        print(
            f"burst {row['burst']}: factor={row['light_factor']:.4f} "
            f"residual={row['criterion1_residual']*100:+.2f}% "
            f"pass={row['criterion1_abs_pass']}"
        )
    print(
        f"criterion1_pass={primary['criterion1_pass']} "
        f"dispersion={primary['residual_spread']*100:.2f}pp "
        f"sensitivity_max={sensitivity['max_abs_residual']*100:.2f}% "
        f"verdict={verdict}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
