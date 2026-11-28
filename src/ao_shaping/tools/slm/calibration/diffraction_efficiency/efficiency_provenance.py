"""衍射效率探针报告的溯源视图：只读 ``summary.json``，统一 ``η = E_blaze / F0``。

动机（2026-11-28）：运行期报告与部分脚本只保留 η 标量，F0 / E_blaze / 饱和状态
留在探针 ``summary.json`` 里，事后无法核对分母是否被换过。本模块把一份探针
summary 展开成固定的报告字段，供 GUI / runner / 离线报告共用：

* ``eta`` 与 ``eta_from_counts`` 同时给出，前者优先采信探针的
  ``relative_efficiency.blaze_energy_share``，后者按 ``E_blaze / F0`` 复算；
* ``F0_counts`` / ``E_blaze_counts`` / ``blaze_order`` 原样保留；
* ``qualified`` 与 ``baseline_saturation`` / ``blaze_saturation`` 来自探针的
  ``quality`` 门禁；
* ``legacy_ratios`` 只作诊断，``legacy_ratio_used_for_eta`` 恒为 ``False``。

本模块不改采集、不碰硬件；是否把字段接进运行期报告由调用方决定。
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

ETA_DEFINITION = "E_blaze / F0"
# 探针写入 blaze_energy_share 时可能按 4 位小数四舍五入；低于该容差视为同一口径。
_ETA_MATCH_TOLERANCE = 1e-4


def _positive_finite(value: Any, name: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} 必须为正有限数，实际 {value!r}")
    return number


def _blaze_order(
    relative: Mapping[str, Any], lobe: Mapping[str, Any], energies: Mapping[str, Any]
) -> str:
    order = relative.get("blaze_order") or lobe.get("orders", {}).get("blaze_order")
    if order is None:
        first_orders = [o for o in ("plus_one", "minus_one") if o in energies]
        if not first_orders:
            raise KeyError("探针没有 ±1 级能量，无法确定闪耀级")
        order = max(first_orders, key=lambda o: float(energies[o]))
    return str(order)


def efficiency_report_from_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    """把探针 ``summary.json`` 展开成统一效率报告字段。

    Args:
        payload: 探针 summary 的 JSON 对象（``relative_efficiency`` / ``lobe`` /
            ``quality`` 三节）。

    Returns:
        含 ``eta``、``eta_from_counts``、``F0_counts``、``E_blaze_counts``、
        ``blaze_order``、``qualified``、饱和统计与旧口径诊断字段的字典。

    Raises:
        KeyError: 缺 ``relative_efficiency`` / ``lobe.energies`` 等必需节。
        ValueError: F0 非正、能量非有限、η 越界或探针自报 η 与复算不一致。
    """
    relative = payload["relative_efficiency"]
    lobe = payload["lobe"]
    energies = lobe["energies"]

    flat_zero = _positive_finite(
        relative["baseline_zero_window_counts"], "F0 (baseline_zero_window_counts)"
    )
    order = _blaze_order(relative, lobe, energies)
    blaze_energy = _positive_finite(energies[order], f"E_blaze ({order})")
    eta_from_counts = blaze_energy / flat_zero

    reported = relative.get("blaze_energy_share")
    if reported is None:
        eta = eta_from_counts
    else:
        eta = float(reported)
        if not isfinite(eta) or not (0.0 <= eta <= 1.0):
            raise ValueError(f"探针自报 η 越界或非有限：{reported!r}")
        if abs(eta - eta_from_counts) > _ETA_MATCH_TOLERANCE:
            raise ValueError(
                "探针自报 η 与 E_blaze/F0 不一致："
                f"{eta!r} vs {eta_from_counts!r}（禁止跨口径混用）"
            )

    quality = payload.get("quality")
    qualified: bool | None
    problems: list[str]
    baseline_saturation: Mapping[str, Any] | None
    blaze_saturation: Mapping[str, Any] | None
    if isinstance(quality, Mapping):
        qualified = bool(quality.get("qualified"))
        problems = list(quality.get("problems") or ())
        baseline_saturation = quality.get("baseline")
        blaze_saturation = quality.get("blazed")
    else:
        qualified = None
        problems = []
        baseline_saturation = None
        blaze_saturation = None

    ratios = lobe.get("ratios")
    return {
        "eta": eta,
        "eta_definition": ETA_DEFINITION,
        "eta_from_counts": eta_from_counts,
        "eta_consistent": abs(eta - eta_from_counts) <= _ETA_MATCH_TOLERANCE,
        "F0_counts": flat_zero,
        "E_blaze_counts": blaze_energy,
        "blaze_order": order,
        "qualified": qualified,
        "problems": problems,
        "baseline_saturation": baseline_saturation,
        "blaze_saturation": blaze_saturation,
        "legacy_ratios": dict(ratios) if isinstance(ratios, Mapping) else None,
        "legacy_ratio_used_for_eta": False,
    }
