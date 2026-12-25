"""离轴光瞳门控动态闭环（WS-OPMPC）Stage 1 标定数据契约与查找助手（纯 stdlib 叶子）。

本模块归属 ``utils/slm/`` 叶子层：零 ``torch``、零硬件驱动、零高层依赖，
供 ``algorithm/``、``tools/``、``gui/`` 与离线分析脚本共同复用。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from ao_shaping.utils.slm.bench_constants import SLM_PANEL_H, SLM_PANEL_W

__all__ = [
    "ENCODING_SCALE",
    "FULL_H",
    "FULL_W",
    "PANEL_H",
    "PANEL_W",
    "Stage1Calibration",
    "find_latest_stage1_record",
    "summarize_stage1_record",
]

PANEL_H = SLM_PANEL_H
PANEL_W = SLM_PANEL_W
FULL_W = 2592
FULL_H = 1944
ENCODING_SCALE = 993


@dataclass(frozen=True)
class Stage1Calibration:
    """从 Stage 1 实测 ``record.json`` 解析出的冻结几何与离轴工作区参数。"""

    source_path: str
    pupil_cx_slm: float
    pupil_cy_slm: float
    working_gate_radius_px: float
    jacobian_2x2: tuple[tuple[float, float], tuple[float, float]]
    carrier_fx_cyc_per_px: float
    carrier_fy_cyc_per_px: float
    carrier_period_px: int
    carrier_axis: str
    carrier_sign: int
    roi_size: tuple[int, int]
    roi_center: tuple[int, int]
    zero_xy_ccd: tuple[int, int]
    recommended_start_exposure_ms: float = 0.10

    @classmethod
    def from_record_file(cls, path: str | Path) -> Stage1Calibration:
        """解析 Stage 1 实测 ``record.json``。"""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("verdict") != "STAGE01_COMPLETE":
            raise ValueError(f"标定记录状态非 STAGE01_COMPLETE: {data.get('verdict')!r}")
        pupil = data["stage1b_pupil"]["recommended_pupil"]
        s1c = data["stage1c_carrier_roi"]
        best = s1c["best_carrier"]
        jac = s1c["jacobian"]["jacobian_ccd_px_per_cyc_per_slm_px"]
        ladder = s1c.get("roi_exposure_ladder", [])
        safe = [row for row in ladder if row.get("saturated_px", 1) == 0 and row.get("peak", 9999) <= 3000]
        start_ms = float(safe[-1]["exposure_ms"]) if safe else 0.10
        zxy = data.get("stage1a_flat", {}).get("zero_xy_ccd", [1373, 929])
        return cls(
            source_path=str(p),
            pupil_cx_slm=float(pupil["centre_x_slm"]),
            pupil_cy_slm=float(pupil["centre_y_slm"]),
            working_gate_radius_px=float(pupil["working_gate_radius_px"]),
            jacobian_2x2=(
                (float(jac[0][0]), float(jac[0][1])),
                (float(jac[1][0]), float(jac[1][1])),
            ),
            carrier_fx_cyc_per_px=float(best["fx_cyc_per_px"]),
            carrier_fy_cyc_per_px=float(best["fy_cyc_per_px"]),
            carrier_period_px=int(best["period_px"]),
            carrier_axis=str(best["axis"]),
            carrier_sign=int(best["sign"]),
            roi_size=(int(s1c["roi_actual_size"][0]), int(s1c["roi_actual_size"][1])),
            roi_center=(int(s1c["roi_actual_center"][0]), int(s1c["roi_actual_center"][1])),
            zero_xy_ccd=(int(zxy[0]), int(zxy[1])),
            recommended_start_exposure_ms=start_ms,
        )

    def with_roi(
        self,
        roi_size: tuple[int, int],
        *,
        roi_center: tuple[int, int] | None = None,
    ) -> Stage1Calibration:
        """派生 ROI 尺寸（与可选中心）被覆盖的新标定快照，不改动解析入口与其它字段。"""
        if roi_size is None or len(roi_size) != 2:
            raise ValueError(f"roi_size 必须为 (width, height): {roi_size!r}")
        w, h = int(roi_size[0]), int(roi_size[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"roi_size 必须为正整数: {roi_size!r}")
        center = self.roi_center if roi_center is None else (int(roi_center[0]), int(roi_center[1]))
        return replace(self, roi_size=(w, h), roi_center=center)

    @classmethod
    def default_simulated(cls) -> Stage1Calibration:
        """离线仿真演示用的默认标定快照（数值对齐 2026-12-23 实测光路量级）。"""
        return cls(
            source_path="<simulated>",
            pupil_cx_slm=868.0,
            pupil_cy_slm=597.6,
            working_gate_radius_px=420.0,
            jacobian_2x2=((7596.9, -267.6), (279.7, 7546.3)),
            carrier_fx_cyc_per_px=0.0,
            carrier_fy_cyc_per_px=1.0 / 16.0,
            carrier_period_px=16,
            carrier_axis="y",
            carrier_sign=1,
            roi_size=(512, 512),
            roi_center=(1356, 1402),
            zero_xy_ccd=(1373, 929),
            recommended_start_exposure_ms=0.05,
        )

    def summary_text(self) -> str:
        """用于界面与日志展示的单行摘要。"""
        return (
            f"光瞳 ({self.pupil_cx_slm:.1f}, {self.pupil_cy_slm:.1f}) r={self.working_gate_radius_px:.0f}px | "
            f"载波 {self.carrier_axis}{self.carrier_sign:+d} p={self.carrier_period_px}px | "
            f"ROI {self.roi_size[0]}×{self.roi_size[1]} @ ({self.roi_center[0]}, {self.roi_center[1]})"
        )


def find_latest_stage1_record(root: Path | None = None) -> Path | None:
    """自动查找仓库 ``data/debug/dynamic_closed_loop_*`` 下最新的已完成 Stage 1 标定记录。"""
    base = root if root is not None else Path(__file__).resolve().parents[4]
    debug_dir = base / "data" / "debug"
    if not debug_dir.is_dir():
        return None
    candidates = sorted(
        debug_dir.glob("dynamic_closed_loop_*/stage01_*/record.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for cand in candidates:
        try:
            payload = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("verdict") == "STAGE01_COMPLETE":
            return cand
    return None


def summarize_stage1_record(path: Path) -> tuple[bool, str]:
    """只读校验 Stage 1 ``record.json`` 并返回 ``(ok, 摘要文案)``（GUI 与 CLI 共用）。"""
    if not path.is_file():
        return False, "未找到标定文件"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"JSON 解析失败: {exc}"
    if data.get("verdict") != "STAGE01_COMPLETE":
        return False, f"标定未完成 (verdict={data.get('verdict')!r})"
    try:
        p = data["stage1b_pupil"]["recommended_pupil"]
        s1c = data["stage1c_carrier_roi"]
        best = s1c["best_carrier"]
        roi_sz = s1c["roi_actual_size"]
        roi_ct = s1c["roi_actual_center"]
        jac_rms = s1c["jacobian"]["rms_residual_px"]
    except (KeyError, TypeError) as exc:
        return False, f"缺少必要标定字段: {exc}"
    return (
        True,
        f"光瞳 ({p['centre_x_slm']:.1f}, {p['centre_y_slm']:.1f}) r={p['working_gate_radius_px']:.0f}px | "
        f"载波 {best['axis']}{best['sign']:+d} p={best['period_px']}px (J_rms={jac_rms:.2f}px) | "
        f"ROI {roi_sz[0]}×{roi_sz[1]} @ ({roi_ct[0]}, {roi_ct[1]})",
    )
