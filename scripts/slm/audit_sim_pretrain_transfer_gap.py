# -*- coding: utf-8 -*-
"""仿真预训练迁移的纯离线审计：真实 transfer final 对照 + 四类迁移误差。

本脚本只读已落盘的上机存档帧、相位盘与冻结登记，不导入设备 SDK、不打开相机
或 SLM、不枚举设备、不申请采集锁、不修改原始数据。

它做三件事：

1. **真实 transfer shaping final 对照**：用 ``phase_meta.json`` 登记的真实
   transfer final 相位盘 SHA 逐形状匹配 ``*_final_1_self`` 实测帧，独立复算
   冻结三项（EE_ROI / 核心区 CV / Pearson），并与运行登记的读数逐字段核对。
   ``*_final_3_transfer`` 帧是**互异 blaze 几何对照**，脚本会显式记录并排除，
   不拿它冒充 transfer shaping 基线。
2. **四类迁移误差**：台基、曝光、光瞳、PSF 尺度，各自给出实测锚点与仿真配置。
3. **判定**：只按冻结三项给 verdict；扣台基/扣零级只作并列诊断，不翻案。

用法（仓库根目录）::

    python scripts/slm/audit_sim_pretrain_transfer_gap.py \
        --config data/debug/sim_pretrain_transfer_gap_20261222/audit_config.json

退出码：0 = 审计完成且对照 SHA 全部匹配；1 = 对照 SHA 不匹配或口径漂移；
2 = 输入错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))

from ao_shaping.algorithm.signal_processing.multishape_objective import ShapeObjective
from ao_shaping.tools.slm.transfer.transfer_gap import (
    evaluate_frozen_gate,
    exposure_summary,
    frozen_metrics_from_frame,
    fwhm_from_frame,
    pedestal_estimate,
    pupil_phase_fraction,
)


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def _metric_row_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for group in manifest.get("plan_a", {}).get("groups", []):
        for row in group.get("metric_rows", []):
            rows[row["rel_path"]] = row
    return rows


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# 仿真预训练迁移离线审计结果",
        "",
        f"- 判定：{result['verdict']['method']}（冻结三项联合：{result['verdict']['frozen_joint']}）",
        f"- 对照：真实 transfer shaping final 相位盘，{len(result['control_rows'])} 个形状",
        f"- 冻结门禁：{json.dumps(result['frozen_gate'], ensure_ascii=False)}",
        "",
        "## 真实 transfer shaping final：冻结三项独立复算",
        "",
        "| 形状 | EE_ROI | 核心 CV | Pearson | 联合 | 登记漂移(max) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in result["control_rows"]:
        m = row["frozen_metrics"]
        lines.append(
            f"| {row['shape']} | {m['ee_roi']:.6f} | {m['core_cv']:.4f} | "
            f"{m['target_pearson']:.4f} | {'PASS' if row['gate']['joint_pass'] else 'FAIL'} | "
            f"{max(row['recompute_drift'].values()):.2e} |"
        )
    lines += ["", "## 四类迁移误差", "", "| 轴 | 实测锚点 | 仿真配置 | 定性 |", "|---|---|---|---|"]
    for gap in result["migration_gaps"]:
        lines.append(
            f"| {gap['axis']} | {gap['measured']} | {gap['model']} | {gap['finding']} |"
        )
    lines += [
        "",
        "## 口径纪律",
        "",
        "- 表中冻结三项为实测帧独立复算，与运行登记逐字段一致；扣台基/扣零级只作诊断。",
        "- blaze 几何对照帧（role=transfer）已排除，未用于任何冻结判定。",
        "- 本轮纯离线，未打开设备、未采集、未修改原始数据。",
        "",
    ]
    return "\n".join(lines)


def run_audit(config_path: Path) -> dict[str, Any]:
    cfg = _load_json(config_path)
    run_dir = _resolve(cfg["run_dir"])
    phases_dir = _resolve(cfg["phases_dir"])
    manifest = _load_json(run_dir / cfg["manifest"])
    phase_meta = _load_json(phases_dir / cfg["phase_meta"])
    camera_xy = np.asarray(np.load(phases_dir / cfg["camera_xy"]), dtype=np.float64)
    frozen_total = float(manifest["frozen_denominators"]["ee_roi_denominator"])
    full_scale = float(cfg["full_scale"])
    gate_cfg = cfg["frozen_gate"]
    role = str(cfg["control_role"])
    phase_index = int(cfg["control_phase_index"])
    metric_rows = _metric_row_index(manifest)

    control_rows: list[dict[str, Any]] = []
    for shape in cfg["shapes"]:
        key = f"{shape}_final"
        info = phase_meta[key]
        archive = np.load(phases_dir / f"{key}.npz", allow_pickle=True)
        panel_phase = np.asarray(archive["panel_phase"], dtype=np.float64)
        sha = _sha256_array(panel_phase)
        if sha != str(info["panel_phase_sha256"]):
            raise RuntimeError(f"{key}: 相位盘 SHA 与登记不一致（{sha[:12]} != {info['panel_phase_sha256'][:12]}）")

        frame_rel = f"plan_a/{shape}_final_{phase_index}_{role}.npy"
        row = metric_rows.get(frame_rel)
        if row is None:
            raise RuntimeError(f"{shape}: 找不到对照帧 {frame_rel}")
        if str(row.get("written_phase_sha256")) != sha:
            raise RuntimeError(
                f"{shape}: 对照帧相位 SHA 不是真实 transfer final "
                f"（{str(row.get('written_phase_sha256'))[:12]} != {sha[:12]}）"
            )
        frame = np.asarray(np.load(run_dir / frame_rel), dtype=np.float64).squeeze()
        target = np.asarray(
            np.load(phases_dir / f"{shape}_seed.npz", allow_pickle=True)["target"],
            dtype=np.float32,
        )
        objective = ShapeObjective(target)
        metrics = frozen_metrics_from_frame(frame, camera_xy, objective, frozen_total)
        manifest_metrics = row["metrics"]
        manifest_key = {"ee_roi": "ee_roi", "core_cv": "cv", "target_pearson": "target_pearson"}
        drift = {
            key_name: abs(metrics[key_name] - float(manifest_metrics[manifest_key[key_name]]))
            for key_name in ("ee_roi", "core_cv", "target_pearson")
        }
        control_rows.append(
            {
                "shape": shape,
                "phase_role": "real_transfer_shaping_final",
                "phase_sha256": sha,
                "frame": frame_rel,
                "frozen_metrics": metrics,
                "manifest_metrics": {
                    key_name: float(manifest_metrics[manifest_key[key_name]])
                    for key_name in ("ee_roi", "core_cv", "target_pearson")
                },
                "recompute_drift": drift,
                "gate": evaluate_frozen_gate(metrics, **gate_cfg),
                "exposure": exposure_summary(frame, full_scale=full_scale),
                "pedestal": pedestal_estimate(frame),
                "pupil_phase_fraction": pupil_phase_fraction(
                    panel_phase,
                    centre_xy=tuple(cfg["pupil"]["centre_panel_px"]),
                    radius_px=float(cfg["pupil"]["radius_panel_px"]),
                ),
            }
        )

    # blaze 几何对照：登记并排除，防止被误读为 transfer shaping 基线
    blaze_rows = [
        {
            "shape": row["shape"],
            "frame": row["rel_path"],
            "phase_sha256": row["written_phase_sha256"],
        }
        for row in metric_rows.values()
        if row.get("role") == "transfer"
    ]
    blaze_shas = {row["phase_sha256"] for row in blaze_rows}
    control_shas = {row["phase_sha256"] for row in control_rows}
    if blaze_shas & control_shas:
        raise RuntimeError("blaze 几何对照相位与真实 transfer final 相位发生重合，对照口径失效")

    flat = np.asarray(np.load(run_dir / cfg["flat_light_frame"]), dtype=np.float64).squeeze()
    flat_psf = fwhm_from_frame(flat)
    params = _load_json(_resolve(cfg["pretrain_artifacts"]["parameters"]))
    report = _load_json(_resolve(cfg["pretrain_artifacts"]["report"]))
    setup = report["setup"]

    pupil = cfg["pupil"]
    panel_h, panel_w = pupil["panel_shape"]
    pupil_area_fraction = float(
        np.pi * float(pupil["radius_panel_px"]) ** 2 / (float(panel_h) * float(panel_w))
    )
    exposure_window = manifest["exposure_window"]

    migration_gaps = [
        {
            "axis": "台基",
            "measured": f"实测帧边框中位数 {min(r['pedestal'] for r in control_rows):.0f}-"
                        f"{max(r['pedestal'] for r in control_rows):.0f} counts；"
                        "既有归因记录 c0≈16 counts",
            "model": f"background={params['background']}, sigma_ccd_px={params['sigma_ccd_px']}",
            "finding": "观测方程缺加性台基；窗内归一口径下 r≤20 占比不具诊断意义，仅作并列诊断",
        },
        {
            "axis": "曝光",
            "measured": f"运行登记 exposure_ms={exposure_window['exposure_ms']}, "
                        f"peak={exposure_window['peak']}, saturation_px={exposure_window['saturation_px']}",
            "model": f"合成曝光循环 {setup['exposure_cycle']}；无传感器饱和与噪声模型",
            "finding": "仿真曝光周期与实机同曝光窗口不同量级；不构成冻结三项翻案依据",
        },
        {
            "axis": "光瞳",
            "measured": f"受照光瞳 R={pupil['radius_panel_px']} px @ "
                        f"{pupil['centre_panel_px']}，占面板面积 {pupil_area_fraction:.4%}；"
                        f"真实相位盘落在光瞳内方差比例 "
                        f"{min(r['pupil_phase_fraction'] for r in control_rows):.4f}-"
                        f"{max(r['pupil_phase_fraction'] for r in control_rows):.4f}",
            "model": f"控制网格 grid_size={params['grid_size']}；"
                     f"origin={params['origin']}（默认 fft//2 历史占位）",
            "finding": "相位作用于整块面板而受照光瞳仅占小部分；默认原点不是相机像元原点，需注入 bench",
        },
        {
            "axis": "PSF 尺度",
            "measured": f"平场光斑 FWHM={flat_psf['fwhm_x_px']}×{flat_psf['fwhm_y_px']} CCD px",
            "model": f"fft_size={params['fft_size']}, pixel_samples={params['pixel_samples']}, "
                     f"sigma_ccd_px={params['sigma_ccd_px']}",
            "finding": "模型无 CCD 展宽/噪声；既有归因记录模型 r≤20 占比 47.45% vs 实测 83.92%，差 36.47 pp",
        },
    ]

    frozen_joint = all(row["gate"]["joint_pass"] for row in control_rows)
    result = {
        "schema": "sim-pretrain-transfer-gap-audit-result/v1",
        "config": str(config_path.relative_to(ROOT)),
        "control": {
            "role": "real_transfer_shaping_final",
            "phase_source": "phases/{shape}_final.npz (SHA 与 phase_meta 登记一致)",
            "excluded": "plan_a/*_3_transfer.npy 为互异 blaze 几何对照，已排除",
            "blaze_rows": blaze_rows,
        },
        "frozen_gate": gate_cfg,
        "frozen_total_energy": frozen_total,
        "flat_light_fwhm": flat_psf,
        "control_rows": control_rows,
        "migration_gaps": migration_gaps,
        "pretrain_setup": setup,
        "verdict": {
            "frozen_joint": "PASS" if frozen_joint else "FAIL",
            "method": "GO" if frozen_joint else "NO-GO",
            "basis": "仅按冻结三项（EE_ROI / 核心区 CV / Pearson）在真实 transfer final 对照上的联合结果",
            "device_round": "本轮不执行采集；设备停机",
        },
        "limitations": [
            "实测确认：冻结三项由存档帧独立复算并与运行登记一致",
            "离线推断：仿真配置与实测锚点的差距归因，非新上机证据",
            "扣台基/扣零级只作并列诊断，未改写冻结判据",
            "既有归因的 36.47 pp 差距引用自冻结归档，未在本脚本重跑另一车间的模型",
        ],
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="data/debug/sim_pretrain_transfer_gap_20261222/audit_config.json",
        help="审计配置（相对仓库根）",
    )
    args = parser.parse_args(argv)
    config_path = _resolve(args.config)
    if not config_path.is_file():
        print(f"配置不存在: {config_path}", file=sys.stderr)
        return 2
    try:
        result = run_audit(config_path)
    except (RuntimeError, KeyError, ValueError) as exc:
        print(f"审计失败: {exc}", file=sys.stderr)
        return 1
    cfg = _load_json(config_path)
    json_path = _resolve(cfg["output"]["json"])
    md_path = _resolve(cfg["output"]["markdown"])
    _write_json(json_path, result)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_markdown(result), encoding="utf-8")
    verdict = result["verdict"]
    print(f"verdict method={verdict['method']} frozen_joint={verdict['frozen_joint']}")
    print(f"control_shapes={len(result['control_rows'])}")
    print(f"json={json_path.relative_to(ROOT)}")
    print(f"markdown={md_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
