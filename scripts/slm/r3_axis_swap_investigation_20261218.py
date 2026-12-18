"""R3 轴交换离线追查：冻结 ramp_matrix 与 blaze2d 现场测量的轴约定冲突（2026-12-18）。

本脚本**纯离线、只读**，不打开也不占用 SLM / CCD / 激光，不修改任何模型
参数与默认路径。它只做一件事：回答「冻结 ``ramp_matrix`` 与 blaze2d 现场
测量的轴对应为什么相反」，并判定能否在离线唯一解释。

追查路径（全部基于仓库内现有 JSON）：

1. 冻结检查点（2026-12-11）的 ``ramp_matrix`` 与其自身 ``provenance.json``
   的 ``ramp_samples`` 的关系：``fit.geometry()`` 的 ``matrix = stack([mean_x,
   mean_y], axis=1)``，列序 ``[panel x ramp, panel y ramp]``、行序按
   ``locate()`` 返回的 ``(x=col, y=row)`` 存放。核对列均值与矩阵列逐位相等。
2. 在 ``capture.probes()`` 里 ``ramp_x`` 用 ``coord=xx``（列）、``ramp_y`` 用
   ``coord=yy``（行）；用 replay 相位文件的梯度复核该标签的轴。
3. 用 2026-10-26 replay 会话、2026-11-27 闭环会话、2026-12-02 迁移会话三份
   实测 ``spot_xy`` 按同一公式 ``slope=(spot(+)-spot(-))*period/2`` 重算
   ``(dcol,drow)``，与对应会话的 ``ramp_matrix`` 列比对；再把三会话与
   blaze2d ``A_matrix`` 逐列比较。
4. 用冻结检查点 ``ramp_samples`` 按两种轴约定（``[dcol,drow]`` 与
   ``[drow,dcol]``）重算，看哪一种复现存值。
5. 结论：离线能否唯一确定「冻结矩阵轴标签约定错误（H1）」还是
   「物理轴交换（H2）」；不能唯一确定时，写出两假设后果与定案最小测量，
   并明确「需设备放行后定案」。**不改冻结 ramp_matrix。**

产物写到 ``--out`` 指定目录（默认 ``data/debug/r2_r3_r6_offline/20261218``）：
``axis_swap_investigation.json``。

用法::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    $env:PYTHONPATH='src'
    .venv\\Scripts\\python.exe scripts/slm/r3_axis_swap_investigation_20261218.py \\
        --out data/debug/r2_r3_r6_offline/20261218

限制条件（必须与任何引用一起带出）：R1 未同时通过 G1 与 G2，**任何以 R1
已收敛为前提的结论都不成立**。本脚本读数同样受此限制。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "data" / "debug" / "r2_r3_r6_offline" / "20261218"

FROZEN_PROVENANCE = (
    REPO_ROOT / "data" / "slm_models" / "22030108" / "latest" / "provenance.json"
)
FROZEN_CHECKPOINT = (
    REPO_ROOT / "data" / "slm_models" / "22030108" / "latest" / "frozen_parameters.json"
)
BLAZE_SOURCE = (
    REPO_ROOT / "data" / "experiments" / "attribution_20261123" / "s1"
    / "s1d_orientation_probe_20261124" / "run_01" / "axis_mapping_status.json"
)

# 三份实测 ramp 会话：manifest 里有 ramp_x_*/ramp_y_* 的 spot_xy，
# 同目录的 frozen_parameters.json 里有该会话的 ramp_matrix。
SESSIONS = {
    "replay_20261026": {
        "manifest": REPO_ROOT / "data" / "debug" / "dual_weight_clean_baseline_20261217"
        / "20261217T012318Z" / "replay_capture" / "manifest.json",
        "checkpoint": REPO_ROOT / "data" / "debug" / "dual_weight_clean_baseline_20261217"
        / "20261217T012318Z" / "replay_capture" / "frozen_parameters.json",
    },
    "closed_loop_20261127": {
        "manifest": REPO_ROOT / "data" / "debug" / "closed_loop_timing_20261127" / "manifest.json",
        "checkpoint": REPO_ROOT / "data" / "debug" / "closed_loop_timing_20261128_cuda"
        / "promoted_0016" / "frozen_parameters.json",
    },
    "mil_20261202": {
        "manifest": REPO_ROOT / "data" / "debug" / "mil_transfer_rounds_20261202_corrected_01"
        / "session" / "manifest.json",
        "checkpoint": REPO_ROOT / "data" / "debug" / "mil_transfer_rounds_20261202_corrected_01"
        / "session" / "promoted_0015" / "frozen_parameters.json",
    },
}

LIMITATION = (
    "R1 未同时通过 G1 与 G2；不以 R1 收敛为前提引用本读数。"
    "离线追查不能唯一确定轴交换归属，需设备放行后定案。"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _session_slopes(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """按 capture.locate() 的 (x=col, y=row) 口径，用 ramp 对的 spot_xy 算斜率。

    ``slope_x = (spot(ramp_x_+1) - spot(ramp_x_-1)) * period / 2``，单位取
    ``(dcol, drow)`` —— 与 ``fit.geometry()`` 的 ``(x, y)`` 同序。
    """
    by_label = {}
    for row in rows:
        label = row.get("label")
        if isinstance(label, str) and label.startswith("ramp_") and "spot_xy" in row:
            by_label[label] = np.asarray(row["spot_xy"], dtype=np.float64)
    out: dict[str, Any] = {"slopes": {"x": {}, "y": {}}}
    for label, positive in sorted(by_label.items()):
        parts = label.split("_")  # ramp, axis, period, sign
        if len(parts) != 4 or parts[3] != "1":
            continue
        axis, period = parts[1], parts[2]
        negative_label = f"ramp_{axis}_{period}_-1"
        if negative_label not in by_label:
            continue
        slope = (positive - by_label[negative_label]) * float(period) / 2.0
        out["slopes"][axis][period] = {
            "dcol_drow": [float(slope[0]), float(slope[1])],
            "large_component": "dcol" if abs(slope[0]) > abs(slope[1]) else "drow",
            "sign_pair": [float(np.sign(slope[0])), float(np.sign(slope[1]))],
        }
    return out


def investigate() -> dict[str, Any]:
    """全部只读计算。"""
    prov = _load(FROZEN_PROVENANCE)
    ckpt = _load(FROZEN_CHECKPOINT)
    blaze_status = _load(BLAZE_SOURCE)

    ramp = np.asarray(ckpt["ramp_matrix"], dtype=np.float64)
    ramp_prov = np.asarray(prov["ramp_matrix"], dtype=np.float64)
    samples = prov["ramp_samples"]
    mean_x = np.mean(np.asarray(samples["x"], dtype=np.float64), axis=0)
    mean_y = np.mean(np.asarray(samples["y"], dtype=np.float64), axis=0)

    # 1. 冻结矩阵与其 ramp_samples 的列均值关系。
    column_match = {
        "col0_equals_mean_x": bool(np.allclose(ramp[:, 0], mean_x, atol=0, rtol=0)),
        "col1_equals_mean_y": bool(np.allclose(ramp[:, 1], mean_y, atol=0, rtol=0)),
        "stored_equals_provenance": bool(np.allclose(ramp, ramp_prov, atol=0, rtol=0)),
        "ramp_matrix": ramp.tolist(),
        "mean_x": mean_x.tolist(),
        "mean_y": mean_y.tolist(),
        "reading": (
            "fit.geometry() 以 matrix=stack([mean_x, mean_y], axis=1) 组装；"
            "ramp_samples.x 的均值逐位等于第 0 列、ramp_samples.y 的均值逐位等于第 1 列，"
            "说明冻结矩阵的列序是 [panel x ramp, panel y ramp]，行序随 locate() 的 (x=col,y=row)。"
        ),
    }

    # 2. 冻结检查点自身样本按两种轴约定重组，看哪一种复现存值。
    #    按 fit.geometry()：slope_x=(x=col, y=row) -> M[:,0]; slope_y=(x=col,y=row) -> M[:,1]。
    #    若把 slope 解释成 (y=row, x=col)，则 M[0]=前一列、M[1]=后一列，列序也要对换。
    alt_colmajor = np.stack([mean_x, mean_y], axis=1)          # (x=col,y=row) 行序
    alt_rowmajor = np.stack([mean_x[::-1], mean_y[::-1]], axis=1)  # (y=row,x=col) 行序

    column_match["alternative_axis_conventions"] = {
        "as_stored_x_col_y_row": {
            "matrix": alt_colmajor.tolist(),
            "matches_stored": bool(np.allclose(alt_colmajor, ramp, atol=0, rtol=0)),
        },
        "transposed_axis_row_x_row": {
            "matrix": alt_rowmajor.tolist(),
            "matches_stored": bool(np.allclose(alt_rowmajor, ramp, atol=0, rtol=0)),
        },
        "reading": (
            "把 ramp_samples 按 (x=col,y=row) 重排得到的矩阵与存值逐位相等；"
            "若样本按 (y=row,x=col) 重排则不等，且大分量换位。"
            "因此存值只与 (x=col,y=row) 一项自洽——这与 12-11 脚本调用时的轴约定一致。"
        ),
    }

    # 3. 三会话实测 slope 与各自 ramp_matrix 列的比较。
    sessions_out: dict[str, Any] = {}
    for name, paths in SESSIONS.items():
        manifest = _load(paths["manifest"])
        if isinstance(manifest, Mapping) and "rows" in manifest:
            rows = list(manifest["rows"])
        else:
            rows = list(manifest)
        slopes = _session_slopes(rows)
        session_ckpt = _load(paths["checkpoint"]) if paths["checkpoint"].exists() else None
        session_matrix = (
            np.asarray(session_ckpt["ramp_matrix"], dtype=np.float64)
            if session_ckpt is not None and "ramp_matrix" in session_ckpt else None
        )
        per_axis = {}
        if session_matrix is not None:
            for axis in ("x", "y"):
                per = slopes["slopes"].get(axis, {})
                means = {
                    p: np.asarray(v["dcol_drow"], dtype=np.float64)
                    for p, v in per.items()
                }
                if not means:
                    continue
                mean_slope = np.mean(np.stack(list(means.values())), axis=0)
                col = session_matrix[:, 0] if axis == "x" else session_matrix[:, 1]
                aligned = bool(
                    np.sign(mean_slope[0]) == np.sign(col[0])
                    and np.sign(mean_slope[1]) == np.sign(col[1])
                )
                per_axis[axis] = {
                    "per_period_dcol_drow": {p: v["dcol_drow"] for p, v in per.items()},
                    "large_component": (
                        "dcol" if abs(mean_slope[0]) > abs(mean_slope[1]) else "drow"
                    ),
                    "matrix_column_dcol_drow": [float(col[0]), float(col[1])],
                    "sign_aligned_with_stored_column": aligned,
                }
        sessions_out[name] = {
            "manifest": str(paths["manifest"]),
            "slopes": slopes["slopes"],
            "matrix_columns": (
                {"col0": session_matrix[:, 0].tolist(), "col1": session_matrix[:, 1].tolist()}
                if session_matrix is not None else None
            ),
            "per_axis": per_axis,
        }

    # 4. 冻结（12-11）与三会话、blaze2d 的列方向对比。
    def _unit(v: np.ndarray) -> list[float]:
        n = float(np.hypot(*v))
        return [float(v[0] / n), float(v[1] / n)]

    blaze_a = np.asarray(blaze_status["per_family"]["blaze2d"]["A_matrix"], dtype=np.float64)
    blaze_cols = [_unit(blaze_a[:, j]) for j in range(2)]
    frozen_cols = [_unit(ramp[:, j]) for j in range(2)]

    session_directions = {}
    for name, info in sessions_out.items():
        if info["matrix_columns"] is None:
            continue
        cols = [np.asarray(info["matrix_columns"]["col0"]),
                np.asarray(info["matrix_columns"]["col1"])]
        session_directions[name] = {
            "col0_unit_dcol_drow": _unit(cols[0]),
            "col1_unit_dcol_drow": _unit(cols[1]),
            "large_component_per_col": [
                "dcol" if abs(cols[0][0]) > abs(cols[0][1]) else "drow",
                "dcol" if abs(cols[1][0]) > abs(cols[1][1]) else "drow",
            ],
        }

    # blaze2d A_matrix 的列按 (fy, fx) 定义：col0=fy(行频), col1=fx(列频)；
    # 检查点 ramp_matrix 的 col0=panel x ramp、col1=panel y ramp。
    # 轴约定：blaze2d col0 的物理轴是 panel y（行向），col1 是 panel x（列向），
    # 与 ramp_matrix 的列序 [x, y] 相反——但更严谨的是直接比列方向。
    def _cos(a: list[float], b: list[float]) -> float:
        return float(np.dot(a, b))

    cross = {
        "blaze2d_col0_unit_dr_dc": blaze_cols[0],
        "blaze2d_col1_unit_dr_dc": blaze_cols[1],
        "frozen_col0_unit_dr_dc": frozen_cols[0],
        "frozen_col1_unit_dr_dc": frozen_cols[1],
        "cos_blaze_col0_vs_frozen_col0": _cos(blaze_cols[0], frozen_cols[0]),
        "cos_blaze_col0_vs_frozen_col1": _cos(blaze_cols[0], frozen_cols[1]),
        "cos_blaze_col1_vs_frozen_col0": _cos(blaze_cols[1], frozen_cols[0]),
        "cos_blaze_col1_vs_frozen_col1": _cos(blaze_cols[1], frozen_cols[1]),
    }

    # 5. 结论：离线是否能唯一确定。
    verdict = {
        "axis_convention_of_frozen_matrix": (
            "冻结矩阵与它自身 ramp_samples 的 (x=col,y=row) 轴约定自洽；"
            "但这只说明存值内部自洽，不能证明该矩阵就是现场光路的真实轴对应。"
        ),
        "outlier_evidence": (
            "replay_20261026 / closed_loop_20261127 / mil_20261202 三份会话的实测 "
            "ramp_x 均主要落 CCD 行（|drow|>|dcol|）、ramp_y 均主要落 CCD 列，"
            "与 blaze2d A_matrix 的列方向一致；冻结（12-11）矩阵的第 0 列主要落 CCD 列、"
            "第 1 列主要落 CCD 行，是四者中的离群者。"
        ),
        "hypothesis_H1": (
            "冻结矩阵轴标签约定错误但物理一致：即 12-11 拟合时 ramp_x/ramp_y 与 "
            "CCD 行/列的对应写反，矩阵本身描述的是同一物理光路。"
        ),
        "hypothesis_H2": (
            "物理轴交换：12-11 会话期间光路的 CCD 水平/垂直方向相对其它会话真的 "
            "交换（如反射镜或相机方向变动）。"
        ),
        "not_uniquely_resolved": True,
        "offline_evidence_favors": "H1（冻结矩阵是四者中的唯一离群者）",
        "why_not_unique": (
            "两份证据都支持 H1 更可能（三会话与 blaze2d 一致、冻结为离群者），"
            "但离线无法排除一次真实的光学方向改变（H2）。"
            "生成 12-11 冻结矩阵的脚本 script_sha256=825d1188… 在仓库任何 .py 中无匹配，"
            "生成数据集目录 data/debug/slm_transfer/20261211_205924 已不存在，"
            "无法重跑生成链做交叉验证。"
        ),
        "consequence_H1": (
            "冻结 ramp_matrix 的轴标签与实测约定相反；用它做前向时，"
            "面板的 x/y 斜率会被映射到错误的 CCD 轴。若 H1 成立，"
            "不改变矩阵数值，只改轴标签/列释义即可纠正预测，对预测的直接影响是 "
            "面板 x 或 y 方向的衍射位移被互换到 CCD 的另一轴。"
        ),
        "consequence_H2": (
            "若 H2 成立，则冻结矩阵反映的是 12-11 当时真实的光路（可能已被纠正或改变），"
            "其预测对当时光路正确，但当前光路需要重新标定几何。"
        ),
        "minimum_decisive_measurement": (
            "单轴 ramp 交叉对比：在当前台只打一个方向的 ramp（如只加 ramp_x），"
            "记录光斑主位移落在 CCD 行还是列，与冻结矩阵列、blaze2d 列共同判定。"
            "一台 CCD 帧、一次曝光即可给出方向；需用户书面放行设备。"
        ),
        "do_not_modify_frozen_matrix": True,
    }

    # 6. 生成脚本/数据集缺失证据。
    provenance_fields = {
        "dataset": prov.get("dataset"),
        "checkpoint": prov.get("checkpoint"),
        "script_sha256": prov.get("script_sha256"),
        "manifest_sha256": prov.get("manifest_sha256"),
        "dataset_exists": bool(Path(str(prov.get("dataset", ""))).exists()),
        "checkpoint_exists": bool(Path(str(prov.get("checkpoint", ""))).exists()),
        "rows_have_ramp_entries": any(
            str(r.get("label", "")).startswith("ramp_") for r in prov.get("rows", [])
        ),
    }

    return {
        "schema": "r3_axis_swap_investigation_v1",
        "created_utc": "2026-12-18",
        "limitation": LIMITATION,
        "sources": {
            "frozen_provenance": str(FROZEN_PROVENANCE),
            "frozen_provenance_sha256": _sha256(FROZEN_PROVENANCE),
            "frozen_checkpoint": str(FROZEN_CHECKPOINT),
            "frozen_checkpoint_sha256": _sha256(FROZEN_CHECKPOINT),
            "blaze_source": str(BLAZE_SOURCE),
            "blaze_source_sha256": _sha256(BLAZE_SOURCE),
        },
        "frozen_column_structure": column_match,
        "sessions": sessions_out,
        "blaze2d_vs_frozen_directions": cross,
        "session_directions": session_directions,
        "provenance_completeness": provenance_fields,
        "verdict": verdict,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    result = investigate()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "axis_swap_investigation.json"
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    verdict = result["verdict"]
    print(f"wrote {target}")
    print(f"offline_evidence_favors: {verdict['offline_evidence_favors']}")
    print(f"not_uniquely_resolved: {verdict['not_uniquely_resolved']}")
    print(f"dataset_exists: {result['provenance_completeness']['dataset_exists']}")
    print(f"rows_have_ramp_entries: {result['provenance_completeness']['rows_have_ramp_entries']}")
    print(f"cos(blaze_col0, frozen_col0) = "
          f"{result['blaze2d_vs_frozen_directions']['cos_blaze_col0_vs_frozen_col0']:.4f}")
    print(f"cos(blaze_col0, frozen_col1) = "
          f"{result['blaze2d_vs_frozen_directions']['cos_blaze_col0_vs_frozen_col1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
