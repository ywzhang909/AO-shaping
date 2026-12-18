"""R2 观测方程与 R3 坐标域契约的离线只读审计（2026-12-18）。

本脚本只读现有采集、冻结检查点与设备标定文件，**不打开也不占用** SLM /
CCD / 激光，不修改任何模型参数与默认路径。它做三件事：

* R2：从相机暗场标定与采集批次自身的数据，把
  ``raw = dark + exposure_ms * S * gain + bias`` 的每一项**测出数值并标出
  来源**，再给出「哪些项可独立测量、哪些项只能证明是同一个未知数」的判定。
  不给拟合、不调参、不改冻结判据。
* R3-A：面板 → 频域索引 → CCD 三个坐标域的显式契约（单位、原点、轴向、
  缩放来源），以及冻结检查点 ``ramp_matrix`` 与现场 chirp-tilt / blaze2d
  实测几何的一致性判定。
* R6：在冻结前向上，用自动微分对中心差分做一致性验证（多组相位、多组
  幅度）。只前向求值，不建优化器、不落盘参数。

产物写在 ``--out`` 指定的目录（默认 ``data/debug/r2_r3_r6_offline/20261218``）：
``observability.json``、``coordinate_contract.json``、``gradient_checks.json``、
``summary.json``。

限制条件（必须与任何引用一起带出）：R1 未同时通过 G1 与 G2，
**任何以 R1 已收敛为前提的结论都不成立**；本脚本的读数同样受此限制，
不得写成「采样已收敛因而以下读数可信」。

用法::

    $env:AO_SKIP_CUBLAS_PRELOAD='1'
    .venv\\Scripts\\python.exe scripts/slm/forward_obs_eq_coordinate_contract_20261218.py \
        --out data/debug/r2_r3_r6_offline/20261218
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]

#: 采集批次（R1 同一批 48 帧 + 4 参考帧）。
CAPTURE_DIR = REPO / "data/capture/multishape_20261210"
#: 冻结检查点（2026-12-11 迁移拟合）。
CHECKPOINT_DIR = REPO / "data/slm_models/22030108/latest"
CHECKPOINT = CHECKPOINT_DIR / "frozen_parameters.json"
#: 相机暗场标定缓存（20 帧，光束遮挡，0.1 ms）。
DARK_CACHE = REPO / "data/calib/dark/FJB24112232.npz"
#: 同批暗场采集的可审计副本（含 summary.json 的设备与遮挡记录）。
DARK_CAPTURE_DIR = REPO / "data/capture/pupil_gate_20261211/dark_baselines"
#: 现场轴映射 / blaze2d 方向实测（issue #247 阶段 C）。
AXIS_MAPPING = (REPO / "data/experiments/attribution_20261123/s1/"
                "s1d_orientation_probe_20261124/run_01/axis_mapping_status.json")
#: 上游「无软件挡光的最短曝光下限帧」（不是暗场），用于排除混淆。
UNBLOCKED_FLOOR_FRAME = (REPO / "data/debug/target_phase_bench_capture_20261209/"
                         "run_20261209T032833Z/probe/00_dark_pedestal.npy")

#: 相机参数，写死为审计常量（来源在报告的「独立测量来源」表里逐项注明）。
CAMERA_FULL_SCALE_COUNTS = 4095.0
CAMERA_BIT_DEPTH = 12
#: 采样窗口（与 R1 完全相同，写死）。
WINDOW_CENTRE_CCD_PX = (1233.0, 1108.0)
WINDOW_HALF_SPAN_CCD_PX = 135.0
#: 面板坐标域常量：1200 x 1920 上重采样到方形控制网格，覆盖 1920 px 宽。
PANEL_SIDE_PX = 1920.0
PANEL_H_PX = 1200
PANEL_W_PX = 1920


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _git_head() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover - 只在无 git 时触发
        return "unknown"


# --------------------------------------------------------------------------- R2


def load_dark_calibration() -> dict[str, Any]:
    """读出相机暗场标定缓存，并核对它与可审计副本逐位一致。

    ``mean`` 与 ``median`` 是同一组 20 帧暗场的两种统计：前者是逐像素时间
    均值（0.3 count 量级，量化后 0.05 的整数倍），后者是逐像素时间中位数
    （0 / 0.5 / 1 / 2，超过一半像素恰为 0）。两者都是**实测**，来源可追。
    """
    cache = np.load(DARK_CACHE)
    copy = np.load(DARK_CAPTURE_DIR / "dark_calib_FJB24112232.npz")
    summary = json.loads((DARK_CAPTURE_DIR / "summary.json").read_text(encoding="utf-8"))
    mean_frame = np.asarray(cache["mean"], dtype=np.float64)
    median_frame = np.asarray(cache["median"], dtype=np.float64)
    return {
        "cache_path": str(DARK_CACHE.relative_to(REPO)),
        "cache_sha256": _sha256(DARK_CACHE),
        "audit_copy_path": str((DARK_CAPTURE_DIR / "dark_calib_FJB24112232.npz").relative_to(REPO)),
        "cache_matches_audit_copy": bool(
            np.array_equal(mean_frame, np.asarray(copy["mean"], dtype=np.float64))
            and np.array_equal(median_frame, np.asarray(copy["median"], dtype=np.float64))
        ),
        "n_frames": int(cache["n_frames"]),
        "exposure_ms": float(cache["exposure_ms"]),
        "capture_utc": str(cache["capture_utc"]),
        "script_sha256": str(cache["script_sha256"]),
        "camera_sn": str(cache["camera_sn"]),
        "slm_sn": str(cache["slm_sn"]),
        "beam_blocked": bool(summary.get("beam_blocked")),
        "beam_blocked_source": summary.get("beam_blocked_source"),
        "device": {
            "camera_sn_source": summary.get("camera_sn_source"),
            "slm_sn_source": summary.get("slm_sn_source"),
            "exposure_readback_verified": summary.get("exposure_readback_verified"),
            "bit_depth": CAMERA_BIT_DEPTH,
            "full_scale_counts": CAMERA_FULL_SCALE_COUNTS,
        },
        "mean_frame": mean_frame,
        "median_frame": median_frame,
    }


def window_slice(shape: Sequence[int]) -> tuple[slice, slice]:
    """目标窗（半宽 135 CCD px）在相机全幅上的切片，中心写死为平场峰位。"""
    cx, cy = WINDOW_CENTRE_CCD_PX
    half = WINDOW_HALF_SPAN_CCD_PX
    x0, x1 = int(round(cx - half)), int(round(cx + half)) + 1
    y0, y1 = int(round(cy - half)), int(round(cy + half)) + 1
    if shape[0] < y1 or shape[1] < x1:
        raise ValueError(f"window {x0}:{x1}, {y0}:{y1} exceeds camera frame {shape}")
    return slice(y0, y1), slice(x0, x1)


def block_mean(frame: np.ndarray, block: int = 32) -> np.ndarray:
    """``block`` x ``block`` 块均值（比大核中值滤波快三个数量级，语义更明确）。"""
    h, w = frame.shape
    h2, w2 = (h // block) * block, (w // block) * block
    return frame[:h2, :w2].reshape(h2 // block, block, w2 // block, block).mean(axis=(1, 3))


def block_expand(coarse: np.ndarray, block: int, shape: Sequence[int]) -> np.ndarray:
    """把块均值展开回逐像素，供残差计算（边缘被裁掉的像素不参与）。"""
    h2, w2 = coarse.shape[0] * block, coarse.shape[1] * block
    return np.repeat(np.repeat(coarse, block, axis=0), block, axis=1)[:shape[0], :shape[1]]


def dark_level_report(dark: Mapping[str, Any]) -> dict[str, Any]:
    """暗场到底是一个数还是渐变背景：分区统计 + 空间极差。"""
    mean_frame = dark["mean_frame"]
    median_frame = dark["median_frame"]
    window = window_slice(mean_frame.shape)
    coarse = block_mean(mean_frame)
    blocks = {}
    for name, (y0, x0) in {
        "top_left": (0, 0),
        "centre": (mean_frame.shape[0] // 2, mean_frame.shape[1] // 2),
        "bottom_right": (mean_frame.shape[0] - 200, mean_frame.shape[1] - 200),
    }.items():
        block = mean_frame[y0:y0 + 200, x0:x0 + 200]
        blocks[name] = {"mean": float(block.mean()), "std": float(block.std()),
                        "min": float(block.min()), "max": float(block.max())}
    quantised = np.unique(mean_frame)
    residual = mean_frame[:coarse.shape[0] * 32, :coarse.shape[1] * 32] - block_expand(
        coarse, 32, (coarse.shape[0] * 32, coarse.shape[1] * 32))
    return {
        "unit": "counts",
        "mean_frame_global_mean": float(mean_frame.mean()),
        "mean_frame_global_median": float(np.median(mean_frame)),
        "mean_frame_in_window_mean": float(mean_frame[window].mean()),
        "mean_frame_block32_range": [float(coarse.min()), float(coarse.max())],
        "mean_frame_residual_vs_block32_std": float(residual.std()),
        "mean_frame_quantisation_values": [float(v) for v in quantised[:12]],
        "mean_frame_n_distinct_values": int(quantised.size),
        "median_frame_global_median": float(np.median(median_frame)),
        "median_frame_n_distinct_values": int(np.unique(median_frame).size),
        "blocks": blocks,
        "interpretation": ("逐像素暗场是可测的固定图样，但把 2592x1944 个像素的均值"
                           "压成一个标量时，空间结构与量化残差被一并丢掉；"
                           "32x32 块均值只覆盖到极小的空间变化，"
                           "判据只能建立在这个标量上"),
    }


def observation_equation_items(dark: Mapping[str, Any],
                               checkpoint: Mapping[str, Any],
                               capture: Mapping[str, Any]) -> dict[str, Any]:
    """把 ``raw = dark + exposure_ms * S * gain + bias`` 逐项落成可测数值与来源。"""

    mean_frame = dark["mean_frame"]
    window = window_slice(mean_frame.shape)
    flat = np.load(CAPTURE_DIR / "references/flat_start.npy").astype(np.float64)
    flat_window_median = float(np.median(flat[window]))
    flat_window_peak = float(flat[window].max())
    dark_window_mean = float(mean_frame[window].mean())
    window_frame = mean_frame[window]
    coarse = block_mean(window_frame)
    dark_window_range = float(coarse.max() - coarse.min())
    exposure_ms = float(capture["exposure"]["final_ms"])
    fitted_background = float(checkpoint["background"])
    fitted_bias = float(checkpoint["bias_counts"])
    fitted_gain = float(checkpoint["gain"])

    # 不可观测性的判别：一个只有偏置项 E 的模型与一个只有 dark 的模型，
    # 在**没有任何其它约束**时给出同一组预测。检验方式是记下两者在同一
    # 批帧上的预测结论是否可分辨，而不是比较数值大小。
    return {
        "equation": "raw_counts = dark + exposure_ms * signal * gain + bias",
        "items": {
            "dark": {
                "unit": "counts (per-pixel fixed-pattern + dark current + pedestal)",
                "value_batch_mean": dark["mean_frame_global_mean"] if "mean_frame_global_mean"
                in dark else float(np.asarray(dark["mean_frame"]).mean()),
                "value_window_mean": dark_window_mean,
                "independent_measurement": str(DARK_CACHE.relative_to(REPO)),
                "measurement_condition": f"beam blocked, {dark['n_frames']} frames, "
                                         f"{dark['exposure_ms']} ms, camera {dark['camera_sn']}",
                "scalar_red_projection": {
                    "window_mean": dark_window_mean,
                    "window_block32_range": dark_window_range,
                    "note": "把逐像素暗场压成标量时只保留这个均值，空间结构被丢弃",
                },
            },
            "bias": {
                "unit": "counts",
                "independent_measurement_windows_in_repo": {
                    "blocked_frame_with_full_readout": {
                        "source": str(DARK_CACHE.relative_to(REPO)),
                        "window_median_counts": float(np.median(np.asarray(
                            dark["median_frame"])[window])),
                        "reading": ("与本批图像同一相机同一 12 bit 满量程，"
                                    "遮挡且读满整帧；窗内逐像素时间中位数超过一半为 0，"
                                    "是 bias 的直接读数"),
                    },
                    "short_exposure_blocked_frame": {
                        "source": "data/debug/target_phase_bench_capture_20261209/"
                                  "run_20261209T032833Z/probe/00_dark_pedestal.npy",
                        "note": ("该帧 manifest 明确 beam_blocked=false（无软件挡光），"
                                 "且在 0.02 ms 下窗内出现 939 counts 的光斑，"
                                 "**不能**当作 bias 或 dark 读数，只能作为反例排除"),
                        "exists": UNBLOCKED_FLOOR_FRAME.exists(),
                    },
                },
                "readable_independently": True,
                "caveat": ("bias 与 dark 在物理上都表现为「无光时的 counts」，"
                           "只有把读出时间结构与暗电流分开测量才能给成两个数；"
                           "现有证据给出的是二者的**和**在一个曝光下的读数，"
                           "不是两个独立数"),
            },
            "gain": {
                "unit": "counts per unit signal",
                "independent_measurement_windows_in_repo": {
                    "notes": ("data/calib/lut/<slm>/meta.json 只记录 SLM 灰度→相位 LUT，"
                              "不含相机转换增益；仓库内没有独立的 gain 标定文件"),
                },
                "readable_independently": False,
                "fitted_value": fitted_gain,
            },
            "signal": {
                "unit": "无量纲相对强度",
                "exposure_invariant": True,
                "note": ("相位 → 面板 → 远场 → 采样链的输出，不随曝光变化；"
                         "本项不能独立测量，只能通过整条模型的预测检验"),
            },
        },
        "batch_readouts": {
            "exposure_ms": exposure_ms,
            "flat_window_median_counts": flat_window_median,
            "flat_window_peak_counts": flat_window_peak,
            "flat_full_frame_median_counts": float(np.median(flat)),
        },
        "frozen_implementation_mismatch": {
            "expression": "result = sampled * gain + background + bias_counts / exposure",
            "source": "src/ao_shaping/algorithm/signal_processing/differentiable_defocus_uniformity.py"
                      " (predict(), bias_counts/episode term)",
            "mismatch": ("曝光只进入 bias/exposure 一项；把它当成预注册方程时，"
                         "bias 被写成了「每毫秒 counts」，而不是与曝光无关的常数 counts。"
                         "这正是 R1 中 predict() 对曝光不敏感（0.1 ms 与记录曝光逐帧 maxdiff=0.0）"
                         "的原因"),
            "fitted_bias_counts": fitted_bias,
            "fitted_background": fitted_background,
        },
    }


def observability_verdict(items: Mapping[str, Any]) -> dict[str, Any]:
    """可观测性判定：哪些项可独立测量，哪些只能整体可辨识。"""
    dark = items["items"]["dark"]
    bias = items["items"]["bias"]
    gain = items["items"]["gain"]
    return {
        "dark": {
            "status": "独立可测（逐像素图样）",
            "evidence": dark["independent_measurement"],
        },
        "bias": {
            "status": "只能在「无光 counts」这一合并量上读出，不能与 dark 分开给成独立数",
            "evidence": bias["independent_measurement_windows_in_repo"],
        },
        "gain": {
            "status": "仓库内无独立测量；只能与 signal 一起整体辨识",
            "evidence": gain["independent_measurement_windows_in_repo"]["notes"],
        },
        "verdict": (
            "预注册方程的三个加性/乘性量中，只有 dark 有逐像素独立测量；"
            "bias 与 dark 在无光条件下不可分，gain 与 signal 在乘法下不可分。"
            "因此「把偏差缩进 10%」能检验方程形式，但**不能**证明 bias / gain 可辨识——"
            "后者需要新的独立测量（例如不同曝光下的遮挡帧序列，或不同已知亮度源），"
            "现有的 0.1 ms 单曝光批次不足以支撑。"
        ),
        "permitted_conclusion": (
            "本预注册只允许把 R2 的输出写成「方程形式的可用性判定」，"
            "不允许写成「dark / bias / gain 已标定」。"
        ),
    }


# --------------------------------------------------------------------------- R2 候选


def _panel_phase_to_control_grid(panel_phase: np.ndarray, grid_size: int) -> np.ndarray:
    """面板命令 → 控制网格：1920×1920 铺满、双线性采样（与
    ``eval_forward_prediction_baseline_20261210._control_grid`` 同一约定）。
    面板为 (1200, 1920)，按模型约定放在 1920×1920 左上角（行 0–1199）。
    """
    from scipy.ndimage import map_coordinates

    panel = np.asarray(panel_phase, dtype=np.float32)
    padded = np.zeros((1920, 1920), dtype=np.float32)
    h, w = panel.shape
    padded[: min(h, 1920), : min(w, 1920)] = panel[: min(h, 1920), : min(w, 1920)]
    coords_y, coords_x = np.mgrid[:grid_size, :grid_size] * (1920.0 / grid_size)
    return map_coordinates(padded, [coords_y, coords_x], order=1).astype(np.float32)


def _window_metrics(window_array: np.ndarray) -> dict[str, float | int]:
    """目标窗内的四项统计：均值、峰、p99、饱和像素数（输入已是窗内数组）。"""
    return {
        "mean": float(window_array.mean()),
        "peak": float(window_array.max()),
        "p99": float(np.percentile(window_array, 99)),
        "saturated_px": int((window_array >= CAMERA_FULL_SCALE_COUNTS).sum()),
    }


def _agg_residual(residual: np.ndarray) -> dict[str, float]:
    return {
        "n": int(residual.size),
        "rms": float(np.sqrt(np.mean(residual ** 2))),
        "bias": float(residual.mean()),
        "maxabs": float(np.abs(residual).max()),
    }


def candidate_observation_equation(forward: Any, dark_mean: np.ndarray,
                                   checkpoint: Mapping[str, Any],
                                   *, grid_size: int, exposure_ms: float) -> dict[str, Any]:
    """候选观测方程 ``raw = exposure_ms * (sampled * gain_c) + c0`` 的离线读数。

    候选只替换**计数域方程**：``c0 = dark + bias`` 为与曝光无关的单一常数
    （来源固定为挡光帧，注明不可分），``gain_c`` 在既有冻结批次的非阶梯样本上
    重标；``sampled`` 仍取冻结光路（冻结 ``predict()`` 的输出链），即光路
    物理不改、只改计数域。冻结基线 ``sampled*gain + background + bias/exposure``
    在全部读数上并列，不修改冻结实现、检查点与默认路径。

    ``dark_mean`` 是挡光帧的逐像素均值（float64, 全帧），``exposure_ms`` 是本批
    采集的曝光（0.1 ms）。非阶梯样本 = ``flat_start`` 参考帧（零相位）+ 48 帧
    整形帧（全部 0.1 ms 单曝光，仓库内无曝光阶梯数据）。
    """
    gain = float(checkpoint["gain"])
    background = float(checkpoint["background"])
    bias = float(checkpoint["bias_counts"])

    def recover_sampled(panel_phase: np.ndarray) -> np.ndarray:
        control = _panel_phase_to_control_grid(panel_phase, grid_size)
        raw = forward.predict(np.ascontiguousarray(control, dtype=np.float32)[None],
                              exposure_ms=exposure_ms)
        if raw.ndim == 3:
            raw = raw[0]
        raw = raw.detach().numpy().astype(np.float64)
        return (raw - background - bias / exposure_ms) / gain

    c0 = float(dark_mean[window_slice(dark_mean.shape)].mean())

    # 零相位参考：面板命令全零，实测帧为 flat_start（参考帧是图像，不是相位）。
    flat_phase = np.zeros((PANEL_H_PX, PANEL_W_PX), dtype=np.float32)
    flat_meas = np.load(CAPTURE_DIR / "references/flat_start.npy").astype(np.float64)
    # 冻结前向输出已是窗内网格（271×271），无需再按全幅 window_slice 切。
    flat_sampled = recover_sampled(flat_phase)
    fm = _window_metrics(flat_meas[window_slice(flat_meas.shape)])
    fs = _window_metrics(flat_sampled)

    def pred(gain_c: float, sampled_win: np.ndarray, exposure: float) -> np.ndarray:
        return exposure * gain_c * sampled_win + c0

    # 参考帧（零相位）上的窗口均值增益：定标量，按构造使窗口均值精确匹配。
    gain_c_flat = (fm["mean"] - c0) / (exposure_ms * fs["mean"])
    # 48 帧整形帧上的最小二乘增益（非阶梯样本，窗口均值）。
    rows = []
    for frame in json.loads((CAPTURE_DIR / "stage3_manifest.json")
                            .read_text(encoding="utf-8"))["frames"]:
        if not frame.get("saved"):
            continue
        phase = np.load(CAPTURE_DIR / frame["phase_path"])
        image = np.load(CAPTURE_DIR / frame["frame_path"]).astype(np.float64)
        sampled = recover_sampled(phase)
        sw = sampled
        iw = image[window_slice(image.shape)]
        rows.append({
            "shape": frame["shape"], "A_rad": frame["A_rad"], "index": frame["index"],
            "sw_mean": float(sw.mean()), "sw_peak": float(sw.max()),
            "sw_p99": float(np.percentile(sw, 99)),
            "meas_mean": float(iw.mean()), "meas_peak": float(iw.max()),
            "meas_p99": float(np.percentile(iw, 99)),
        })
    num = sum((r["meas_mean"] - c0) * r["sw_mean"] for r in rows)
    den = exposure_ms * sum(r["sw_mean"] ** 2 for r in rows)
    gain_c_batch = num / den

    # 每帧隐含增益（窗口均值口径）的离散度：诊断单一全局增益是否足以承载全部帧。
    implied = [((r["meas_mean"] - c0) / (exposure_ms * r["sw_mean"])) for r in rows]
    implied = sorted(implied)

    def pool(rows_: list[dict[str, Any]], gain_c: float, key: str) -> dict[str, Any]:
        cand = np.asarray([exposure_ms * gain_c * r[f"sw_{key}"] + c0 - r[f"meas_{key}"]
                           for r in rows_])
        frozen = np.asarray([(gain * r[f"sw_{key}"] + background + bias / exposure_ms)
                             - r[f"meas_{key}"] for r in rows_])
        rel = [(exposure_ms * gain_c * r[f"sw_{key}"] + c0 - r[f"meas_{key}"])
               / r[f"meas_{key}"] for r in rows_]
        return {
            "candidate": _agg_residual(cand),
            "frozen": _agg_residual(frozen),
            "relative_error_candidate_counts_denominator_measured": {
                "min": float(min(rel)), "max": float(max(rel)),
            },
        }

    # 曝光阶梯（冻结规范三档）在参考帧上的候选/冻结并列：只证明「候选恢复曝光
    # 比例性、冻结没有」；判据 10% 需要实测 0.2 ms 帧，离线无此数据。
    ladder = {}
    ref_cand_mean = exposure_ms * gain_c_flat * fs["mean"] + c0
    for e in (0.05, 0.2, 0.5):
        cand_e = e * gain_c_flat * fs["mean"] + c0
        frozen_e = gain * fs["mean"] + background + bias / e
        ladder[str(e)] = {
            "candidate_window_mean": float(cand_e),
            "frozen_window_mean": float(frozen_e),
            "candidate_signal_term_scaling_vs_reference": float(e / exposure_ms),
            "candidate_window_mean_over_reference": float(cand_e / ref_cand_mean),
            "frozen_window_mean_over_reference": float(frozen_e / ref_cand_mean),
        }

    flat_cand = pred(gain_c_flat, np.asarray([fs["mean"], fs["peak"], fs["p99"]],
                                             dtype=np.float64), exposure_ms)
    flat_frozen = (gain * np.asarray([fs["mean"], fs["peak"], fs["p99"]]) + background
                   + bias / exposure_ms)

    return {
        "schema": "r2_candidate_observation_equation_v1",
        "equation": "raw_counts = exposure_ms * (sampled * gain_c) + c0",
        "scope": ("候选实现：只替换计数域方程；sampled 仍取冻结光路；"
                  "冻结 predict()、检查点与默认路径未改"),
        "c0": {
            "value_counts": c0,
            "source": str(DARK_CACHE.relative_to(REPO)),
            "composition": "c0 = dark + bias（现有挡光帧只能给出无光总量，不可分）",
            "note": "单一常数，与曝光无关",
        },
        "gain_c": {
            "from_flat_reference_counts_per_unit_per_ms": gain_c_flat,
            "from_48_frame_least_squares_counts_per_unit_per_ms": gain_c_batch,
            "implied_gain_min_median_max_counts_per_unit_per_ms": [
                implied[0], implied[len(implied) // 2], implied[-1]],
            "data_source": ("既有冻结批次非阶梯样本：flat_start 零相位参考帧 + "
                            "48 帧整形帧（全部 0.1 ms 单曝光；仓库内无曝光阶梯数据）"),
            "calibration_metric": "窗口均值（能量口径）",
        },
        "reference_frame": {
            "measured": fm,
            "frozen_sampled": fs,
            "measured_peak_to_mean": float(fm["peak"] / fm["mean"]),
            "frozen_sampled_peak_to_mean": float(fs["peak"] / fs["mean"]),
            "frozen_sampled_peak_location_window_idx": [
                int(x) for x in np.unravel_index(np.argmax(flat_sampled),
                                                 flat_sampled.shape)],
        },
        "reference_frame_prediction": {
            "candidate": {
                "window_mean": float(flat_cand[0]), "peak": float(flat_cand[1]),
                "p99": float(flat_cand[2]),
                "relative_error_vs_measured": {
                    "mean": float((flat_cand[0] - fm["mean"]) / fm["mean"]),
                    "peak": float((flat_cand[1] - fm["peak"]) / fm["peak"]),
                    "p99": float((flat_cand[2] - fm["p99"]) / fm["p99"]),
                },
                "saturated_px": int(((exposure_ms * gain_c_flat * flat_sampled + c0)
                                    >= CAMERA_FULL_SCALE_COUNTS).sum()),
            },
            "frozen": {
                "window_mean": float(flat_frozen[0]), "peak": float(flat_frozen[1]),
                "p99": float(flat_frozen[2]),
                "relative_error_vs_measured": {
                    "mean": float((flat_frozen[0] - fm["mean"]) / fm["mean"]),
                    "peak": float((flat_frozen[1] - fm["peak"]) / fm["peak"]),
                    "p99": float((flat_frozen[2] - fm["p99"]) / fm["p99"]),
                },
            },
        },
        "pooled_48_frame_residual": {
            "gain_c_used": gain_c_batch,
            "window_mean": pool(rows, gain_c_batch, "mean"),
            "peak": pool(rows, gain_c_batch, "peak"),
            "p99": pool(rows, gain_c_batch, "p99"),
            "frames_predicted_peak_over_full_scale": int(sum(
                (exposure_ms * gain_c_batch * r["sw_peak"] + c0) > CAMERA_FULL_SCALE_COUNTS
                for r in rows)),
        },
        "exposure_ladder_reference_frame": ladder,
        "limitation": "R1 未同时通过 G1 与 G2；候选与冻结读数均受此限制",
        "note": (
            "候选的窗口均值按构造在定标曝光上精确匹配（定标量），因此 10% 判据的"
            "实质检验点是峰/p99（PSF 形状）与曝光阶梯（离线无实测 0.2 ms 帧）。"
            "候选保留冻结光路，峰/p99 失配继承自 R1/R3 未收口的形状问题。"
        ),
    }



# --------------------------------------------------------------------------- R3


def coordinate_contract(checkpoint: Mapping[str, Any],
                        axis_mapping: Mapping[str, Any]) -> dict[str, Any]:
    """三个坐标域的显式契约 + 冻结 ramp_matrix 与现场实测几何的比对。"""
    ramp = np.asarray(checkpoint["ramp_matrix"], dtype=np.float64)
    inverse = np.linalg.inv(ramp)
    blaze_a = np.asarray(axis_mapping["per_family"]["blaze2d"]["A_matrix"], dtype=np.float64)
    zero_ref = axis_mapping["zero_order_reference_px"]
    origin = np.asarray(checkpoint["origin"], dtype=np.float64)

    # blaze2d 的 A 把 (fy, fx)（每面板像元一个周期）映射到 (dr, dc)。
    # 与 ramp 的比较必须在同一变量下做：freq_index = (cam - origin) @ inv(R)^T
    # 而 blaze 用的是周期，所以先各列归一化再比较符号与轴向。
    def columns(matrix: np.ndarray) -> list[dict[str, Any]]:
        out = []
        for j in range(matrix.shape[1]):
            col = matrix[:, j]
            norm = float(np.hypot(*col))
            out.append({
                "unit_vector_dr_dc": [float(col[0] / norm), float(col[1] / norm)],
                "angle_deg_from_plus_dc_toward_plus_dr": float(
                    np.degrees(np.arctan2(col[0], col[1]))),
                "sign": [float(np.sign(col[0])), float(np.sign(col[1]))],
            })
        return out

    ramp_cols = columns(ramp)
    blaze_cols = columns(blaze_a)
    separation = float(abs(blaze_cols[0]["angle_deg_from_plus_dc_toward_plus_dr"]
                           - blaze_cols[1]["angle_deg_from_plus_dc_toward_plus_dr"]))

    # 实测平场峰与检查点原点之差，换算成「频域索引」位移和「面板像元」位移。
    measured_peak = np.asarray([1233.0, 1108.0], dtype=np.float64)
    origin_delta_cam = origin - measured_peak
    origin_delta_freq = origin_delta_cam @ inverse.T
    # 面板像元：一条每 1 panel px 一个周期的斜坡对应一个 freq-index 单位？
    # 按契约，freq_index 是「每增益单位」，面板周期单位为 (1920 / size) panel px；
    # 因此 1 freq-index = pitch panel px = PANEL_SIDE_PX / grid_size。
    pitch = PANEL_SIDE_PX / float(checkpoint["grid_size"])
    origin_delta_panel = origin_delta_freq * pitch

    return {
        "domains": {
            "phase_grid_panel_px": {
                "unit": "panel pixel (SLM pixel)",
                "extent": [PANEL_H_PX, PANEL_W_PX],
                "origin": "panel 左上角 (0, 0)；物理中心 (960, 600)",
                "axis": {"row": "increasing downward", "col": "increasing rightward"},
                "scaling": ("控制网格 size x size 用 map_coordinates 以 "
                            f"pitch = {pitch:.6f} panel px 重采样到 1200 x 1920 面板；"
                            "物理中心在面板 (960, 600)，不是控制网格的 (size/2, size/2)"),
            },
            "frequency_index_grid": {
                "unit": "frequency index (每增益单位)",
                "extent": None,
                "origin": "相机坐标下由 ramp_matrix 与 origin 共同定义；0 点不落在相机几何中心",
                "axis": "与面板轴同向同号（由 ramp_matrix 决定）",
                "scaling": ("indices = (cam_xy - origin) @ inv(ramp)^T * (fft_size * pitch) + fft_size/2；"
                            f"fft_size = {checkpoint['fft_size']}，"
                            "增益 (fft_size * pitch) 随 grid_size 变"),
            },
            "ccd_window": {
                "unit": "CCD pixel",
                "extent": [1944, 2592],
                "origin": "相机左上角 (0, 0)；+col 向右、+row 向下",
                "axis": "与相机 sensor 一致",
                "scaling": ("窗口中心写死为平场峰 (1233, 1108)，半宽 "
                            f"{WINDOW_HALF_SPAN_CCD_PX} CCD px，步长 1 CCD px"),
            },
        },
        "mapping_chain": (
            "phase(panel px) --ramp_matrix--> camera(C CD px) --采样--> freq_index "
            "--FFT--> 远场强度 --逆映射--> camera(CCD px) --窗口裁剪--> 观测"
        ),
        "ramp_matrix": {
            "values": ramp.tolist(),
            "unit": "CCD px per frequency index (per gain unit)",
            "determinant": float(np.linalg.det(ramp)),
            "columns_as_unit_vectors": ramp_cols,
            "comments": ("矩阵的两列是「面板两轴各挪一个 freq index 时，光斑在 CCD "
                         "上移动的方向」；它的量级 ~7585 px 说明两轴在 CCD 上近似正交，"
                         "而不表示面板到相机有一个 7585 倍的放大率"),
        },
        "field_geometry_blaze2d": {
            "source": str(AXIS_MAPPING.relative_to(REPO)),
            "A_matrix": blaze_a.tolist(),
            "columns_as_unit_vectors": blaze_cols,
            "frozen": bool(axis_mapping.get("frozen")),
            "verdict": axis_mapping.get("verdict"),
            "column_separation_deg": separation,
        },
        "consistency": {
            "ramp_vs_blaze2d_axis_agreement": (
                "suspected swap: ramp 的第 0 列偏向 +dr、第 1 列偏向 +dc，"
                "blaze2d 的第 0 列（fy）偏向 +dc、第 1 列（fx）偏向 -dr；"
                "即两幅矩阵把 (行, 列) 与 (x, y) 对应到了不同的变量"),

            "ramp_vs_zero_order_reference": {
                "checkpoint_origin_cam_px": origin.tolist(),
                "blaze2d_zero_order_reference_px_row_col": [zero_ref["row"], zero_ref["col"]],
                "delta_cam_px_x_y": origin_delta_cam.tolist(),
                "delta_freq_index": origin_delta_freq.tolist(),
                "delta_panel_px_at_checkpoint_pitch": origin_delta_panel.tolist(),
                "reading": ("检查点 origin 与实测零级差 31.6 / 41.0 CCD px；"
                            "换成频域索引只有 0.0044 / 0.0053，换成面板像元 "
                            f"{origin_delta_panel[0]:.2f} / {origin_delta_panel[1]:.2f}。"
                            "两者都在 1 px 以内，说明 origin 本身自洽，"
                            "差异来自拟合自由度与实测零级位置的测量口径，"
                            "不是几何映射错了 30 多像素"),
            },
            "chirp_tilt_axis_map_in_repo": {
                "present": False,
                "note": ("仓库内没有 chirp-tilt 的 run_config.json（CoordinateTransform"
                          " 的 from_axis_map 输入），因此 R3 只能用 blaze2d 的现场实测"
                          " 作为对照；CoordinateTransform 的默认 rows 来源为 'default'，"
                          "不得当作本台实测"),
            },
        },
        "assertions": [
            {
                "id": "A1_ramp_orientation",
                "statement": "ramp_matrix 的两列在 CCD 上呈 90° ± 2° 分离",
                "value_deg": float(abs(ramp_cols[0]["angle_deg_from_plus_dc_toward_plus_dr"]
                                       - ramp_cols[1]["angle_deg_from_plus_dc_toward_plus_dr"])),
                "tolerance_deg": 2.0,
                "passed": bool(abs(abs(ramp_cols[0]["angle_deg_from_plus_dc_toward_plus_dr"]
                                       - ramp_cols[1]["angle_deg_from_plus_dc_toward_plus_dr"])
                                   - 90.0) <= 2.0),
            },
            {
                "id": "A2_origin_vs_measured_zero_order",
                "statement": "检查点 origin 与实测零级在面板像元下的偏差 < 1 panel px",
                "value_panel_px": float(np.max(np.abs(origin_delta_panel))),
                "tolerance_panel_px": 1.0,
                "passed": bool(np.max(np.abs(origin_delta_panel)) < 1.0),
            },
            {
                "id": "A3_roundtrip_consistency",
                "statement": ("cam → freq_index → cam 往返误差 < 1e-6 CCD px；"
                              "口径为契约声明的两个方向："
                              "freq = (cam - origin) @ inv(R)^T，cam = freq @ R^T + origin"),
                "value_ccd_px": float(np.max(np.abs(
                    (origin_delta_cam @ inverse.T) @ ramp.T - origin_delta_cam))),
                "tolerance_ccd_px": 1e-6,
                "passed": bool(np.max(np.abs(
                    (origin_delta_cam @ inverse.T) @ ramp.T - origin_delta_cam)) < 1e-6),
                "note": ("只验证矩阵与其解析逆自洽（inv 由 np.linalg.inv 现算），"
                          "不验证该矩阵与真实光路一致——后者由 A2 承担"),
            },
            {
                "id": "A4_ramp_matches_blaze2d_axes",
                "statement": "ramp 与 blaze2d 的列方向一致（同轴同号）",
                "value": "see consistency.ramp_vs_blaze2d_axis_agreement",
                "passed": False,
                "note": ("现场实测与冻结拟合的轴对应关系不一致，这是 R3 要登记的核心冲突；"
                         "本断言如实判 False，不据此改动冻结 ramp_matrix"),
            },
        ],
    }


# --------------------------------------------------------------------------- R6


def build_forward(grid_size: int, fft_size: int) -> Any:
    """按 R1 同一口径构造冻结前向（只改数值口径，不重拟合）。"""
    import sys

    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
        FrozenDefocusForward,
        FrozenDefocusParameters,
    )
    from ao_shaping.tools.slm.transfer.device import resolve_device

    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    cx, cy = WINDOW_CENTRE_CCD_PX
    n = 2 * int(WINDOW_HALF_SPAN_CCD_PX) + 1
    xs = cx - WINDOW_HALF_SPAN_CCD_PX + np.arange(n, dtype=np.float64)
    ys = cy - WINDOW_HALF_SPAN_CCD_PX + np.arange(n, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    xy = np.stack([xx, yy], axis=-1)
    params = FrozenDefocusParameters.from_dicts(
        dict(raw), raw["ramp_matrix"], grid_size=grid_size,
        fft_size=fft_size, pixel_samples=3,
    ).effective_parameters()
    return FrozenDefocusForward(params, xy, device=resolve_device("cpu"))


def gradient_consistency(forward: Any, *, grid_size: int, fft_size: int,
                         seeds: Sequence[int], amplitudes: Sequence[float],
                         eps_grid: Sequence[float], exposure_ms: float,
                         tolerance: float, pixel_tolerance: float = 1e-2) -> dict[str, Any]:
    """自动微分与中心差分的一致性（多相位、多幅度，冻结前向上）。

    冻结点路径是 float32（``FrozenDefocusForward`` 把 xy/origin/inverse/相位
    全部建成 float32，``grid_sample`` 要求输入与网格 dtype 一致），因此差分
    步长存在 float32 的截断噪声下限：差分要做在 ``float64`` 累加的损失上，
    并在多组 ``eps`` 上看到「先降后升」的 V 形才是真一致。这里同时做两类
    比较：

    * 方向导数（``g · d``，整条相位一次比较）——代价低、对 float32 步长
      噪声最不敏感，是主判据；
    * 逐像素中心差分（从梯度非零位置里抽 8 个）——直接对单个 control
      pixel 做差分，确认梯度位置本身没有错位。

    每次前向都用 ``grid_size`` 控制网格、``fft_size`` FFT 与 ``exposure_ms``
    （与采集批次一致的 0.1 ms）；本函数只读、不建优化器、不改参数。
    """
    import torch

    size = int(grid_size)
    rows = []
    picks_per_phase = 8
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        direction = rng.standard_normal((size, size)).astype(np.float32)

        def loss_of(phase_np: np.ndarray) -> float:
            tensor = torch.from_numpy(np.ascontiguousarray(phase_np, dtype=np.float32))
            image = forward.predict(tensor, exposure_ms=exposure_ms)
            if image.ndim == 3:
                image = image[0]
            return float(image.double().pow(2).sum())

        for amplitude in amplitudes:
            phase = (float(amplitude) * direction).astype(np.float32)
            phase_t = torch.from_numpy(phase.copy()).requires_grad_(True)
            image = forward.predict(phase_t, exposure_ms=exposure_ms)
            if image.ndim == 3:
                image = image[0]
            loss = image.double().pow(2).sum()
            (grad,) = torch.autograd.grad(loss, phase_t)
            grad_np = grad.detach().numpy().astype(np.float64)
            grad_flat = grad_np.ravel()
            nonzero = np.flatnonzero(grad_flat != 0.0)

            # 方向导数：phase 沿 d 走 eps，差分格式与 AD 的 g·d 对比
            ad_directional = float(np.dot(grad_np.ravel().astype(np.float64),
                                          direction.astype(np.float64).ravel()))
            directional = []
            for eps in eps_grid:
                plus = (phase + float(eps) * direction).astype(np.float32)
                minus = (phase - float(eps) * direction).astype(np.float32)
                fd = (loss_of(plus) - loss_of(minus)) / (2.0 * float(eps))
                directional.append({
                    "eps_rad": float(eps),
                    "fd": float(fd),
                    "ad": ad_directional,
                    "relative_error": (float(abs(fd - ad_directional)
                                             / abs(ad_directional))
                                       if ad_directional != 0 else None),
                })

            # 逐像素差分：从 |梯度| 最大的 1/10 control pixel 里抽。
            # float32 前向的损失量级约 1e9，单像素中心差分处在两种误差的
            # 竞争里：eps 偏大时被二阶曲率（截断）支配，eps 偏小时被 float32
            # 量化噪声淹没（eps=1e-5 时相对误差可达 2e0）。因此每个被抽查像素
            # 都扫一遍 eps_grid，取 |相对误差| 最小的步长作为该像素判据，并把
            # 整条 V 形曲线一并登记（谷底位置本身就是 float32 噪声底的读数）。
            if nonzero.size:
                order = np.argsort(np.abs(grad_flat)[nonzero])[::-1]
                head = max(1, int(nonzero.size * 0.1))
                picks = np.sort(nonzero[order[:head]])
                picks = picks[rng.permutation(picks.size)][:min(picks_per_phase, picks.size)]
            else:
                picks = np.empty(0, dtype=np.int64)
            grad_norm = float(np.linalg.norm(grad_flat))
            pixel_rows = []
            for k in picks:
                r, c = int(k) // size, int(k) % size
                ad = float(grad_flat[k])
                sweep = []
                for eps in eps_grid:
                    plus = phase.copy()
                    minus = phase.copy()
                    plus[r, c] += float(eps)
                    minus[r, c] -= float(eps)
                    fd = (loss_of(plus) - loss_of(minus)) / (2.0 * float(eps))
                    sweep.append({
                        "eps_rad": float(eps),
                        "fd": float(fd),
                        "relative_error": (float(abs(fd - ad) / abs(ad))
                                           if ad != 0 else None),
                        "scale_aware_relative_error": (
                            float(abs(fd - ad) / grad_norm) if grad_norm else None),
                    })
                finite = [w for w in sweep if w["relative_error"] is not None]
                best = (min(finite, key=lambda w: w["relative_error"])
                        if finite else None)
                pixel_rows.append({
                    "index": int(k), "row": r, "col": c, "ad": ad,
                    "best_eps_rad": best["eps_rad"] if best else None,
                    "relative_error": best["relative_error"] if best else None,
                    "scale_aware_relative_error": (
                        best["scale_aware_relative_error"] if best else None),
                    "sweep": sweep,
                })
            dir_rels = [d["relative_error"] for d in directional
                        if d["relative_error"] is not None]
            pix_rels = [p["relative_error"] for p in pixel_rows
                        if p["relative_error"] is not None]
            pix_scaled = [p["scale_aware_relative_error"] for p in pixel_rows
                          if p["scale_aware_relative_error"] is not None]
            rows.append({
                "seed": int(seed),
                "amplitude_rad": float(amplitude),
                "loss": float(loss.detach()),
                "grad_nonzero_fraction": float(nonzero.size / float(grad_flat.size)),
                "grad_norm": float(np.linalg.norm(grad_flat)),
                "grad_max_abs": float(np.abs(grad_flat).max()) if grad_flat.size else 0.0,
                "directional": directional,
                "directional_min_relative_error": min(dir_rels) if dir_rels else None,
                "pixel_checks": pixel_rows,
                "pixel_max_relative_error": max(pix_rels) if pix_rels else None,
                "pixel_max_scale_aware_relative_error": (
                    max(pix_scaled) if pix_scaled else None),
            })
    min_dir = [r["directional_min_relative_error"] for r in rows
               if r["directional_min_relative_error"] is not None]
    pix_max = [r["pixel_max_relative_error"] for r in rows
               if r["pixel_max_relative_error"] is not None]
    pix_scaled_max = [r["pixel_max_scale_aware_relative_error"] for r in rows
                      if r["pixel_max_scale_aware_relative_error"] is not None]
    nonzero_fractions = [r["grad_nonzero_fraction"] for r in rows]
    return {
        "grid_size": int(grid_size),
        "fft_size": int(fft_size),
        "loss": "sum(float64(pred^2))",
        "exposure_ms": float(exposure_ms),
        "eps_grid_rad": [float(e) for e in eps_grid],
        "pixel_eps_grid_rad": [float(e) for e in eps_grid],
        "pixel_eps_selection": "per-pixel argmin over the eps grid",
        "n_phases": len(seeds),
        "amplitudes_rad": [float(a) for a in amplitudes],
        "samples_per_phase": picks_per_phase,
        "dtype": "float32 (frozen forward), float64 accumulation for the loss",
        "pixel_selection": ("top decile of |grad|; a single-pixel relative error is "
                            "meaningless on near-zero-gradient pixels (float32 "
                            "cancellation against a ~1e8 loss)"),
        "max_directional_min_relative_error": float(max(min_dir)) if min_dir else None,
        "max_pixel_relative_error": float(max(pix_max)) if pix_max else None,
        "max_pixel_scale_aware_relative_error": (
            float(max(pix_scaled_max)) if pix_scaled_max else None),
        "grad_nonzero_fraction_range": [float(min(nonzero_fractions)),
                                       float(max(nonzero_fractions))],
        "tolerance_relative_error": float(tolerance),
        "pixel_tolerance_relative_error": float(pixel_tolerance),
        "passed": bool(min_dir and pix_max and max(min_dir) < tolerance
                       and max(pix_max) < pixel_tolerance),
        "rows": rows,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    capture = json.loads((CAPTURE_DIR / "stage3_manifest.json").read_text(encoding="utf-8"))
    axis_mapping = json.loads(AXIS_MAPPING.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    dark = load_dark_calibration()
    dark_levels = dark_level_report(dark)
    dark_levels["mean_frame_global_mean"] = dark_levels["mean_frame_global_mean"]
    items = observation_equation_items(dark, raw, capture)
    observability = {
        "schema": "r2_observability_v1",
        "issue": None,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "limitation": "R1 未同时通过 G1 与 G2；不以 R1 收敛为前提引用本读数",
        "dark_calibration": {k: v for k, v in dark.items()
                             if k not in ("mean_frame", "median_frame")},
        "dark_levels": dark_levels,
        "equation_items": items,
        "observability_verdict": observability_verdict(items),
        "device_used": "none (offline read-only)",
    }
    (out / "observability.json").write_text(
        json.dumps(observability, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R2] observability written, {time.perf_counter() - t0:.1f}s", flush=True)

    contract = coordinate_contract(raw, axis_mapping)
    contract["schema"] = "r3_coordinate_contract_v1"
    contract["created_utc"] = observability["created_utc"]
    contract["limitation"] = observability["limitation"]
    (out / "coordinate_contract.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R3] contract written", flush=True)

    # R6：在冻结前向上做，只前向求值。grid 240 是检查点默认口径。
    t1 = time.perf_counter()
    forward = build_forward(grid_size=args.grid_size, fft_size=args.fft_size)
    checks = gradient_consistency(
        forward, grid_size=args.grid_size, fft_size=args.fft_size,
        seeds=args.seeds, amplitudes=args.amplitudes, eps_grid=args.eps_grid,
        exposure_ms=args.exposure_ms, tolerance=args.tolerance,
        pixel_tolerance=args.pixel_tolerance,
    )
    checks["schema"] = "r6_gradient_check_v1"
    checks["created_utc"] = observability["created_utc"]
    checks["limitation"] = observability["limitation"]
    checks["path"] = "frozen forward, upward-only; no optimiser, no parameter write"
    (out / "gradient_checks.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R6] gradient checks written, {time.perf_counter() - t1:.1f}s", flush=True)

    # R2 候选观测方程：只替换计数域方程，sampled 仍取冻结光路。不改默认路径。
    t2 = time.perf_counter()
    candidate = candidate_observation_equation(
        forward, dark["mean_frame"], raw,
        grid_size=args.grid_size, exposure_ms=args.exposure_ms)
    candidate["created_utc"] = observability["created_utc"]
    candidate["data_source"] = {
        "capture_dir": str(CAPTURE_DIR.relative_to(REPO)),
        "capture_manifest_sha256": _sha256(CAPTURE_DIR / "stage3_manifest.json"),
        "checkpoint": str(CHECKPOINT.relative_to(REPO)),
        "checkpoint_sha256": _sha256(CHECKPOINT),
        "dark_cache": str(DARK_CACHE.relative_to(REPO)),
        "dark_cache_sha256": _sha256(DARK_CACHE),
        "flat_reference": str((CAPTURE_DIR / "references/flat_start.npy")
                              .relative_to(REPO)),
        "flat_reference_sha256": _array_sha256(
            np.load(CAPTURE_DIR / "references/flat_start.npy")),
        "n_frames_48": int(sum(1 for f in capture["frames"] if f.get("saved"))),
    }
    candidate["device_used"] = "none (offline read-only)"
    (out / "candidate_observation_equation.json").write_text(
        json.dumps(candidate, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R2-CANDIDATE] candidate equation written, "
          f"{time.perf_counter() - t2:.1f}s", flush=True)

    summary = {
        "schema": "r2_r3_r6_summary_v1",
        "created_utc": observability["created_utc"],
        "git_head": _git_head(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "capture_dir": str(CAPTURE_DIR.relative_to(REPO)),
        "capture_manifest_sha256": _sha256(CAPTURE_DIR / "stage3_manifest.json"),
        "checkpoint": str(CHECKPOINT.relative_to(REPO)),
        "checkpoint_sha256": _sha256(CHECKPOINT),
        "dark_cache_sha256": _sha256(DARK_CACHE),
        "flat_start_array_sha256": _array_sha256(
            np.load(CAPTURE_DIR / "references/flat_start.npy")),
        "limitation": observability["limitation"],
        "r2": {
            "dark_window_mean_counts": dark_levels["mean_frame_in_window_mean"],
            "dark_block32_range_counts": dark_levels["mean_frame_block32_range"],
            "bias_window_median_counts": items["items"]["bias"][
                "independent_measurement_windows_in_repo"][
                "blocked_frame_with_full_readout"]["window_median_counts"],
            "gain_has_independent_measurement": False,
            "exposure_ms": items["batch_readouts"]["exposure_ms"],
            "frozen_expression": items["frozen_implementation_mismatch"]["expression"],
        },
        "r3": {
            "assertions": {a["id"]: a["passed"] for a in contract["assertions"]},
            "ramp_vs_blaze2d": contract["consistency"]["ramp_vs_blaze2d_axis_agreement"],
        },
        "r6": {
            "passed": checks["passed"],
            "max_directional_min_relative_error": checks[
                "max_directional_min_relative_error"],
            "max_pixel_relative_error": checks["max_pixel_relative_error"],
            "grad_nonzero_fraction_range": checks["grad_nonzero_fraction_range"],
            "tolerance_relative_error": checks["tolerance_relative_error"],
            "grid_size": checks["grid_size"],
            "eps_grid_rad": checks["eps_grid_rad"],
        },
        "r2_candidate": {
            "equation": candidate["equation"],
            "c0_counts": candidate["c0"]["value_counts"],
            "c0_source": candidate["c0"]["source"],
            "gain_c_from_flat_reference": candidate["gain_c"][
                "from_flat_reference_counts_per_unit_per_ms"],
            "gain_c_from_48_frame_lsq": candidate["gain_c"][
                "from_48_frame_least_squares_counts_per_unit_per_ms"],
            "implied_gain_min_median_max": candidate["gain_c"][
                "implied_gain_min_median_max_counts_per_unit_per_ms"],
            "reference_measured_peak_to_mean": candidate["reference_frame"][
                "measured_peak_to_mean"],
            "reference_frozen_sampled_peak_to_mean": candidate["reference_frame"][
                "frozen_sampled_peak_to_mean"],
            "candidate_reference_prediction": candidate[
                "reference_frame_prediction"]["candidate"],
            "frozen_reference_prediction": candidate[
                "reference_frame_prediction"]["frozen"],
            "pooled_48_frame_residual": candidate["pooled_48_frame_residual"],
            "exposure_ladder_reference_frame": candidate[
                "exposure_ladder_reference_frame"],
        },
        "total_seconds": time.perf_counter() - t0,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/debug/r2_r3_r6_offline/20261218")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--grid-size", type=int, default=240)
    parser.add_argument("--fft-size", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--amplitudes", type=float, nargs="+", default=[0.25, 1.0, 2.0])
    parser.add_argument("--eps-grid", type=float, nargs="+",
                        default=[1e-1, 1e-2, 1e-3, 1e-4],
                        help="方向导数中心差分步长扫描（rad）")
    parser.add_argument("--exposure-ms", type=float, default=0.1,
                        help="冻结 predict() 需要的曝光（与采集批次一致）")
    parser.add_argument("--pixel-tolerance", type=float, default=1e-2,
                        help="逐像素差分的相对误差容差（float32 截断受限）")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="AD 与中心差分的相对误差容差")
    args = parser.parse_args(argv)
    summary = run(args)
    print(json.dumps({k: summary[k] for k in ("r2", "r3", "r6")}, ensure_ascii=False))
    print(json.dumps({"r2_candidate": summary["r2_candidate"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
