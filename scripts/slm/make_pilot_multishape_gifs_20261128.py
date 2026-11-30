"""为 pilot 多形状 run 生成逐轮 GIF（离线，只读落盘数据）。

每个形状一个 GIF，**一帧就是一轮**：块1 第 1–5 轮 = block 0 的 5 步，
块2 第 6–10 轮 = block 1 的 5 步；首帧是 seed（GS 初相）。左图是送进前向的
相位（2π 折叠，瞳外置空），右图是该相位在当前冻结前向下的预测窗口
（log1p 去背景），黄线为目标外框；逐帧标注 cv / target_pearson / ee_roi 与
该步模型 loss 变化。

**模型预测，不是实测**：这次 run 只在 seed/final 各采 3 帧，中间迭代没有实拍。

产物（默认写入报告的 ``images/``）：

- ``iter_evolution_square_20261128.gif``
- ``iter_evolution_triangle_20261128.gif``
- ``iter_evolution_circle_20261128.gif``
- ``iter_evolution_star_20261128.gif``

用法::

    python scripts/slm/make_pilot_multishape_gifs_20261128.py \
        --run data/debug/slm_transfer/pilot_multishape_20261128_4shapes \
        --out report/shape_trials/pilot_multishape_20261128/images
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时
    sys.path.insert(0, str(ROOT))
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(_SCRIPTS))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from analyze_pilot_run_20261128 import (
    build_forward,
    load_run,
    objective_for,
    predict_frame,
)
from ao_shaping.algorithm.signal_processing.multishape_objective import image_metrics
from make_pilot_multishape_figures_20261128 import (
    SHAPES,
    SHAPE_CN,
    _log_img,
    _window_extent,
)

TARGET_COLOR = "#ffcc00"
NOTE = "模型预测（非实测）"


def _mask_bbox(mask: np.ndarray) -> tuple[slice, slice]:
    """SLM 面板在 384 网格上的行/列范围（面板外的行是填充，不显示）。"""
    rows = np.where(np.asarray(mask, dtype=bool).any(axis=1))[0]
    cols = np.where(np.asarray(mask, dtype=bool).any(axis=0))[0]
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(
        int(cols[0]), int(cols[-1]) + 1
    )


def _phase_display(phase: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """相位折叠到 (−π, π]，面板外置 NaN 以便留白，并裁到面板范围。"""
    wrapped = np.angle(np.exp(1j * np.asarray(phase, dtype=np.float64)))
    wrapped = np.where(np.asarray(mask, dtype=bool), wrapped, np.nan)
    return wrapped[_mask_bbox(mask)]


def _metric_line(metrics: dict[str, float], delta_loss: float | None) -> str:
    line = (
        f"cv {metrics['cv']:.3f} · pearson {metrics['target_pearson']:.3f} · "
        f"ee_roi {metrics['ee_roi']:.3f}"
    )
    if delta_loss is not None:
        line += f" · 模型 loss 变化 {delta_loss:+.4f}"
    return line


def _render_frame(
    *,
    shape: str,
    label: str,
    phase: np.ndarray,
    predicted: np.ndarray,
    objective: Any,
    metrics: dict[str, float],
    delta_loss: float | None,
) -> np.ndarray:
    """渲染单帧：相位 | 预测窗口，返回 RGB 数组。"""
    extent = _window_extent()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=100, constrained_layout=True)
    ax_phase, ax_pred = axes

    phase_image = ax_phase.imshow(
        phase,
        cmap="twilight",
        origin="upper",
        vmin=-np.pi,
        vmax=np.pi,
        interpolation="nearest",
    )
    ax_phase.set_title("送进前向的相位（2π 折叠）· SLM 面板", fontsize=9)
    ax_phase.set_xticks([])
    ax_phase.set_yticks([])
    colorbar = fig.colorbar(
        phase_image,
        ax=ax_phase,
        orientation="horizontal",
        fraction=0.08,
        pad=0.03,
        aspect=30,
        ticks=[-np.pi, 0.0, np.pi],
    )
    colorbar.ax.set_xticklabels(["−π", "0", "+π"])
    colorbar.ax.tick_params(labelsize=7)
    colorbar.set_label("相位 / rad", fontsize=7, labelpad=1.0)

    ax_pred.imshow(_log_img(predicted), cmap="inferno", extent=extent, origin="upper")
    ax_pred.contour(
        objective.box,
        levels=[0.5],
        colors="white",
        linewidths=3.0,
        extent=extent,
        origin="upper",
    )
    ax_pred.contour(
        objective.box,
        levels=[0.5],
        colors=TARGET_COLOR,
        linewidths=1.5,
        extent=extent,
        origin="upper",
    )
    ax_pred.set_title(
        "模型预测窗口（log1p 去背景）· 黄色目标外框（白描边）", fontsize=9
    )
    ax_pred.set_xlabel("相机窗口 x / px", fontsize=8)
    ax_pred.set_ylabel("相机窗口 y / px", fontsize=8)
    ax_pred.text(
        0.02,
        0.98,
        NOTE,
        transform=ax_pred.transAxes,
        va="top",
        fontsize=8,
        color="#ff5555",
        bbox={"facecolor": "black", "alpha": 0.35, "pad": 2.0, "edgecolor": "none"},
    )

    fig.suptitle(f"{SHAPE_CN[shape]} · {label}", fontsize=11)
    fig.supxlabel(_metric_line(metrics, delta_loss), fontsize=8.5)

    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def _frame_for_phase(
    forward: Any,
    objective: Any,
    mask: np.ndarray,
    phase: np.ndarray,
    *,
    shape: str,
    label: str,
    delta_loss: float | None,
) -> tuple[np.ndarray, dict[str, float]]:
    predicted = predict_frame(forward, phase)
    metrics = image_metrics(predicted, objective)
    frame = _render_frame(
        shape=shape,
        label=label,
        phase=_phase_display(phase, mask),
        predicted=predicted,
        objective=objective,
        metrics=metrics,
        delta_loss=delta_loss,
    )
    return frame, metrics


def _save_gif(
    frames: list[np.ndarray], path: Path, *, frame_ms: int, colors: int
) -> None:
    images = [
        Image.fromarray(frame).convert(
            "P", palette=Image.Palette.ADAPTIVE, colors=colors
        )
        for frame in frames
    ]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=frame_ms,
        loop=0,
        optimize=True,
    )


def build_shape_gif(
    data: dict[str, Any],
    forward: Any,
    shape: str,
    out_dir: Path,
    *,
    frame_ms: int,
    colors: int,
    updates: int,
) -> tuple[Path, list[dict[str, Any]]]:
    """单个形状：seed 帧 + 逐轮帧 → GIF。"""
    objective = objective_for(data["config"], shape)
    mask = np.asarray(forward.panel_mask.detach().cpu().numpy()) > 0.5

    seed_phase = np.asarray(
        data["captures"][f"{shape}_seed"]["model_phase"], dtype=np.float64
    )
    frames, rows = [], []
    frame, metrics = _frame_for_phase(
        forward,
        objective,
        mask,
        seed_phase,
        shape=shape,
        label="seed（GS 初相，未优化）",
        delta_loss=None,
    )
    frames.append(frame)
    rows.append({"round": 0, "label": "seed", **metrics})

    items = sorted(
        (item for item in data["iterations"] if item["shape"] == shape),
        key=lambda item: (int(item["block"]), int(item["iteration"])),
    )
    for item in items:
        round_index = int(item["block"]) * updates + int(item["iteration"]) + 1
        label = f"第 {round_index} 轮（块{int(item['block']) + 1} 第{int(item['iteration']) + 1} 步）"
        terms = item["terms"]
        delta = float(
            terms.get(
                "candidate_model_loss_change",
                float(terms["loss"])
                - float(terms.get("anchor_model_loss", terms["loss"])),
            )
        )
        frame, metrics = _frame_for_phase(
            forward,
            objective,
            mask,
            np.asarray(item["phase"], dtype=np.float64),
            shape=shape,
            label=label,
            delta_loss=delta,
        )
        frames.append(frame)
        rows.append({"round": round_index, "label": label, **metrics})

    path = out_dir / f"iter_evolution_{shape}_20261128.gif"
    _save_gif(frames, path, frame_ms=frame_ms, colors=colors)
    return path, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="运行目录")
    parser.add_argument(
        "--out", type=Path, required=True, help="GIF 输出目录（报告的 images/）"
    )
    parser.add_argument(
        "--device", default="cpu", help="前向计算设备（默认 cpu，不占设备）"
    )
    parser.add_argument(
        "--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES)
    )
    parser.add_argument("--frame-ms", type=int, default=900, help="每帧停留毫秒")
    parser.add_argument("--colors", type=int, default=128, help="GIF 调色板颜色数")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_run(args.run.resolve())
    forward = build_forward(data["config"], device=args.device)
    updates = int(data["config"].get("updates", 5))

    total = 0
    for shape in args.shapes:
        path, rows = build_shape_gif(
            data,
            forward,
            shape,
            out_dir,
            frame_ms=args.frame_ms,
            colors=args.colors,
            updates=updates,
        )
        size_kb = path.stat().st_size / 1024.0
        total += len(rows) - 1
        print(
            f"{path.name}  {size_kb:7.1f} KB  frames={len(rows)}  (seed + {len(rows) - 1} 轮)"
        )
        for row in rows:
            print(
                f"    {row['label']:<28s} cv {row['cv']:.3f}  "
                f"pearson {row['target_pearson']:.3f}  ee_roi {row['ee_roi']:.3f}"
            )
    print(f"完成：{len(args.shapes)} 个 GIF，共 {total} 轮帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
