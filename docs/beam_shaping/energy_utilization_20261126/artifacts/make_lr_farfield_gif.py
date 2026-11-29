"""离线生成「不同 lr × 迭代远场光斑」对比 GIF（不开设备）。

数据源：``data/debug/differentiable_opt/20261116_114424``（存档 run）。
复用 ``scripts/slm/replay_diff_phase_monotonicity.py`` 的装载设施，取同一
init_phase / seed / target，分别对 lr=0.02/0.05/0.08/0.12 冷启动重放 120 轮，
每隔 12 轮算一次远场强度（对数显示、逐帧峰值归一），拼成 4 行 × 11 列网格，
输出 GIF 到 ``artifacts/lr_farfield_evolution_20261116_offline.gif``。

这是历史离线复现脚本；P27 已替换为 2026-11-27 实测 CCD GIF
``../images/lr_farfield_hw_ts_fullframe.gif``，本脚本不再生成报告素材。
这是离线重放计算，不是硬件采集帧；loss 与
``data/debug/differentiable_opt/phase_monotonicity_20261116.json`` 的 lr_sweep
交叉核对，偏差超过 1e-6 时报错。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw, ImageFont

from scripts.slm.replay_diff_phase_monotonicity import (
    find_run_dir,
    load_main_module,
    load_run,
)
from scripts.slm.render_differentiable_opt_animation import build_model_inputs

LR_GRID = (0.02, 0.05, 0.08, 0.12)
FRAME_EVERY = 12
FARFIELD_WINDOW = 256
CELL = 132
LABEL_W = 92
LABEL_H = 34


def _font(size: int) -> ImageFont.FreeTypeFont:
    candidates = (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _cell_image(intensity: np.ndarray) -> Image.Image:
    """中心窗口远场：log10(1+I) 后逐帧峰值归一，转灰度。"""
    c = intensity.shape[0] // 2
    w = FARFIELD_WINDOW // 2
    crop = intensity[c - w : c + w, c - w : c + w]
    scaled = np.log10(1.0 + np.clip(crop, 0.0, None))
    peak = float(scaled.max())
    if peak > 0:
        scaled /= peak
    arr = np.clip(scaled * 255, 0, 255).astype(np.uint8)
    rgb = np.repeat(arr[:, :, None], 3, axis=2)
    image = Image.fromarray(rgb, "RGB")
    return image.resize((CELL, CELL), Image.Resampling.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="data/debug/differentiable_opt/20261116_114424")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out = (
        Path(args.out)
        if args.out
        else ROOT / "report/shape_trials/energy_utilization_20261126/artifacts/lr_farfield_evolution_20261116_offline.gif"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    import torch

    from ao_shaping.algorithm.signal_processing.differentiable_beam import (
        DifferentiableBeamOptimizer,
        far_field_intensity,
    )

    run_dir = find_run_dir(ROOT / args.run_dir)
    ctx = load_run(run_dir)
    main_mod = load_main_module()
    _spec, amplitude, target, _info = build_model_inputs(main_mod, ctx)
    init_path = run_dir / "phase_initial.npy"
    init_phase = np.load(init_path) if init_path.is_file() else None
    seed = int(ctx.params.get("seed", 0))
    iters = int(ctx.iters)

    frames: dict[int, list[Image.Image]] = {it: [] for it in range(0, iters + 1, FRAME_EVERY)}
    final_losses: dict[float, float] = {}
    for lr in LR_GRID:
        opt = DifferentiableBeamOptimizer(
            target,
            source_amplitude=amplitude,
            lr=lr,
            device=args.device,
            seed=seed,
            init_phase=init_phase,
        )
        for step in range(iters + 1):
            if step in frames:
                with torch.no_grad():
                    intensity = far_field_intensity(amplitude, opt.phase_tensor).cpu().numpy()
                frames[step].append(_cell_image(intensity))
            if step < iters:
                opt.update()
        final_losses[lr] = float(opt.last_loss)

    reference = json.loads(
        (ROOT / "data/debug/differentiable_opt/phase_monotonicity_20261116.json").read_text(
            encoding="utf-8"
        )
    )["lr_sweep"]
    for lr, loss in final_losses.items():
        expected = float(reference[f"{lr:g}"]["final_loss"])
        if abs(loss - expected) > 1e-6:
            raise RuntimeError(f"lr={lr}: loss={loss} != archived {expected}")

    font = _font(16)
    small = _font(13)
    step_order = list(frames)
    canvas_w = len(LR_GRID) * CELL
    canvas_h = LABEL_H + CELL + 24
    images: list[Image.Image] = []
    for step in step_order:
        canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 4), f"iter {step:03d}  |  lr grid (offline replay)", font=small, fill=(31, 58, 95))
        for col, (lr, img) in enumerate(zip(LR_GRID, frames[step])):
            x = col * CELL
            draw.text((x + 8, LABEL_H - 22), f"lr={lr:g}", font=font, fill=(42, 157, 143))
            canvas.paste(img, (x, LABEL_H))
        images.append(canvas)

    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=380,
        loop=0,
        optimize=False,
    )
    print(f"wrote {out} ({len(images)} frames, {canvas_w}x{canvas_h})")
    print("final losses:", final_losses)


if __name__ == "__main__":
    main()
