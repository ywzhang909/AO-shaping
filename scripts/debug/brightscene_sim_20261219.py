"""亮背景/过曝区误检的仿真复现与门控验证（离线，不开相机、不依赖 Qt）。

目的
----
真实素材没有含亮区/过曝的蚊虫实拍（``datasets/`` 权威 AVI 背景 max=16、
``bright_frac=0``），亮区误检无法用实拍验证。本脚本改用仿真：以暗底真实统计
（灰度约 3、σ≈1）为底，注入**尺寸与真实伪影相当**（5–64 px，未超 ``max_dim``）
的亮/饱和小块，复现「亮区自身被当成目标」，再验证新增门控把它压到 0，同时
真蚊虫命中率不下降。

为什么是「小块」而不是「大亮区」
--------------------------------
实测发现：面积超过 ``max_dim=64`` 的整块亮区（>64 px 一边）在
``_detections_from_mask`` 里会因 ``w>max_dim or h>max_dim`` 直接丢弃，天然不报。
**真正会误检的是 ≤64 px 的亮/饱和小块**（灯点、反光、眩光斑），所以本脚本用
小块构造，这才是故障所在。

诊断（已实测确认的三个误检子例）
--------------------------------
现唯一的亮背景防御判的是**背景图** ``B`` 的 ``max/median >= bg_bright_max=240``，
只覆盖「亮区拍背景时已在场」。以下三种都绕过它并被报成目标：

1. 亮/饱和小块**晚于背景出现**（灯亮、眩光进入视场）：``B`` 处暗 → ``headroom≈255``
   → ``D=I-B`` 大 → 检出；``bg_patch`` 暗，门控不触发。实测 val=200–255、5–25 px
   的块全部报为检测，饱和块 score=1.0。
2. 背景「较亮但 <240」（如 180–200）：过 ``bg_bright_max``，帧亮度升过背景把
   ``D`` 顶高 → 检出（实测 180→235 score 0.843；200→255 score 1.0）。
3. 饱和块边缘环：饱和核 ``headroom<=headroom_min`` → 不检出，但环上 ``D`` 大 →
   检出成弧/环。

修复方向：在**帧自身**的亮度/饱和上判，不只信背景。真蚊虫在暗底上 ``I`` 中等
（峰值 ~60，非饱和）；亮区伪影帧亮度逼近/等于饱和阈值。

真值
----
合成时记录每个注入蚊虫的 ``(cx, cy)``，命中半径 6 px（与 detector 的
``truth_centroids`` 口径一致）。亮区误检数 = 落在「亮区 bbox」内、又不命中任何
真值的检测——即「本不该出现、由亮区引起」的检测。

用法
----
    .\\.venv\\Scripts\\python.exe scripts\\debug\\brightscene_sim_20261219.py --tag before
    .\\.venv\\Scripts\\python.exe scripts\\debug\\brightscene_sim_20261219.py --tag after
    # 消融：
    ... --tag abl_supported_only
    ... --tag abl_brightness_only

输出写到 ``data/debug/brightscene_sim_20261219/<tag>.json``；脚本只报数据。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ao_shaping.gui.mosquito_tracker.detector import (
    DetectionConfig,
    build_background,
    detect,
    with_bg_frames,
)

HIT_RADIUS = 6.0
SHAPE = (240, 320)  # (H, W)
BG_SEED0 = 1000
N_BG = 20


def _base_frame(value: int = 3, seed: int = 0) -> np.ndarray:
    """暗底 + 轻微传感器噪声，模拟真实低照度背景（灰度≈3，σ≈1）。"""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, SHAPE)
    return np.clip(value + noise, 0, 255).astype(np.uint8)


def _draw_mosquito(img: np.ndarray, cx: int, cy: int, peak: int = 60) -> None:
    """9×9 高斯亮点（真目标尺度，峰值 ~60，非饱和）。"""
    r, sig = 4, 1.8
    for yy in range(cy - r, cy + r + 1):
        for xx in range(cx - r, cx + r + 1):
            v = int(round(math.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2)) / (2 * sig * sig)) * peak))
            img[yy, xx] = max(int(img[yy, xx]), v)


def _draw_block(
    img: np.ndarray, cx: int, cy: int, half: int, value: int, soft: int = 0
) -> None:
    """以 (cx,cy) 为中心、边长 2·half+1 的亮方块；``soft>0`` 时外扩 soft 像素软过渡。"""
    rr = half + soft
    for yy in range(cy - rr, cy + rr + 1):
        for xx in range(cx - rr, cx + rr + 1):
            if not (0 <= yy < SHAPE[0] and 0 <= xx < SHAPE[1]):
                continue
            d = max(abs(xx - cx), abs(yy - cy))
            if d <= half:
                img[yy, xx] = max(int(img[yy, xx]), value)
            elif soft > 0 and d <= rr:
                frac = (rr - d) / (soft + 1.0)
                img[yy, xx] = min(255, int(round(img[yy, xx] + frac * (value - img[yy, xx]))))


# --------------------------------------------------------------------------- #
# 场景：build(bg_dark, frame_base, amp) -> (frame, truth, bright_box)
# bg_dark 是「无亮区」的暗底，用作冻结背景；frame_base 是当前帧底。
# --------------------------------------------------------------------------- #
@dataclass
class Scene:
    name: str
    build: Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, list, tuple | None]]
    flicker_amps: tuple[float, ...] = (0.0,)


def _s_clean(bg_dark, fb, amp):
    img = fb.copy()
    _draw_mosquito(img, 160, 120, 60)
    return img, [(160, 120)], None


def _s_static_block200(bg_dark, fb, amp):
    img = fb.copy()
    _draw_block(img, 160, 120, 8, 200)
    return img, [], (152, 112, 168, 128)


def _s_static_block230(bg_dark, fb, amp):
    img = fb.copy()
    _draw_block(img, 160, 120, 10, 230)
    return img, [], (150, 110, 170, 130)


def _s_saturated_soft(bg_dark, fb, amp):
    img = fb.copy()
    _draw_block(img, 160, 120, 9, 255, soft=4)
    return img, [], (147, 107, 173, 133)


def _s_saturated_hard(bg_dark, fb, amp):
    img = fb.copy()
    _draw_block(img, 160, 120, 9, 255, soft=0)
    return img, [], (151, 111, 169, 129)


def _s_flicker(bg_dark, fb, amp):
    # 背景「较亮但 <240」的块在拍背景时就已在场（180），帧亮度随 amp 升到饱和附近。
    # 这里 bg_dark 已带上 180 块（由 _evaluate 特制），我们只把当前块抬到 235·(1+amp)。
    img = fb.copy()
    val = min(255, int(round(235 * (1.0 + amp))))
    _draw_block(img, 160, 120, 5, val)
    return img, [], (155, 115, 165, 125)


def _s_edge_mosquito(bg_dark, fb, amp):
    # 亮块（215）软边，蚊虫落在软边过渡外侧，不重叠
    img = fb.copy()
    _draw_block(img, 120, 120, 7, 215, soft=5)
    _draw_mosquito(img, 150, 120, 60)
    return img, [(150, 120)], (108, 108, 132, 132)


def _s_next_to_sat(bg_dark, fb, amp):
    # 饱和块紧贴蚊虫，蚊虫单独成连通域
    img = fb.copy()
    _draw_block(img, 120, 120, 7, 255, soft=0)
    _draw_mosquito(img, 150, 120, 60)
    return img, [(150, 120)], (113, 113, 127, 127)


SCENES: list[Scene] = [
    Scene("clean", _s_clean),
    Scene("static_block200", _s_static_block200),
    Scene("static_block230", _s_static_block230),
    Scene("saturated_soft", _s_saturated_soft),
    Scene("saturated_hard", _s_saturated_hard),
    Scene("flicker", _s_flicker, flicker_amps=(0.0, 0.03, 0.08, 0.15, 0.30)),
    Scene("edge_mosquito", _s_edge_mosquito),
    Scene("next_to_sat", _s_next_to_sat),
]
BRIGHT_SCENES = ["static_block200", "static_block230", "saturated_soft", "saturated_hard", "flicker"]


def _hits_truth(cx: float, cy: float, truth: list[tuple[int, int]]) -> bool:
    return any(math.hypot(cx - tx, cy - ty) <= HIT_RADIUS for tx, ty in truth)


def _in_box(cx: float, cy: float, box: tuple[int, int, int, int] | None) -> bool:
    if box is None:
        return False
    x0, y0, x1, y1 = box
    return x0 <= cx <= x1 and y0 <= cy <= y1


def _evaluate_scene(scene: Scene, cfg: DetectionConfig) -> dict:
    bg_dark = build_background([_base_frame(seed=BG_SEED0 + i) for i in range(N_BG)])
    # flicker 场景：背景里已有 180 的块（拍背景时在场），帧再抬亮。
    if scene.name == "flicker":
        bgs = []
        for i in range(N_BG):
            f = _base_frame(seed=BG_SEED0 + i)
            _draw_block(f, 160, 120, 5, 180)
            bgs.append(f)
        bg = build_background(bgs)
    else:
        bg = bg_dark

    rows = []
    for amp in scene.flicker_amps:
        fb = _base_frame(seed=42)
        frame, truth, box = scene.build(bg_dark, fb, amp)
        dets = detect(frame, bg, cfg)
        bright_fp = 0
        other_fp = 0
        matched: set[tuple[int, int]] = set()
        for d in dets:
            if _hits_truth(d.cx, d.cy, truth):
                matched.add(min(truth, key=lambda t: math.hypot(d.cx - t[0], d.cy - t[1])))
                matched = {tuple(t) for t in matched}
            elif _in_box(d.cx, d.cy, box):
                bright_fp += 1
            else:
                other_fp += 1
        rows.append(
            {
                "amp": amp,
                "n_det": len(dets),
                "bright_fp": bright_fp,
                "other_fp": other_fp,
                "truth": len(truth),
                "truth_hit": len(matched),
            }
        )
    n = len(rows)
    total_bright_fp = sum(r["bright_fp"] for r in rows)
    total_other_fp = sum(r["other_fp"] for r in rows)
    total_truth = sum(r["truth"] for r in rows)
    total_hit = sum(r["truth_hit"] for r in rows)
    return {
        "scene": scene.name,
        "n_frames": n,
        "frames": rows,
        "bright_fp_per_frame": round(total_bright_fp / n, 3),
        "other_fp_per_frame": round(total_other_fp / n, 3),
        "truth_hit_rate": round(total_hit / total_truth, 3) if total_truth else None,
    }


def run(cfg: DetectionConfig, tag: str) -> dict:
    reports = [_evaluate_scene(s, cfg) for s in SCENES]
    by = {r["scene"]: r for r in reports}
    mean_bright_fp = round(
        sum(by[s]["bright_fp_per_frame"] for s in BRIGHT_SCENES) / len(BRIGHT_SCENES), 3
    )
    return {
        "tag": tag,
        "config": {
            "bg_bright_max": cfg.bg_bright_max,
            "frame_bright_max": getattr(cfg, "frame_bright_max", None),
            "frame_saturated_frac": getattr(cfg, "frame_saturated_frac", None),
        },
        "scenes": reports,
        "summary": {
            "mean_bright_fp_per_frame": mean_bright_fp,
            "clean_hit_rate": by["clean"]["truth_hit_rate"],
            "edge_mosquito_hit_rate": by["edge_mosquito"]["truth_hit_rate"],
            "next_to_sat_hit_rate": by["next_to_sat"]["truth_hit_rate"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--disable-bright-gate", action="store_true",
                    help="强制关闭帧亮度门控（改前/消融对照）")
    ap.add_argument("--ablate", choices=["none", "brightness_only", "saturated_only"], default="none")
    args = ap.parse_args()

    cfg = with_bg_frames(DetectionConfig(), N_BG)
    if args.disable_bright_gate:
        if hasattr(cfg, "frame_bright_max"):
            cfg = replace(cfg, frame_bright_max=255)
        if hasattr(cfg, "frame_saturated_frac"):
            cfg = replace(cfg, frame_saturated_frac=1.01)  # 永不触发
    if args.ablate == "brightness_only":
        if hasattr(cfg, "frame_saturated_frac"):
            cfg = replace(cfg, frame_saturated_frac=1.01)
    if args.ablate == "saturated_only":
        if hasattr(cfg, "frame_bright_max"):
            cfg = replace(cfg, frame_bright_max=255)

    report = run(cfg, args.tag)
    out_dir = REPO / "data" / "debug" / "brightscene_sim_20261219"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.tag}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(f"[{args.tag}] -> {out}")
    print(
        f"  mean_bright_fp/frame={s['mean_bright_fp_per_frame']}  "
        f"clean_hit={s['clean_hit_rate']}  edge_hit={s['edge_mosquito_hit_rate']}  "
        f"next_to_sat_hit={s['next_to_sat_hit_rate']}"
    )
    for r in report["scenes"]:
        print(
            f"  {r['scene']:<18} bright_fp={r['bright_fp_per_frame']:<5} "
            f"other_fp={r['other_fp_per_frame']:<5} truth_hit={r['truth_hit_rate']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
