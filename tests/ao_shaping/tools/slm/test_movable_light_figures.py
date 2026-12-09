"""``diffraction_efficiency.movable_light_figures`` 的特征化网（#205 第 198 批①）。

拆分前钉形：``render_annotated_figure`` 是纯渲染（matplotlib Agg），它的可观测
行为 = 写出的 PNG 之外的一切「图上画了什么」。本文件把渲染出的 figure 归一化成
artist 树 JSON（标题 / 标签文字与位置 / 圆·矩窗口几何 / extent·cmap·PowerNorm /
色标 / 汇总表逐格文字与底色 / 三行图注），与内嵌金表逐字节比对。口径同 196 批
``load_dll`` 绑定金表、197 批 ``probe_flags`` 字面量金表：**先钉住现状**，之后的
逐字外提（helper 拆分）不允许挪动一个字符；像素本身不钉（跨环境字体回退会漂，
tools 分片日志里的 DejaVu 缺字告警即此因）。

合成采集与 ``test_movable_light.py`` 同一构造口径（帧值 = 已知亮点 + 常数圆盘），
但**故意逐字复制而非跨测试模块导入**：金表的稳定性要求这份输入被冻结，别人改
``test_movable_light.py`` 的 builder 不应让本文件假红。

重定基线（仅在**有意**改渲染口径时）：``AO_MLFIG_GOLDEN_UPDATE=<路径>`` 把新
dump 写到该路径并跳过断言，人工核对 diff 后回灌金表——沿用仓库
``AO_PROBE_HELP_UPDATE`` / ``AO_SQUARE_CHAR_UPDATE`` 的 opt-in 惯例。
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.colors as mplcolors
import numpy as np
import pytest

from ao_shaping.tools.slm.calibration.diffraction_efficiency import (
    movable_light_figures as ml_fig,
)
from ao_shaping.tools.slm.calibration.diffraction_efficiency.capture import (
    read_capture,
)
from ao_shaping.tools.slm.calibration.diffraction_efficiency.movable_light import (
    analyze_movable_light,
)

# ------------------------------------------------------------------ 合成采集
# 逐字复制自 test_movable_light.py（见模块 docstring 的冻结理由）。
SHAPE = (200, 200)
ZERO_CENTER = (100, 100)
PLUS_CENTER = (100, 115)
TARGET_CENTER = (85, 100)
R0, R1, SIDE = 12.0, 10.0, 6.0
SEP, TOL, EXCLUDE = 15.0, 4.0, 8.0
FLAT_AMP = 1000
SHAPE_ZERO_AMP = 700
SHAPE_TARGET_AMP = 300
BLAZE_PLUS_AMP = 1000
DISC_VALUE = 100
DISC_RADIUS = 7

SECTIONS = [
    ("flat_pre", "flat_pre"),
    ("blaze_grating", "blaze"),
    ("shaping_target", "shaping"),
    ("dark", "dark"),
    ("flat_mid", "flat_mid"),
    ("blaze_grating", "blaze"),
    ("shaping_target", "shaping"),
    ("flat_post", "flat_post"),
]


def _disc_pixels(center: tuple[int, int], radius: int) -> list[tuple[int, int]]:
    return [
        (row, col)
        for row in range(SHAPE[0])
        for col in range(SHAPE[1])
        if (row - center[0]) ** 2 + (col - center[1]) ** 2 <= radius * radius
    ]


def _frame(role: str) -> np.ndarray:
    image = np.zeros(SHAPE, dtype=np.uint16)
    if role.startswith("flat"):
        image[ZERO_CENTER] = FLAT_AMP
    elif role == "shaping":
        image[ZERO_CENTER] = SHAPE_ZERO_AMP
        image[TARGET_CENTER] = SHAPE_TARGET_AMP
    elif role == "blaze":
        for row, col in _disc_pixels(ZERO_CENTER, DISC_RADIUS):
            image[row, col] = DISC_VALUE
        image[PLUS_CENTER] = BLAZE_PLUS_AMP
    return image


def _plus_flux() -> tuple[float, float]:
    zero_pixels = _disc_pixels(ZERO_CENTER, DISC_RADIUS)
    inside = [
        (row, col)
        for row, col in zero_pixels
        if (row - PLUS_CENTER[0]) ** 2 + (col - PLUS_CENTER[1]) ** 2 <= R1 * R1
    ]
    return BLAZE_PLUS_AMP + DISC_VALUE * len(inside), DISC_VALUE * float(len(inside))


def _write_capture(root: Path) -> tuple[Path, Path]:
    raw = root / "raw"
    raw.mkdir(parents=True)
    entries: list[dict[str, object]] = []
    for index in range(16):
        base_id, role = SECTIONS[index % 8]
        frame_id = base_id if index < 8 else f"{base_id}_r2"
        entries.append(
            {
                "schema": "efficiency-match-capture-journal/v1",
                "id": frame_id,
                "frame_index": index,
                "timestamp_utc": f"2026-01-01T00:00:{index:02d}+00:00",
                "exposure_ms": 0.04,
                "saturated_pixels": 0,
            }
        )
        path = raw / f"{index:04d}_{frame_id}.npy"
        if role == "dark":
            np.save(path, np.zeros(SHAPE, dtype=np.uint16))
        else:
            np.save(path, _frame(role))
    journal_lines = "\n".join(json.dumps(e, ensure_ascii=False) for e in entries)
    (root / "journal.jsonl").write_text(journal_lines + "\n", encoding="utf-8")
    config = {
        "schema": "efficiency-match-capture-config/v1",
        "exposure": {"requested_ms": 0.04, "readback_ms": 0.04},
        "dark_source": "capture",
        "roi_frozen": {
            "r0_px": R0,
            "r1_px": R1,
            "side_px": SIDE,
            "separation_seed_px": SEP,
            "separation_search_px": TOL,
            "zero_order_exclusion_px": EXCLUDE,
        },
    }
    (root / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    g1, _g1_in = _plus_flux()
    analysis = {
        "delta_rc": [TARGET_CENTER[0] - ZERO_CENTER[0], 0.0],
        "photometry": {
            "f0_mean": float(FLAT_AMP),
            "s0_offaxis_mean": 0.0,
            "f0_pass": {"1": float(FLAT_AMP), "2": float(FLAT_AMP)},
        },
        "frames": [
            {
                "role": "shaping",
                "b_zero": float(SHAPE_ZERO_AMP),
                "s": float(SHAPE_TARGET_AMP),
            }
            for _ in range(4)
        ],
        "passes": [
            {
                "pass": pass_index,
                "c_pass": [float(ZERO_CENTER[0]), float(ZERO_CENTER[1])],
                "eta_d": [g1 / FLAT_AMP, g1 / FLAT_AMP],
            }
            for pass_index in (1, 2)
        ],
    }
    analysis_path = root / "analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return root, analysis_path


# ---------------------------------------------------------------- 归一化 dump
def _hex(value: Any) -> str:
    return mplcolors.to_hex(value, keep_alpha=True)


def _round(value: float) -> float:
    return round(float(value), 4)


def _patch_info(patch: Any) -> list[Any]:
    kind = type(patch).__name__
    geo: dict[str, Any] = {}
    if kind == "Circle":
        geo = {
            "center": [_round(patch.center[0]), _round(patch.center[1])],
            "radius": _round(patch.get_radius()),
        }
    elif kind == "Rectangle":
        xy = patch.get_xy()
        geo = {
            "xy": [_round(xy[0]), _round(xy[1])],
            "w": _round(patch.get_width()),
            "h": _round(patch.get_height()),
        }
    return [
        kind,
        geo,
        _hex(patch.get_edgecolor()),
        _hex(patch.get_facecolor()),
        str(patch.get_linestyle()),
        _round(patch.get_linewidth()),
        _round(patch.get_zorder()),
    ]


def _text_info(text: Any) -> list[Any]:
    pos = text.get_position()
    return [
        type(text).__name__,
        text.get_text(),
        _round(pos[0]),
        _round(pos[1]),
        _hex(text.get_color()),
    ]


def _image_info(image: Any) -> dict[str, Any]:
    norm = image.norm
    return {
        "extent": [_round(v) for v in image.get_extent()],
        "cmap": image.get_cmap().name,
        "norm": [type(norm).__name__, _round(norm.gamma), _round(norm.vmin), _round(norm.vmax)],
        "interpolation": image.get_interpolation(),
    }


def _table_info(table: Any) -> list[Any]:
    cells = []
    for (row, col), cell in table.get_celld().items():
        text = cell.get_text()
        cells.append(
            [
                row,
                col,
                text.get_text(),
                _hex(cell.get_facecolor()),
                _hex(cell.get_edgecolor()),
                _round(cell.get_linewidth()),
                _hex(text.get_color()),
                str(text.get_fontweight()),
            ]
        )
    return cells


def dump_figure(fig: Any) -> dict[str, Any]:
    """figure → 可 JSON 序列化的 artist 树（渲染行为的完整可观测面）。"""
    axes_dump = []
    for ax in fig.axes:
        axes_dump.append(
            {
                "title": ax.get_title(),
                "xlabel": ax.get_xlabel(),
                "ylabel": ax.get_ylabel(),
                "texts": [_text_info(t) for t in ax.texts],
                "patches": [_patch_info(p) for p in ax.patches],
                "images": [_image_info(im) for im in ax.images],
                "tables": [_table_info(tb) for tb in ax.tables],
            }
        )
    return {
        "suptitle": fig.get_suptitle(),
        "fig_texts": [_text_info(t) for t in fig.texts],
        "axes": axes_dump,
    }


def _render_with_fig(tmp_path: Path) -> tuple[Any, Path, Any]:
    """渲染合成报告；拦下 ``plt.close`` 让 figure 在断言时仍然可查。"""
    capture_dir, analysis_path = _write_capture(tmp_path / "capture")
    report = analyze_movable_light(capture_dir, analysis_path)
    captured: list[Any] = []
    original_close = ml_fig.plt.close
    ml_fig.plt.close = captured.append
    try:
        out = ml_fig.render_annotated_figure(
            report, tmp_path / "out" / "fig.png", report_json_name="movable_light.json"
        )
    finally:
        ml_fig.plt.close = original_close
    assert len(captured) == 1, "渲染应当恰好关闭一个 figure"
    return captured[0], out, report


def test_render_annotated_figure_artist_tree_golden(tmp_path: Path) -> None:
    """图 3 的 artist 树与内嵌金表逐字节一致（拆分前后不许挪一个字符）。"""
    fig, out, _report = _render_with_fig(tmp_path)
    try:
        assert out == tmp_path / "out" / "fig.png", "返回实际写出的路径"
        assert out.exists() and out.stat().st_size > 0, "PNG 必须落盘且非空"
        dump = json.dumps(dump_figure(fig), ensure_ascii=False, indent=1)
        update = os.environ.get("AO_MLFIG_GOLDEN_UPDATE")
        if update:
            Path(update).write_text(dump, encoding="utf-8")
            return
        assert dump == GOLDEN_DUMP
    finally:
        fig.clf()


def test_render_annotated_figure_requires_dark(tmp_path: Path) -> None:
    """无暗帧的采集直接响亮失败，不静默按 0 处理。"""
    capture_dir, analysis_path = _write_capture(tmp_path / "capture")
    report = analyze_movable_light(capture_dir, analysis_path)
    capture = replace(read_capture(capture_dir), dark=None)
    with pytest.raises(ValueError, match="缺暗帧"):
        ml_fig.render_annotated_figure(report, tmp_path / "fig.png", capture=capture)


def test_render_annotated_figure_frame_pairing_is_strict(tmp_path: Path) -> None:
    """帧与报告逐帧配对：少一帧必须报错，而不是错位画到隔壁帧上。"""
    capture_dir, analysis_path = _write_capture(tmp_path / "capture")
    report = analyze_movable_light(capture_dir, analysis_path)
    capture = read_capture(capture_dir)
    short = replace(capture, frames=capture.frames[:-1])
    with pytest.raises(ValueError, match="zip"):
        ml_fig.render_annotated_figure(report, tmp_path / "fig.png", capture=short)


# ------------------------------------------------------------------ 内嵌金表
# 首版由 AO_MLFIG_GOLDEN_UPDATE 在 CI 同构容器（ao-shaping-test:cpu）里生成。
GOLDEN_DUMP = r'''{
 "suptitle": "图 3  实拍帧上的搬出光计算位置与数量（离轴 P=32，0.04 ms，2026-11-28 06:59–07:00 UTC）",
 "fig_texts": [
  [
   "Text",
   "图 3  实拍帧上的搬出光计算位置与数量（离轴 P=32，0.04 ms，2026-11-28 06:59–07:00 UTC）",
   0.5,
   0.977,
   "#1f3a5fff"
  ],
  [
   "Text",
   "三块窗均由采集前冻结阈值给出：r0=12 px 圆盘（cyan 虚线，圆心为该帧细化质心或该轮 c_pass）、目标框 side=6.0 px（lime，中心 = c_pass + Δrc，Δrc=[-15.0000000, 0]）、+1 级窗 r1=10 px（橙实线，圆心 = find_order_peaks 的 +1 级峰）。",
   0.012,
   0.052,
   "#6e7b80ff"
  ],
  [
   "Text",
   "8 项聚合重算与 analysis.json 逐项相等（相对容差 1e-6），任一不符即退出码 1 且不出图；暗减 np.clip(image − dark, 0, None)；窗口交叠量化写入同目录 movable_light.json。",
   0.012,
   0.028,
   "#6e7b80ff"
  ],
  [
   "Text",
   "读图注意：(c) 中橙圆与零级窗圆心距仅 15.0–15.0 px（< r0+r1 = 22 px），两窗相交；+1 窗内 47.37% 的通量（均值 900 counts）落在零级盘内，闪耀帧零级窗本身仍有 1490.00% × F0。去掉交叠后的干净 +1 窗上限 1,000.00（100.00% × F0）小于 R（30.00% × F0），故 R/M0 = 15.79% 不能读成「可搬光里搬走的比例」。",
   0.012,
   0.01,
   "#6e7b80ff"
  ]
 ],
 "axes": [
  {
   "title": "(a) 平相位实拍帧：零级窗给出 F0",
   "xlabel": "col px",
   "ylabel": "row px",
   "texts": [
    [
     "Text",
     "零级窗 r0=12 px\nF0 = 1,000.00",
     0.02,
     0.98,
     "#00c2d1ff"
    ],
    [
     "Text",
     "目标框 side=6.0 px\nS0 = 0.00",
     0.02,
     0.34,
     "#8ce000ff"
    ],
    [
     "Annotation",
     "",
     0.28,
     0.9,
     "#000000ff"
    ],
    [
     "Annotation",
     "",
     0.3,
     0.3,
     "#000000ff"
    ]
   ],
   "patches": [
    [
     "Circle",
     {
      "center": [
       100.0,
       100.0
      ],
      "radius": 12.0
     },
     "#00c2d1ff",
     "#1f77b400",
     "--",
     1.6,
     6.0
    ],
    [
     "Rectangle",
     {
      "xy": [
       97.0,
       82.0
      ],
      "w": 6.0,
      "h": 6.0
     },
     "#8ce000ff",
     "#1f77b400",
     "solid",
     1.6,
     6.0
    ]
   ],
   "images": [
    {
     "extent": [
      0.0,
      460.0,
      460.0,
      0.0
     ],
     "cmap": "inferno",
     "norm": [
      "PowerNorm",
      0.35,
      0.0,
      1000.0
     ],
     "interpolation": "nearest"
    }
   ],
   "tables": []
  },
  {
   "title": "(b) 整形实拍帧（P=32）：搬出量 R = F0 − G0",
   "xlabel": "col px",
   "ylabel": "row px",
   "texts": [
    [
     "Text",
     "同一零级窗 r0=12 px\nG0 = 700.00",
     0.02,
     0.98,
     "#00c2d1ff"
    ],
    [
     "Text",
     "R 搬出零级 = 300.00\n= 30.00% × F0",
     0.02,
     0.34,
     "#e8a33dff"
    ],
    [
     "Text",
     "目标框内 S = 300.00\nΔS = S − S0 = 300.00\n= 30.00% × F0",
     0.52,
     0.98,
     "#8ce000ff"
    ],
    [
     "Annotation",
     "",
     0.26,
     0.9,
     "#000000ff"
    ],
    [
     "Annotation",
     "",
     0.3,
     0.3,
     "#000000ff"
    ]
   ],
   "patches": [
    [
     "Circle",
     {
      "center": [
       100.0,
       100.0
      ],
      "radius": 12.0
     },
     "#00c2d1ff",
     "#1f77b400",
     "--",
     1.6,
     6.0
    ],
    [
     "Rectangle",
     {
      "xy": [
       97.0,
       82.0
      ],
      "w": 6.0,
      "h": 6.0
     },
     "#8ce000ff",
     "#1f77b400",
     "solid",
     1.6,
     6.0
    ]
   ],
   "images": [
    {
     "extent": [
      0.0,
      460.0,
      460.0,
      0.0
     ],
     "cmap": "inferno",
     "norm": [
      "PowerNorm",
      0.35,
      0.0,
      1000.0
     ],
     "interpolation": "nearest"
    }
   ],
   "tables": []
  },
  {
   "title": "(c) 闪耀光栅实拍帧：+1 级窗给出可搬光 M0",
   "xlabel": "col px",
   "ylabel": "row px",
   "texts": [
    [
     "Text",
     "+1 级窗 r1=10 px\nM0 = G1 四帧均值\n= 1,900.00\n= 190.00% × F0",
     0.02,
     0.98,
     "#e8a33dff"
    ],
    [
     "Text",
     "R / M0 = 30.00% / 190.00%\n= 15.79%",
     0.02,
     0.34,
     "#1f3a5fff"
    ],
    [
     "Text",
     "注意：橙圆与零级窗相交（圆心距 15–15 px < 22 px）\n+1 窗内 47.37% 通量落在零级盘内\n干净 +1 窗上限 1,000（100.00% × F0）",
     0.42,
     0.3,
     "#b33b2eff"
    ],
    [
     "Annotation",
     "",
     0.34,
     0.6,
     "#000000ff"
    ]
   ],
   "patches": [
    [
     "Circle",
     {
      "center": [
       100.0,
       100.0
      ],
      "radius": 12.0
     },
     "#00c2d1ff",
     "#1f77b400",
     "--",
     1.6,
     6.0
    ],
    [
     "Rectangle",
     {
      "xy": [
       97.0,
       82.0
      ],
      "w": 6.0,
      "h": 6.0
     },
     "#8ce000ff",
     "#1f77b400",
     "solid",
     1.6,
     6.0
    ],
    [
     "Circle",
     {
      "center": [
       115.0,
       100.0
      ],
      "radius": 10.0
     },
     "#e8a33dff",
     "#1f77b400",
     "solid",
     1.8,
     7.0
    ]
   ],
   "images": [
    {
     "extent": [
      0.0,
      460.0,
      460.0,
      0.0
     ],
     "cmap": "inferno",
     "norm": [
      "PowerNorm",
      0.35,
      0.0,
      1000.0
     ],
     "interpolation": "nearest"
    }
   ],
   "tables": []
  },
  {
   "title": "(d) 六块窗的数量（6 帧平相位 / 4 帧整形、闪耀 均值）",
   "xlabel": "",
   "ylabel": "",
   "texts": [
    [
     "Text",
     "R / M0 = 30.00% ÷ 190.00% = 15.79%\n分母 M0 与分子 R 是两块不同窗口，相除不是能量守恒式",
     0.5,
     0.1,
     "#1f3a5fff"
    ]
   ],
   "patches": [],
   "images": [],
   "tables": [
    [
     [
      1,
      0,
      "零级窗 r0=12",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      1,
      1,
      "F0（平相位）",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      1,
      2,
      "1,000.00",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      1,
      3,
      "100.00%",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      2,
      0,
      "零级窗 r0=12",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      2,
      1,
      "G0（整形）",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      2,
      2,
      "700.00",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      2,
      3,
      "70.00%",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      3,
      0,
      "R = F0 − G0",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      3,
      1,
      "搬出零级量",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      3,
      2,
      "300.00",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      3,
      3,
      "30.00%",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      4,
      0,
      "目标框 6.0",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      4,
      1,
      "S0（平相位）",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      4,
      2,
      "0.00",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      4,
      3,
      "0.00%",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      5,
      0,
      "目标框 6.0",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      5,
      1,
      "S（整形）",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      5,
      2,
      "300.00",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      5,
      3,
      "30.00%",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      6,
      0,
      "ΔS = S − S0",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      6,
      1,
      "落进目标框",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      6,
      2,
      "300.00",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      6,
      3,
      "30.00%",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      7,
      0,
      "+1 级窗 r1=10",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      7,
      1,
      "M0（闪耀）",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      7,
      2,
      "1,900.00",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      7,
      3,
      "190.00%",
      "#fdf3e3ff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      8,
      0,
      "R / M0",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      8,
      1,
      "可搬光里被搬出",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      8,
      2,
      "15.79%",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      8,
      3,
      "15.79%（ΔS/M0）",
      "#ffffffff",
      "#c9d2d6ff",
      0.6,
      "#000000ff",
      "normal"
     ],
     [
      0,
      0,
      "窗（位置）",
      "#eaf0f3ff",
      "#c9d2d6ff",
      0.6,
      "#1f3a5fff",
      "bold"
     ],
     [
      0,
      1,
      "量",
      "#eaf0f3ff",
      "#c9d2d6ff",
      0.6,
      "#1f3a5fff",
      "bold"
     ],
     [
      0,
      2,
      "counts",
      "#eaf0f3ff",
      "#c9d2d6ff",
      0.6,
      "#1f3a5fff",
      "bold"
     ],
     [
      0,
      3,
      "占 F0",
      "#eaf0f3ff",
      "#c9d2d6ff",
      0.6,
      "#1f3a5fff",
      "bold"
     ]
    ]
   ]
  }
 ]
}'''
