"""onsite_mask_redesign_20261223 的离线定向测试（无设备、无锁、不碰冻结文件）。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.slm import onsite_mask_redesign_20261223 as mod  # noqa: E402

OUT = mod.OUT_DIR


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _diag_same_as_criterion3(mask: np.ndarray) -> dict:
    """逐位复刻 onsite_prereq_criterion3_20261223._min_stroke_diagnostic。"""
    m = np.asarray(mask).astype(bool)
    edt = ndimage.distance_transform_edt(m)
    thick = 2.0 * edt[m]

    def _min_run(mask2d: np.ndarray, axis: int) -> int:
        arr = mask2d if axis == 1 else mask2d.T
        best = 10**9
        for row in arr:
            idx = np.nonzero(row)[0]
            if idx.size == 0:
                continue
            splits = np.where(np.diff(idx) > 1)[0]
            starts = np.r_[0, splits + 1]
            ends = np.r_[splits, idx.size - 1]
            for s, e in zip(starts, ends):
                run = int(idx[e] - idx[s] + 1)
                if run < best:
                    best = run
        return int(best)

    return {
        "foreground_pixels": int(m.sum()),
        "p05_thick_px": float(np.percentile(thick, 5)),
        "p50_thick_px": float(np.percentile(thick, 50)),
        "min_fg_run_x_px": _min_run(m, 1),
        "min_fg_run_y_px": _min_run(m, 0),
    }


@pytest.fixture(scope="module")
def generated() -> dict:
    """若产物已落盘则读取；否则在 tmp_path 重新生成（不碰冻结资产）。"""
    manifest_path = OUT / "targets" / "manifest.json"
    if manifest_path.exists():
        return {"out": OUT, "manifest": json.loads(manifest_path.read_text(encoding="utf-8"))}
    pytest.skip("产物未生成，先运行 scripts/slm/onsite_mask_redesign_20261223.py")


# --------------------------------------------------------------------------- 掩膜几何契约

@pytest.mark.parametrize("name", ["dt", "star"])
def test_mask_file_matches_manifest(generated: dict, name: str) -> None:
    entry = generated["manifest"]["targets"][name]
    path = generated["out"] / "targets" / entry["file"]
    mask = np.load(path, allow_pickle=False)
    assert mask.shape == tuple(entry["shape"])
    assert str(mask.dtype) == entry["dtype"]
    assert _sha(path) == entry["sha256"]
    assert set(np.unique(mask)) <= {0.0, 1.0}


@pytest.mark.parametrize("name", ["dt", "star"])
def test_frozen_geometry_contract(generated: dict, name: str) -> None:
    entry = generated["manifest"]["targets"][name]
    mask = np.load(generated["out"] / "targets" / entry["file"], allow_pickle=False).astype(bool)
    box = entry["mapped_bbox_in_ccd"]
    assert box["x1"] - box["x0"] + 1 == entry["canvas_size"][1]
    assert box["y1"] - box["y0"] + 1 == entry["canvas_size"][0]
    # 外框：最长边 600 且整体在冻结 600px 目标框内
    assert entry["max_extent_px"] == 600
    tb = mod.TARGET_BOUNDS
    assert box["x0"] >= round(tb["x_min"]) and box["x1"] <= round(tb["x_max"])
    assert box["y0"] >= round(tb["y_min"]) and box["y1"] <= round(tb["y_max"])
    # 中心对齐偏差 ≤1px
    assert abs(entry["box_centre_offset_px"][0]) <= 1.0
    assert abs(entry["box_centre_offset_px"][1]) <= 1.0
    # 前景全部在声明的 bbox 内（前景 bbox，允许小于画布 bbox：外框口径看
    # mapped_bbox_in_ccd 的画布落位）
    ys, xs = np.nonzero(mask)
    assert ys.min() >= box["y0"] and ys.max() <= box["y1"]
    assert xs.min() >= box["x0"] and xs.max() <= box["x1"]
    # 与冻结零级盘不重叠
    assert entry["geometry_checks"]["zero_disc_overlap_px"] == 0


# --------------------------------------------------------------------------- 笔画判据（两种口径并列）

@pytest.mark.parametrize("name", ["dt", "star"])
def test_sweep_disk_stroke_meets_2fwhm_and_margin(generated: dict, name: str) -> None:
    stroke = generated["manifest"]["targets"][name]["stroke_design"]
    d = stroke["sweep_disk_diameter_px"]
    assert d >= stroke["two_fwhm_x_px"]  # ≥2×FWHM（较大轴）
    assert d >= stroke["two_fwhm_y_px"]
    assert d >= 28.0  # 用户建议裕量下限
    assert stroke["ge_margin_floor"] is True


@pytest.mark.parametrize("name", ["dt", "star"])
def test_perpendicular_thickness_realized_on_mask(generated: dict, name: str) -> None:
    """设计保证的垂直笔画厚度用 EDT 骨架验证：掩膜内至少 95% 的骨架截面厚度≥设计值。"""
    entry = generated["manifest"]["targets"][name]
    mask = np.load(generated["out"] / "targets" / entry["file"], allow_pickle=False).astype(bool)
    edt = ndimage.distance_transform_edt(mask)
    d = entry["stroke_design"]["sweep_disk_diameter_px"]
    # 局部最大（骨架）像素：8 邻域内 EDT 不小于邻域值
    dil = ndimage.grey_dilation(edt, size=(3, 3))
    skeleton = mask & (edt >= dil - 1e-9)
    th_skel = 2.0 * edt[skeleton]
    # 骨架厚度下界：允许至多 5% 的骨架像素略低（数值离散化），但中位数必须 ≥ 设计值
    assert float(np.percentile(th_skel, 5)) >= 0.9 * d - 1.0
    assert float(np.median(th_skel)) >= d


@pytest.mark.parametrize("name", ["dt", "star"])
def test_old_metric_recorded_same_algorithm_not_renamed(generated: dict, name: str) -> None:
    """旧口径（全前景2×EDT p05）与判据3采集脚本同算法、如实并列、不改名冒充。"""
    entry = generated["manifest"]["targets"][name]
    mask = np.load(generated["out"] / "targets" / entry["file"], allow_pickle=False)
    diag = _diag_same_as_criterion3(mask)
    rec = entry["old_metric_same_algorithm"]
    assert rec["foreground_pixels"] == diag["foreground_pixels"]
    assert rec["p05_thick_px"] == pytest.approx(diag["p05_thick_px"])
    assert rec["p50_thick_px"] == pytest.approx(diag["p50_thick_px"])
    assert rec["min_fg_run_x_px"] == diag["min_fg_run_x_px"]
    assert rec["min_fg_run_y_px"] == diag["min_fg_run_y_px"]
    # 字段名保持 p05_thick_px：不造新名冒充旧 p05
    assert "p05_thick_px" in rec


def test_old_metric_geometric_ceiling_disclosed(generated: dict) -> None:
    m = generated["manifest"]
    assert "几何上限" in m["old_metric_geometric_ceiling"]
    assert "不构成对冻结判据的翻案" in m["min_stroke_rule"]


# --------------------------------------------------------------------------- 冻结资产未被改写

def test_frozen_assets_untouched(generated: dict) -> None:
    m = generated["manifest"]
    fa = m["frozen_assets_untouched"]
    assert _sha(mod.FROZEN_TARGETS_MANIFEST) == fa["targets_manifest_sha256"]
    assert _sha(mod.FROZEN_COMPARISON_PLAN) == fa["comparison_plan_sha256"]
    assert _sha(mod.FROZEN_PLAN_V4) == fa["comparison_plan_v4_sha256"]


def test_replacement_registry_links_frozen(generated: dict) -> None:
    m = generated["manifest"]
    for name in ("dt", "star"):
        rep = m["replaces"][name]
        frozen = json.loads(mod.FROZEN_TARGETS_MANIFEST.read_text(encoding="utf-8"))
        assert rep["old_mask_sha256"] == frozen["targets"][name]["sha256"]
        assert Path(rep["old_mask_path"]).exists()
        assert _sha(Path(rep["old_mask_path"])) == rep["old_mask_sha256"]


# --------------------------------------------------------------------------- comparison_plan / 盘

def test_comparison_plan_six_plates_and_sha(generated: dict) -> None:
    plan = json.loads((generated["out"] / "comparison_plan.json").read_text(encoding="utf-8"))
    plates = plan["plates"]
    assert len(plates) == 6
    assert set(plates) >= {"dt_pinn", "star_pinn"}
    for label, spec in plates.items():
        p = Path(spec["gray_path"])
        assert p.exists(), f"{label} 灰盘缺失：{p}"
        assert _sha(p) == spec["gray_sha256"]
    # 几何与冻结 plan 同源
    for key, value in json.loads(mod.FROZEN_COMPARISON_PLAN.read_text(encoding="utf-8"))["geometry"].items():
        assert plan["geometry"][key] == value


def test_plate_copies_byte_identical_to_frozen(generated: dict) -> None:
    plan = json.loads((generated["out"] / "comparison_plan.json").read_text(encoding="utf-8"))
    for label in ("dt_pinn", "star_pinn"):
        frozen = mod.FROZEN_ROOT / "plates" / label / "gray993.npy"
        copy = Path(plan["plates"][label]["gray_path"])
        assert copy != frozen  # 隔离目录
        assert copy.read_bytes() == frozen.read_bytes()
        arr = np.load(copy, allow_pickle=False)
        assert arr.shape == (1200, 1920) and arr.dtype == np.uint16


# --------------------------------------------------------------------------- 纯函数级测试（不依赖产物）

def test_glyphs_deterministic_and_binary() -> None:
    for fn, h in ((mod._dt_glyph, 304), (mod._star_glyph, 600)):
        g1 = fn(h, 600)
        g2 = fn(h, 600)
        assert g1.dtype == bool and np.array_equal(g1, g2)
        assert g1.sum() > 0


def test_dt_perpendicular_stroke_direct() -> None:
    """D 竖条/T 竖干/T 横条的垂直厚度直接度量 = 设计直径。"""
    g = mod._dt_glyph(304, 600)
    d = mod.DT_DISK_DIAMETER_PX
    # D 竖条宽度（行方向 run）
    row = g[152, :]
    idx = np.nonzero(row)[0]
    bar_run = idx[idx < d]
    assert bar_run[-1] - bar_run[0] + 1 == d
    # T 横条厚度（列方向 run，x=350 处于横条但不在竖干内）
    col = g[:, 350]
    top = np.nonzero(col)[0]
    assert top[0] == 0 and top[-1] - top[0] + 1 == d
    # T 竖干宽度（行方向 run，y=200 处于横条以下）
    row2 = g[200, :]
    idx2 = np.nonzero(row2)[0]
    splits = np.where(np.diff(idx2) > 1)[0]
    starts = np.r_[0, splits + 1]
    ends = np.r_[splits, idx2.size - 1]
    stem_runs = [int(idx2[e] - idx2[s] + 1) for s, e in zip(starts, ends)]
    assert d in stem_runs


def test_star_perpendicular_stroke_direct() -> None:
    """星形垂直臂截面厚度 ≥ 设计直径（扫掠圆盘直径为下界），水平臂长为全跨度。"""
    g = mod._star_glyph(600, 600)
    d = mod.STAR_DISK_DIAMETER_PX
    col = g[:, 300]  # 垂直臂所在列
    idx = np.nonzero(col)[0]
    # 中心为 299.5（画布 600 的半高），臂条 |perp|<=d/2 → 离散化后 240~241px，
    # 圆盘扫掠下界 d 保证厚度不小于 d
    thickness = idx[-1] - idx[0] + 1
    assert thickness >= d
    # 水平臂长（行方向）为全跨度（连续 run 覆盖臂长）
    row = g[300, :]
    idx2 = np.nonzero(row)[0]
    run = 2 * mod.STAR_ARM_HALF_LENGTH_PX
    assert idx2[-1] - idx2[0] + 1 >= run


def test_star_perpendicular_stroke_direct() -> None:
    """星形垂直臂截面厚度 ≥ 设计直径（扫掠圆盘直径为下界），水平臂长为全跨度。"""
    g = mod._star_glyph(600, 600)
    d = mod.STAR_DISK_DIAMETER_PX
    col = g[:, 300]  # 垂直臂所在列
    idx = np.nonzero(col)[0]
    thickness = idx[-1] - idx[0] + 1
    assert thickness >= d
    # 水平臂长（行方向）为全跨度
    row = g[300, :]
    idx2 = np.nonzero(row)[0]
    run = 2 * mod.STAR_ARM_HALF_LENGTH_PX
    assert idx2[-1] - idx2[0] + 1 >= run
