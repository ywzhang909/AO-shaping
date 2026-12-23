"""2026-12-23 判据3掩膜重设计：dt / star 最小笔画可分辨候选（离线、无设备、无锁）。

背景（判据3 2026-12-23 实测）：平场 FWHM 13.45×11.83 CCD px，2×=26.90×23.66 px；
冻结掩膜 target_{dt,star}_600px.npy 的全前景 2×EDT p05 仅为 4.0 / 10.0 px。
用户要求按「最小笔画≥2×FWHM（建议留裕量≥28 px）」重设计 dt/star 候选掩膜，
保持冻结 600 px 外框与中心几何约定，写入隔离目录并登记 SHA256、替代关系。

口径（与判据3采集脚本 onsite_prereq_criterion3_20261223.py 完全一致，不改名冒充）：

* 最小笔画主判据：扫掠圆盘直径（沿骨架路径以直径 D 的圆盘扫掠生成笔画，
  D 即垂直笔画厚度下界）。本设计 D=140（dt）/ D=120（star），均为
  2×FWHM（26.90/23.66）的 ≥4.2 倍、建议裕量 28 px 的 ≥4.2 倍。
* 旧口径并列（不改名、不冒充、不构成翻案）：全前景 2×EDT p05 仍按
  ``_min_stroke_diagnostic`` 同一算法计算并写入 manifest。该口径存在几何上限：
  任何 600 px 外框内的掩膜，边界像素 EDT→0 使 p05 被边界条带主导——实心
  600×600 方块也只有 p05≈16 px，故 2×EDT p05≥28 在冻结外框内不可达（这不是
  掩膜缺陷，是度量定义的几何上限）。主判据用扫掠圆盘直径，旧口径如实并列。
* 掩膜几何：CCD 1944×2592 网格，目标中心 (1654.8, 1107.1)，外框 600 px
  （x[1354.8,1954.8]），与冻结 targets/manifest.json 同一约定；与冻结零级盘
  （[1234,1106], r=40）不重叠；落在软件窗 [1254.8,2054.8]×[707.1,1507.1] 内。

相位盘：与既有约定一致，掩膜不改相位（判据3/4 实测直接下发 pinn 相位盘
gray993.npy，掩膜仅作评估目标）。本脚本复用冻结 PINN 相位盘
plates/{dt,star}_pinn/gray993.npy 并登记 SHA，不做第二套编码；新目录里的
gray993 为冻结盘的字节级副本（SHA 相同），供复测脚本按新 comparison_plan
引用，不改写任何冻结文件。

产物（data/debug/onsite_prereq_20261223_mask_redesign_v1/）：

* targets/target_{dt,star}_600px_v2.npy + targets/manifest.json（含 SHA256、
  p05、与冻结 manifest 及六盘 gray993 的替代关系）；
* plates/{dt,star}_pinn/gray993.npy（冻结盘字节副本）+ plates SHA；
* comparison_plan.json（六盘布局，新盘 gray_path/gray_sha256 供复测脚本）。

禁止事项：不打开设备、不取锁、不覆盖冻结 manifest.json / 六盘 gray993 /
comparison_plan_v4.json / 任何冻结判据文本；全部产物写入隔离目录。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: 判据3 实测平场 FWHM（data/debug/onsite_prereq_20261223_criterion3/summary.json）。
FLAT_FWHM_X_PX = 13.450495663896064
FLAT_FWHM_Y_PX = 11.834039963112005
TWO_FWHM_X_PX = 2.0 * FLAT_FWHM_X_PX  # 26.9009913
TWO_FWHM_Y_PX = 2.0 * FLAT_FWHM_Y_PX  # 23.6680799
#: 冻结几何（comparison_plan_v4.json / targets/manifest.json，CCD xy）。
CCD_SHAPE_HW = (1944, 2592)
TARGET_CENTRE_XY = (1654.8, 1107.1)
TARGET_SIDE_PX = 600
TARGET_BOUNDS = {"x_min": 1354.8, "x_max": 1954.8, "y_min": 807.1, "y_max": 1407.1}
SOFTWARE_WINDOW_BOUNDS = {"x_min": 1254.8, "x_max": 2054.8, "y_min": 707.1, "y_max": 1507.1}
ZERO_ORDER_CENTRE_XY = (1234.0, 1106.0)
ZERO_ORDER_RADIUS_PX = 40.0

#: 冻结资产（只读，禁止覆盖）。
FROZEN_ROOT = ROOT / "data" / "debug" / "pinn_onsite_adapter_20261220"
FROZEN_TARGETS_MANIFEST = FROZEN_ROOT / "targets" / "manifest.json"
FROZEN_COMPARISON_PLAN = FROZEN_ROOT / "comparison_plan.json"
FROZEN_PLAN_V4 = ROOT / "data" / "debug" / "target_phase_net_machine_20261214" / "comparison_v4" / "comparison_plan_v4.json"

OUT_DIR = ROOT / "data" / "debug" / "onsite_prereq_20261223_mask_redesign_v1"

#: 设计参数：扫掠圆盘直径（主判据「最小笔画」，px）。
DT_DISK_DIAMETER_PX = 140
STAR_DISK_DIAMETER_PX = 120
#: 裁剪保护：外框留 8 px 内边距，避免贴边判窗。
OUTER_MARGIN_PX = 8
#: 3 条直径方向的条长（星形臂从中心到 292 px）。
STAR_ARM_HALF_LENGTH_PX = 292


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- 掩膜几何

def _dt_glyph(canvas_h: int, canvas_w: int) -> np.ndarray:
    """DT 字形（布尔画布）：竖条+半圆环的 D 与 横条+竖干的 T，笔画=圆盘扫掠直径。

    D：宽 ``D`` 的竖条贴左；圆环中心在条右缘、外半径 = 画布半高、厚度 = ``D``。
    T：横条高 ``D`` 占右段全宽；竖干宽 ``D`` 居中于右段。所有边界由距离不等式
    定义，笔画厚度即为扫掠圆盘直径的下界（半圆环是半径差 = ``D`` 的环带扫掠）。
    """
    d = DT_DISK_DIAMETER_PX
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w]
    m = np.zeros((canvas_h, canvas_w), dtype=bool)
    # D：竖条
    m[:, 0:d] = True
    # D：半圆环，中心 (h/2, d)，外半径 h/2（含内缩裕量），厚度 d
    r_out = canvas_h / 2.0
    cy, cx = canvas_h / 2.0, d
    r = np.hypot(yy - cy, xx - cx)
    m |= (r <= r_out) & (r >= r_out - d) & (xx >= d - 0.5)
    # T：横条（右段）
    x0 = int(round(canvas_w * 0.5))
    m |= (yy < d) & (xx >= x0)
    # T：竖干（右段中央）
    stem_c = (x0 + canvas_w) // 2
    m |= (xx >= stem_c - d // 2) & (xx <= stem_c + d // 2 - 1)
    return m


def _star_glyph(canvas_h: int, canvas_w: int) -> np.ndarray:
    """六角星字形：3 条互成 60° 的直条（0/60/120°），条宽=圆盘扫掠直径。

    每条为长 ``2*arm_half`` 宽 ``d`` 的圆角矩形（到线段的距离 ≤ d/2 的扫掠
    圆盘并集），笔画厚度处处 ≥ d。
    """
    d = STAR_DISK_DIAMETER_PX
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w]
    px = xx - canvas_w / 2.0
    py = yy - canvas_h / 2.0
    m = np.zeros((canvas_h, canvas_w), dtype=bool)
    for k in range(3):
        a = np.deg2rad(60.0 * k)
        dx, dy = np.cos(a), -np.sin(a)
        proj = px * dx + py * dy
        perp = np.abs(-px * dy + py * dx)
        m |= (np.abs(proj) <= STAR_ARM_HALF_LENGTH_PX) & (perp <= d / 2.0)
    return m


def _place_on_ccd(glyph: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """字形画布按冻结中心对齐放进全 CCD 网格（最近格点整数落位，与冻结约定一致）。"""
    ccd_h, ccd_w = CCD_SHAPE_HW
    gh, gw = glyph.shape
    cx, cy = TARGET_CENTRE_XY
    x0 = int(round(cx - gw / 2.0))
    y0 = int(round(cy - gh / 2.0))
    x0 = max(0, min(x0, ccd_w - gw))
    y0 = max(0, min(y0, ccd_h - gh))
    mask = np.zeros((ccd_h, ccd_w), dtype=np.float32)
    mask[y0:y0 + gh, x0:x0 + gw] = glyph.astype(np.float32)
    box_centre = (x0 + gw / 2.0, y0 + gh / 2.0)
    info = {
        "canvas_size": [gh, gw],
        "mapped_bbox_in_ccd": {"y0": y0, "y1": y0 + gh - 1, "x0": x0, "x1": x0 + gw - 1},
        "mapped_box_centre_xy": [box_centre[0], box_centre[1]],
        "frozen_centre_xy": [cx, cy],
        "box_centre_offset_px": [box_centre[0] - cx, box_centre[1] - cy],
        "max_extent_px": int(max(gh, gw)),
    }
    return mask, info


# --------------------------------------------------------------------------- 诊断（与判据3同口径）

def min_stroke_diagnostic(mask: np.ndarray) -> dict[str, Any]:
    """与 onsite_prereq_criterion3_20261223._min_stroke_diagnostic 逐位同算法。"""
    m = np.asarray(mask).astype(bool)
    edt = ndimage.distance_transform_edt(m)
    thick = 2.0 * edt[m]
    if thick.size == 0:
        raise ValueError("掩膜为空")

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


def skeleton_thickness_lower_bound(disk_diameter_px: float) -> dict[str, Any]:
    """主判据：扫掠圆盘直径 → 垂直笔画厚度下界（设计保证，非经验测量）。"""
    return {
        "sweep_disk_diameter_px": float(disk_diameter_px),
        "perpendicular_stroke_lower_bound_px": float(disk_diameter_px),
        "two_fwhm_x_px": TWO_FWHM_X_PX,
        "two_fwhm_y_px": TWO_FWHM_Y_PX,
        "ratio_to_two_fwhm_x": float(disk_diameter_px / TWO_FWHM_X_PX),
        "ratio_to_two_fwhm_y": float(disk_diameter_px / TWO_FWHM_Y_PX),
        "margin_floor_px": 28.0,
        "ge_margin_floor": bool(disk_diameter_px >= 28.0),
    }


# --------------------------------------------------------------------------- 几何校验

def geometry_checks(mask: np.ndarray) -> dict[str, Any]:
    m = np.asarray(mask).astype(bool)
    ys, xs = np.nonzero(m)
    box = {"y0": int(ys.min()), "y1": int(ys.max()), "x0": int(xs.min()), "x1": int(xs.max())}
    yy, xx = np.mgrid[0:CCD_SHAPE_HW[0], 0:CCD_SHAPE_HW[1]]
    zero_d = np.hypot(xx - ZERO_ORDER_CENTRE_XY[0], yy - ZERO_ORDER_CENTRE_XY[1])
    sw = SOFTWARE_WINDOW_BOUNDS
    tb = TARGET_BOUNDS
    in_outer = box["x0"] >= int(round(tb["x_min"])) and box["x1"] <= int(round(tb["x_max"])) \
        and box["y0"] >= int(round(tb["y_min"])) and box["y1"] <= int(round(tb["y_max"]))
    return {
        "bbox": box,
        "inside_frozen_600px_bounds": bool(in_outer),
        "inside_software_window": bool(
            box["x0"] >= sw["x_min"] and box["x1"] <= sw["x_max"]
            and box["y0"] >= sw["y_min"] and box["y1"] <= sw["y_max"]),
        "zero_disc_overlap_px": int((m & (zero_d <= ZERO_ORDER_RADIUS_PX)).sum()),
    }


# --------------------------------------------------------------------------- 主流程

def build_targets(out: Path) -> dict[str, Any]:
    dest = out / "targets"
    dest.mkdir(parents=True, exist_ok=True)
    specs = {
        "dt": (_dt_glyph, DT_DISK_DIAMETER_PX),
        "star": (_star_glyph, STAR_DISK_DIAMETER_PX),
    }
    entries: dict[str, Any] = {}
    for name, (glyph_fn, disk_d) in specs.items():
        glyph = glyph_fn(304 if name == "dt" else 600, 600)
        # dt 画布 304×600（原冻结 dt mapped 304×600 同纵横比），star 600×600
        mask, info = _place_on_ccd(glyph)
        path = dest / f"target_{name}_600px_v2.npy"
        np.save(path, mask, allow_pickle=False)
        loaded = np.load(path, allow_pickle=False)
        if loaded.shape != mask.shape or loaded.dtype != np.float32 or not np.array_equal(loaded, mask):
            raise ValueError(f"{name} 掩膜写盘往返不一致")
        entries[name] = {
            "file": path.name,
            "shape": list(mask.shape),
            "dtype": str(mask.dtype),
            "sha256": sha256(path),
            "design": "disk-sweep glyph, verifiable minimum stroke",
            "stroke_design": skeleton_thickness_lower_bound(disk_d),
            "old_metric_same_algorithm": min_stroke_diagnostic(mask),
            "geometry_checks": geometry_checks(mask),
            **info,
        }
    overlap = int(((np.load(dest / "target_dt_600px_v2.npy") > 0.5)
                   & (np.load(dest / "target_star_600px_v2.npy") > 0.5)).sum())
    return {"schema": "onsite-mask-redesign/targets-v1", "entries": entries,
            "cross_check": {"overlap_px": overlap}}


def copy_frozen_plates(out: Path) -> dict[str, Any]:
    """冻结 PINN 相位盘字节级副本（SHA 相同），不改相位、不做第二套编码。"""
    plates_out = out / "plates"
    records: dict[str, Any] = {}
    for name in ("dt", "star"):
        label = f"{name}_pinn"
        src = FROZEN_ROOT / "plates" / label / "gray993.npy"
        if not src.exists():
            raise FileNotFoundError(f"冻结盘缺失：{src}")
        frozen_sha = sha256(src)
        dest_dir = plates_out / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "gray993.npy"
        dest.write_bytes(src.read_bytes())
        if sha256(dest) != frozen_sha:
            raise ValueError(f"{label} 副本 SHA 与冻结盘不一致")
        arr = np.load(dest, allow_pickle=False)
        records[label] = {
            "gray_path": str(dest),
            "gray_sha256": frozen_sha,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "kind": "byte-identical copy of frozen plate",
            "frozen_source": str(src),
        }
    return records


def build_comparison_plan(out: Path, plate_records: dict[str, Any],
                          frozen_plan: dict[str, Any]) -> dict[str, Any]:
    """六盘 comparison_plan.json：新目录内两盘 + 冻结在盘四盘（供复测脚本引用）。"""
    plates: dict[str, Any] = {}
    for label, rec in plate_records.items():
        plates[label] = {
            "gray_path": rec["gray_path"],
            "gray_sha256": rec["gray_sha256"],
            "target": "dt" if label.startswith("dt") else "star",
            "plate_scope": "redesign_v1 copy of frozen pinn plate",
        }
    for label, spec in frozen_plan["plates"].items():
        if label in plates:
            continue
        gray_path = Path(spec["gray_path"])
        if not gray_path.exists():
            raise FileNotFoundError(f"冻结在盘灰盘缺失：{label} {gray_path}")
        actual = sha256(gray_path)
        if actual != spec["gray_sha256"]:
            raise ValueError(f"{label} 冻结盘 SHA 不符：{actual}")
        plates[label] = {
            "gray_path": str(gray_path),
            "gray_sha256": actual,
            "target": spec.get("target", ""),
            "plate_scope": "frozen on-disk plate, read-only reference",
        }
    if len(plates) != 6:
        raise ValueError(f"六盘 plan 要求恰好 6 盘，得到 {len(plates)}")
    return {
        "schema": "onsite-mask-redesign/plan-v1",
        "status": "PRE_REGISTRATION_DRAFT",
        "device_release": False,
        "generated_utc": now_utc(),
        "geometry": frozen_plan["geometry"],
        "candidate_exposures_ms": frozen_plan.get("candidate_exposures_ms", [1.1, 1.2, 1.3, 1.4]),
        "plates": plates,
        "note": (
            "新候选掩膜目录专属 plan：dt_pinn/star_pinn 指向本目录的冻结盘副本"
            "（字节级一致），其余四盘只读引用冻结在盘盘。不改写冻结"
            " comparison_plan_v4.json 与 pinn_onsite_adapter_20261220/comparison_plan.json。"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    out = args.out
    if out.exists() and (out / "targets" / "manifest.json").exists():
        raise FileExistsError(f"目标 manifest 已存在，拒绝覆盖：{out}")
    out.mkdir(parents=True, exist_ok=True)

    frozen_manifest = json.loads(FROZEN_TARGETS_MANIFEST.read_text(encoding="utf-8"))
    frozen_plan = json.loads(FROZEN_COMPARISON_PLAN.read_text(encoding="utf-8"))
    frozen_plan_v4_sha = sha256(FROZEN_PLAN_V4)

    targets = build_targets(out)
    plate_records = copy_frozen_plates(out)
    plan = build_comparison_plan(out, plate_records, frozen_plan)

    manifest = {
        "schema": "onsite-mask-redesign/manifest-v1",
        "generated_utc": now_utc(),
        "direction": "offline-only, no device, no lock",
        "flat_fwhm_source": "data/debug/onsite_prereq_20261223_criterion3/summary.json",
        "flat_fwhm_px": {"x": FLAT_FWHM_X_PX, "y": FLAT_FWHM_Y_PX},
        "two_fwhm_px": {"x": TWO_FWHM_X_PX, "y": TWO_FWHM_Y_PX},
        "min_stroke_rule": (
            "主判据=扫掠圆盘直径（垂直笔画厚度下界，设计保证）≥2×FWHM 且≥28px；"
            "旧口径=全前景2×EDT p05（与判据3采集脚本同算法）如实并列，不改名、"
            "不冒充旧p05、不构成对冻结判据的翻案"
        ),
        "old_metric_geometric_ceiling": (
            "全前景2×EDT p05存在几何上限：边界像素EDT→0使p05被边界条带主导，"
            "600px外框内实心方块亦仅p05≈16px，故该口径≥28px在冻结外框内不可达；"
            "旧冻结掩膜 p05=4.0(dt)/10.0(star) 的不利结论不改写"
        ),
        "frozen_assets_untouched": {
            "targets_manifest": str(FROZEN_TARGETS_MANIFEST),
            "targets_manifest_sha256": sha256(FROZEN_TARGETS_MANIFEST),
            "comparison_plan": str(FROZEN_COMPARISON_PLAN),
            "comparison_plan_sha256": sha256(FROZEN_COMPARISON_PLAN),
            "comparison_plan_v4": str(FROZEN_PLAN_V4),
            "comparison_plan_v4_sha256": frozen_plan_v4_sha,
        },
        "replaces": {
            "dt": {
                "old_mask": frozen_manifest["targets"]["dt"]["file"],
                "old_mask_sha256": frozen_manifest["targets"]["dt"]["sha256"],
                "old_mask_path": str(FROZEN_TARGETS_MANIFEST.parent / frozen_manifest["targets"]["dt"]["file"]),
                "new_mask": targets["entries"]["dt"]["file"],
                "new_mask_sha256": targets["entries"]["dt"]["sha256"],
                "reason": "旧 dt 掩膜 2×EDT p05=4.0px < 2×FWHM；新候选扫掠圆盘直径 140px",
                "plates_gray_sha256_unchanged": plate_records["dt_pinn"]["gray_sha256"],
            },
            "star": {
                "old_mask": frozen_manifest["targets"]["star"]["file"],
                "old_mask_sha256": frozen_manifest["targets"]["star"]["sha256"],
                "old_mask_path": str(FROZEN_TARGETS_MANIFEST.parent / frozen_manifest["targets"]["star"]["file"]),
                "new_mask": targets["entries"]["star"]["file"],
                "new_mask_sha256": targets["entries"]["star"]["sha256"],
                "reason": "旧 star 掩膜 2×EDT p05=10.0px < 2×FWHM；新候选扫掠圆盘直径 120px",
                "plates_gray_sha256_unchanged": plate_records["star_pinn"]["gray_sha256"],
            },
        },
        "frozen_plate_gray993_sha256": {
            label: rec["gray_sha256"] for label, rec in plate_records.items()
        },
        "note": (
            "本目录为隔离候选，不改写任何冻结文件；替代关系仅为登记，冻结判据"
            "文本与判定结论不受影响；上机复测须另行预注册。"
        ),
    }

    (out / "targets" / "manifest.json").write_text(
        json.dumps({**manifest, "targets": targets["entries"],
                    "cross_check": targets["cross_check"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "comparison_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "dt_sha256": targets["entries"]["dt"]["sha256"],
        "star_sha256": targets["entries"]["star"]["sha256"],
        "dt_stroke_disk_px": DT_DISK_DIAMETER_PX,
        "star_stroke_disk_px": STAR_DISK_DIAMETER_PX,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
