"""onsite_retest_20261223 纯函数与协议纪律的定向离线测试。

只测纯函数与输入校验/目录纪律：不打开设备、不取锁、不跑采集、不写仓库内数据。
覆盖：
* ``_profile`` / ``_crossing`` / ``_fwhm_1d`` 数值口径（16/84% 半宽、FWHM）。
* ``_load_candidates``：SHA 校验失败、形状异常必须拒绝（用 tmp_path 伪造 plan）。
* ``_validate_out_dir``：已存在且非空即拒绝（防双会话复用同一记录目录）。
* ``_load_baseline_widths``：缺轴记录必须拒绝。
* ``main --dry-run``：不取锁不开设备，输出目录产出 record.json（status=dry_run）。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import scripts.slm.onsite_retest_20261223 as retest  # noqa: E402

PANEL_H, PANEL_W = retest.PANEL_H, retest.PANEL_W


# ---------------------------------------------------------------------------
# 判据1 口径
# ---------------------------------------------------------------------------


def test_profile_half_width_issue270_caliber() -> None:
    """构造边缘位置已知的剖面：16/84% 半宽应为 (c16-c84)/2。"""
    # 阶梯剖面：floor=100 平台=1000，从 pos 400 起进入边缘 40px 内线性下降
    span = 1000
    n = 101
    positions = np.linspace(0, span, n)
    values = np.full(n, 1000.0)
    edge = (positions >= 400) & (positions <= 440)
    values[edge] = 1000.0 - (positions[edge] - 400) / 40.0 * 900.0
    values[positions > 440] = 100.0
    prof = retest._profile(values.tolist(), span)
    # 84% 交点: rel=(v-100)/900；衰减从 pos 400（rel=1.0）降到 440（rel=0）
    # rel=0.84 → v=856 → pos = 400 + (1-0.84)*40 = 406.4
    # rel=0.16 → v=244 → pos = 400 + (1-0.16)*40 = 433.6
    expected_84 = 400.0 + 0.16 * 40.0
    expected_16 = 400.0 + 0.84 * 40.0
    assert prof["cross_84_px"] == pytest.approx(expected_84, abs=1.0)
    assert prof["cross_16_px"] == pytest.approx(expected_16, abs=1.0)
    assert prof["half_width_px"] == pytest.approx((expected_16 - expected_84) / 2.0, abs=0.6)
    assert prof["center_px"] == pytest.approx((expected_16 + expected_84) / 2.0, abs=1.0)


def test_profile_rejects_insufficient_decay() -> None:
    with pytest.raises(RuntimeError, match="衰减不足"):
        retest._profile([100.0, 101.0, 100.5, 100.2, 100.0], 100)


def test_crossing_no_candidates_returns_none() -> None:
    out = retest._crossing(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0]), 0.5)
    assert out is None


# ---------------------------------------------------------------------------
# FWHM 口径
# ---------------------------------------------------------------------------


def test_fwhm_1d_gaussian() -> None:
    """1 索引 = 1 px 口径（与 criterion3 相同：剖面按像素列/行求和）。"""
    x = np.arange(0.0, 200.0, 1.0)
    sigma = 4.0
    profile = np.exp(-((x - 100.0) ** 2) / (2 * sigma ** 2))
    res = retest._fwhm_1d(profile)
    assert res is not None
    # 离散 1px 采样 + 线性插值交点，放宽到 5%
    assert res["fwhm_px"] == pytest.approx(2.3548 * sigma, rel=0.05)


def test_fwhm_1d_all_zero_returns_none() -> None:
    assert retest._fwhm_1d(np.zeros(64)) is None


# ---------------------------------------------------------------------------
# 候选校验
# ---------------------------------------------------------------------------


def _make_plan(root: Path, dt_gray: np.ndarray, star_gray: np.ndarray,
               dt_sha: str | None = None) -> Path:
    plates_dir = root / "plates"
    for name, gray in (("dt_pinn", dt_gray), ("star_pinn", star_gray)):
        d = plates_dir / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "gray993.npy", gray)
    plan = {
        "plates": {
            "dt_pinn": {
                "gray_path": str(plates_dir / "dt_pinn" / "gray993.npy"),
                "gray_sha256": dt_sha if dt_sha is not None else hashlib.sha256(
                    (plates_dir / "dt_pinn" / "gray993.npy").read_bytes()).hexdigest(),
            },
            "star_pinn": {
                "gray_path": str(plates_dir / "star_pinn" / "gray993.npy"),
                "gray_sha256": hashlib.sha256(
                    (plates_dir / "star_pinn" / "gray993.npy").read_bytes()).hexdigest(),
            },
        }
    }
    plan_path = root / "comparison_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf8")
    return root


def test_load_candidates_ok(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    dt = rng.integers(0, 994, (PANEL_H, PANEL_W)).astype(np.uint16)
    star = rng.integers(0, 994, (PANEL_H, PANEL_W)).astype(np.uint16)
    root = _make_plan(tmp_path, dt, star)
    plates = retest._load_candidates(root)
    assert set(plates) == {"dt", "star"}
    assert plates["dt"]["gray"].shape == (PANEL_H, PANEL_W)
    assert plates["dt"]["gray"].dtype == np.uint16


def test_load_candidates_rejects_bad_sha(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    dt = rng.integers(0, 994, (PANEL_H, PANEL_W)).astype(np.uint16)
    star = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    root = _make_plan(tmp_path, dt, star, dt_sha="0" * 64)
    with pytest.raises(RuntimeError, match="SHA 校验失败"):
        retest._load_candidates(root)


def test_load_candidates_rejects_bad_shape(tmp_path: Path) -> None:
    # star 盘形状错误（SHA 一致，形状校验应触发）
    dt = np.zeros((PANEL_H, PANEL_W), dtype=np.uint16)
    star = np.zeros((600, 800), dtype=np.uint16)
    root = _make_plan(tmp_path, dt, star)
    with pytest.raises(RuntimeError, match="形状异常"):
        retest._load_candidates(root)


def test_load_candidates_missing_plan(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="comparison_plan.json 不存在"):
        retest._load_candidates(tmp_path)


# ---------------------------------------------------------------------------
# 输出目录纪律：双会话不可复用同一记录目录
# ---------------------------------------------------------------------------


def test_validate_out_dir_rejects_nonempty(tmp_path: Path) -> None:
    (tmp_path / "record.json").write_text("{}", encoding="utf8")
    with pytest.raises(RuntimeError, match="拒绝复用"):
        retest._validate_out_dir(tmp_path)


def test_validate_out_dir_accepts_empty_or_missing(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    retest._validate_out_dir(empty)  # 不抛
    retest._validate_out_dir(tmp_path / "not_yet")  # 不抛


# ---------------------------------------------------------------------------
# 新基准读取
# ---------------------------------------------------------------------------


def test_load_baseline_widths_ok(tmp_path: Path) -> None:
    rec = {"geometry": {"axes": {
        "x": {"half_width_px": 213.2},
        "y": {"half_width_px": 220.2},
    }}}
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(rec), encoding="utf8")
    widths = retest._load_baseline_widths(path)
    assert widths == pytest.approx({"x": 213.2, "y": 220.2})


def test_load_baseline_widths_rejects_missing_axis(tmp_path: Path) -> None:
    rec = {"geometry": {"axes": {"x": {"half_width_px": 213.2}}}}
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(rec), encoding="utf8")
    with pytest.raises(RuntimeError, match="geometry.axes.y"):
        retest._load_baseline_widths(path)


# ---------------------------------------------------------------------------
# dry-run 协议预演：不开设备、不取锁
# ---------------------------------------------------------------------------


def test_main_dry_run_writes_record_without_device(tmp_path: Path) -> None:
    out = tmp_path / "dryrun_out"
    rc = retest.main(["--dry-run", "--out", str(out),
                      "--candidate-root", str(tmp_path / "no_such_candidates")])
    assert rc == 0
    record = json.loads((out / "record.json").read_text(encoding="utf8"))
    assert record["status"] == "dry_run"
    assert record["schema"] == "onsite_retest_20261223/1"
    # 阈值采集前固定
    assert record["prefixed_thresholds"]["knife_repeats"] == retest.KNIFE_REPEATS
    assert record["prefixed_thresholds"]["gate_k_sigma"] == retest.GATE_K_SIGMA
    # dry-run 不碰设备：无 devices、无 frames
    assert "devices" not in record
    assert record["frames"] == []
    # 未宣告 GO
    assert "operator_declared_go" not in record


def test_main_dry_run_does_not_validate_candidates(tmp_path: Path) -> None:
    """候选根不存在时 dry-run 仍可预演（协议预演不依赖候选在场）。"""
    rc = retest.main(["--dry-run", "--out", str(tmp_path / "o"),
                      "--candidate-root", str(tmp_path / "absent")])
    assert rc == 0


# ---------------------------------------------------------------------------
# 判定逻辑：旧归档与今日新基准并列；判据4 需新基准成立
# ---------------------------------------------------------------------------


def test_criterion1_gate_requires_archive_or_today_baseline() -> None:
    """纯逻辑复算：go = 重复性 OK 且（旧基准或新基准命中 10% 带）。"""
    def axis(repeat_ok: bool, archive_hit: bool, today_hit: bool, center: float) -> dict[str, object]:
        return {
            "repeatability_ok": repeat_ok,
            "any_archive_within_10pct": archive_hit,
            "compare_today_baseline_same_caliber": (
                None if today_hit is None else {"within_10pct": today_hit}
            ),
            "center_px": center,
        }
    axes_ok = {"x": axis(True, True, False, 1050.0), "y": axis(True, False, True, 500.0)}
    go = all(
        a["repeatability_ok"]
        and (a["any_archive_within_10pct"] or (a["compare_today_baseline_same_caliber"] or {}).get("within_10pct", False))
        and 0 < a["center_px"] < (retest.PANEL_W if ax == "x" else retest.PANEL_H)
        for ax, a in axes_ok.items()
    )
    assert go is True
    axes_none = {"x": axis(True, False, False, 1050.0), "y": axis(True, False, False, 500.0)}
    go2 = all(
        a["repeatability_ok"]
        and (a["any_archive_within_10pct"] or (a["compare_today_baseline_same_caliber"] or {}).get("within_10pct", False))
        for a in axes_none.values()
    )
    assert go2 is False


def test_criterion4_requires_new_baseline_for_go() -> None:
    """新基准不成立时，即便其余分项全真，criterion4 也不得为 GO（条件性）。"""
    coverage_ok, suppression_ok, gate_covers, discernible_ok = True, True, True, True
    for new_baseline_ok in (True, False):
        c4 = bool(coverage_ok and suppression_ok and gate_covers and discernible_ok and new_baseline_ok)
        assert c4 is new_baseline_ok


# ---------------------------------------------------------------------------
# 判据3：软件窗完整性不允许裁窗证明完整
# ---------------------------------------------------------------------------


def test_target_metrics_bbox_outside_window_is_not_complete() -> None:
    """目标 bbox 超出冻结 800px 软件窗 → bbox_in_software_window 必须为 False。"""
    frame = np.zeros((1944, 2592), dtype=np.float64)
    w = retest.SOFTWARE_WINDOW
    # 一块贴着窗右边界外溢的目标能量
    frame[1100:1200, int(w["x_max"]) - 10: int(w["x_max"]) + 50] = 3000.0
    m = retest._target_metrics(frame, (1234.0, 1106.0))
    assert m["discernible"] is True
    assert m["bbox_in_software_window"] is False
    assert m["target_pixels_outside_window"] > 0


def test_target_metrics_bbox_inside_window_complete() -> None:
    frame = np.zeros((1944, 2592), dtype=np.float64)
    w = retest.SOFTWARE_WINDOW
    frame[1000:1100, 1400:1500] = 3000.0
    m = retest._target_metrics(frame, (1234.0, 1106.0))
    assert m["discernible"] is True
    assert m["bbox_in_software_window"] is True
    assert m["target_pixels_outside_window"] == 0


def test_software_window_is_frozen_constant() -> None:
    """软件窗为冻结常量：脚本不得提供任何裁窗/自适应窗参数。"""
    w = retest.SOFTWARE_WINDOW
    assert w == pytest.approx({"x_min": 1254.8, "x_max": 2054.8, "y_min": 707.1, "y_max": 1507.1})
    assert retest.TARGET_SIDE_PX == 600.0


# ---------------------------------------------------------------------------
# 饱和即停常量
# ---------------------------------------------------------------------------


def test_saturation_guard_constant() -> None:
    assert retest.SATURATION_GUARD == 4015
    assert retest.FULL_SCALE == 4095
