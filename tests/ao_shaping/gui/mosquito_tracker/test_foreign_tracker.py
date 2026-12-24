from __future__ import annotations

from types import SimpleNamespace

from ao_shaping.gui.mosquito_tracker.foreign_tracker import (
    ForeignConfig,
    ForeignObjectTracker,
    bbox_iou,
)


def _cand(
    bbox: tuple[int, int, int, int] = (10, 10, 80, 80),
    area: float = 5000.0,
    peak: float = 200.0,
    kind: str = "foreign",
) -> SimpleNamespace:
    return SimpleNamespace(kind=kind, bbox=bbox, area=area, peak=peak)


def test_bbox_iou_and_area_gate() -> None:
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert bbox_iou((0, 0, 10, 10), (20, 0, 10, 10)) == 0.0
    assert abs(bbox_iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50.0 / 150.0) < 1e-9
    assert bbox_iou((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0

    cfg = ForeignConfig()
    assert cfg.min_area_abs == 1200.0
    assert cfg.min_area_frac == 0.002
    assert cfg.area_gate(100_000) == 1200.0
    assert cfg.area_gate(1_000_000) == 2000.0
    assert cfg.area_gate(10_000_000) == 20_000.0


def test_confirmation_once_and_smoothing() -> None:
    tracker = ForeignObjectTracker(ForeignConfig(confirm_frames=2), image_area=1_000_000)
    first = _cand(bbox=(0, 0, 100, 100), area=5000.0, peak=180.0)
    assert tracker.update([first], frame_index=0) == []
    assert tracker.active_count == 1

    moved = _cand(bbox=(30, 0, 100, 100), area=5500.0, peak=220.0)
    alerts = tracker.update([moved], frame_index=1)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.track_id == 1
    assert alert.hits == 2
    assert alert.first_frame == 0
    assert alert.last_frame == 1
    # 中心旧 50 -> 新 80，混合后 59，bbox x = round(59 - 50) = 9
    assert alert.bbox[0] == 9
    assert alert.bbox[1] == 0
    assert abs(alert.area - 5150.0) < 1e-6
    assert alert.peak == 220.0

    # 已确认轨迹不重复告警
    assert tracker.update([moved], frame_index=2) == []
    assert tracker.active_count == 1


def test_area_gate_and_non_foreign_filter() -> None:
    tracker = ForeignObjectTracker(image_area=1_000_000)
    assert tracker.update([_cand(area=1500.0)], frame_index=0) == []
    assert tracker.active_count == 0
    assert tracker.update([_cand(kind="spot", area=9000.0)], frame_index=0) == []
    assert tracker.active_count == 0
    tracker.update([_cand(area=2500.0)], frame_index=0)
    assert tracker.active_count == 1

    default_tracker = ForeignObjectTracker()
    default_tracker.update([_cand(area=1100.0)], frame_index=0)
    assert default_tracker.active_count == 0
    default_tracker.update([_cand(area=1300.0)], frame_index=0)
    assert default_tracker.active_count == 1


def test_gap_expiry_and_retrack_new_id() -> None:
    tracker = ForeignObjectTracker(
        ForeignConfig(confirm_frames=2, max_gap=2, iou_gate=0.2), image_area=100_000
    )
    cand = _cand()
    assert tracker.update([cand], frame_index=0) == []
    alerts = tracker.update([cand], frame_index=1)
    assert [a.track_id for a in alerts] == [1]
    assert tracker.active_track_ids == (1,)

    # 间隔 3 帧 > max_gap=2，候选应被清除
    assert tracker.update([], frame_index=4) == []
    assert tracker.active_count == 0

    # 超时后同框重现视为新轨迹
    assert tracker.update([cand], frame_index=5) == []
    assert tracker.active_track_ids == (2,)
    alerts2 = tracker.update([cand], frame_index=6)
    assert [a.track_id for a in alerts2] == [2]


def test_greedy_unique_matching_across_overlapping_candidates() -> None:
    tracker = ForeignObjectTracker(
        ForeignConfig(confirm_frames=10, max_gap=5, iou_gate=0.2)
    )
    assert tracker.update(
        [_cand(bbox=(0, 0, 100, 100)), _cand(bbox=(50, 0, 100, 100))], frame_index=0
    ) == []
    assert tracker.active_count == 2
    assert tracker.active_track_ids == (1, 2)

    frame1 = [
        _cand(bbox=(0, 0, 100, 100)),
        _cand(bbox=(50, 0, 100, 100)),
        _cand(bbox=(0, 0, 100, 100)),
    ]
    assert tracker.update(frame1, frame_index=1) == []
    # 前两个检测分别唯一匹配已有两条轨迹，第三个检测只能新建轨迹
    assert tracker.active_count == 3
    assert tracker.active_track_ids == (1, 2, 3)

    tracker.reset()
    assert tracker.active_count == 0
    assert tracker.active_track_ids == ()
