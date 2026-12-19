"""大面积异物独立跟踪通道：IoU 关联、连续确认与超时移除。

异物通道只消费场景分析给出的异物候选，不依赖点光斑检测结果、
不修改检测或观测对象，也不向点目标轨迹写入任何状态。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

INVALID_IOU = -1.0


class ForeignObjectLike(Protocol):
    """异物通道所需的最小候选字段。"""

    kind: str
    bbox: tuple[int, int, int, int]
    area: float
    peak: float


@dataclass
class ForeignConfig:
    """异物通道参数：面积门限、IoU 门限、连续确认帧数与最大间隔。"""

    min_area_abs: float = 1200.0
    min_area_frac: float = 0.002
    iou_gate: float = 0.2
    confirm_frames: int = 5
    max_gap: int = 5
    center_blend: float = 0.3

    def area_gate(self, image_area: float) -> float:
        """返回给定整帧像素面积下的异物面积下限。"""
        return max(float(self.min_area_abs), float(self.min_area_frac) * float(image_area))


@dataclass
class ForeignAlert:
    """连续多帧确认后的异物事件。"""

    track_id: int
    bbox: tuple[int, int, int, int]
    area: float
    peak: float
    first_frame: int
    last_frame: int
    hits: int


@dataclass
class _ForeignCandidate:
    track_id: int
    bbox: tuple[int, int, int, int]
    area: float
    peak: float
    first_frame: int
    last_frame: int
    hits: int
    reported: bool = False


def bbox_iou(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    """计算两个 ``(x, y, w, h)`` 框的交并比，面积无效时返回 0。"""
    ax, ay, aw, ah = (int(v) for v in a)
    bx, by, bw, bh = (int(v) for v in b)
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    inter_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    inter_h = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = float(inter_w * inter_h)
    union = float(aw * ah + bw * bh) - inter
    return inter / union if union > 0.0 else 0.0


def _center_of(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


class ForeignObjectTracker:
    """贪心唯一 IoU 匹配 + 连续帧确认的异物跟踪器。"""

    def __init__(
        self,
        config: ForeignConfig | None = None,
        image_area: float | None = None,
        **kwargs: object,
    ):
        cfg = config or ForeignConfig()
        if kwargs:
            valid = set(ForeignConfig.__dataclass_fields__)
            unknown = set(kwargs) - valid
            if unknown:
                raise TypeError(f"未知的异物通道参数: {sorted(unknown)}")
            cfg = replace(cfg, **kwargs)
        self.cfg = cfg
        self.image_area = None if image_area is None else float(image_area)
        self.reset()

    def reset(self) -> None:
        """清空候选轨迹与编号计数。"""
        self._cands: list[_ForeignCandidate] = []
        self._next_id = 1

    @property
    def active_count(self) -> int:
        """当前仍在跟踪有效期内的候选数量。"""
        return len(self._cands)

    @property
    def active_track_ids(self) -> tuple[int, ...]:
        return tuple(cand.track_id for cand in self._cands)

    def _effective_area_gate(self, image_area: float | None) -> float:
        area = self.image_area if image_area is None else float(image_area)
        if area is None:
            return float(self.cfg.min_area_abs)
        return self.cfg.area_gate(area)

    def update(
        self,
        candidates: Sequence[ForeignObjectLike],
        frame_index: int = 0,
        image_area: float | None = None,
    ) -> list[ForeignAlert]:
        """输入本帧异物候选，返回本帧刚达到确认门限的告警事件。"""
        cfg = self.cfg
        gate = self._effective_area_gate(image_area)
        self._cands = [
            cand
            for cand in self._cands
            if frame_index - cand.last_frame <= int(cfg.max_gap)
        ]

        matched_candidate_indices: set[int] = set()
        alerts: list[ForeignAlert] = []
        for obj in candidates:
            if getattr(obj, "kind", "") != "foreign":
                continue
            if float(obj.area) < gate:
                continue

            obj_bbox = tuple(int(v) for v in obj.bbox)
            best_index = -1
            best_iou = float(cfg.iou_gate)
            for index, cand in enumerate(self._cands):
                if index in matched_candidate_indices:
                    continue
                if frame_index - cand.last_frame > int(cfg.max_gap):
                    continue
                score = bbox_iou(obj_bbox, cand.bbox)
                if score > best_iou:
                    best_index = index
                    best_iou = score

            if best_index < 0:
                cand = _ForeignCandidate(
                    track_id=self._next_id,
                    bbox=obj_bbox,
                    area=float(obj.area),
                    peak=float(obj.peak),
                    first_frame=int(frame_index),
                    last_frame=int(frame_index),
                    hits=1,
                )
                self._cands.append(cand)
                matched_candidate_indices.add(len(self._cands) - 1)
                self._next_id += 1
            else:
                cand = self._cands[best_index]
                matched_candidate_indices.add(best_index)
                old_cx, old_cy = _center_of(cand.bbox)
                new_cx, new_cy = _center_of(obj_bbox)
                blend = float(cfg.center_blend)
                cx = (1.0 - blend) * old_cx + blend * new_cx
                cy = (1.0 - blend) * old_cy + blend * new_cy
                cand.bbox = (
                    int(round(cx - obj_bbox[2] / 2.0)),
                    int(round(cy - obj_bbox[3] / 2.0)),
                    obj_bbox[2],
                    obj_bbox[3],
                )
                cand.area = (1.0 - blend) * cand.area + blend * float(obj.area)
                cand.peak = max(cand.peak, float(obj.peak))
                consecutive = frame_index == cand.last_frame + 1
                cand.hits = cand.hits + 1 if consecutive else 1
                cand.last_frame = int(frame_index)

            if not cand.reported and cand.hits >= int(cfg.confirm_frames):
                cand.reported = True
                alerts.append(
                    ForeignAlert(
                        track_id=cand.track_id,
                        bbox=cand.bbox,
                        area=cand.area,
                        peak=cand.peak,
                        first_frame=cand.first_frame,
                        last_frame=cand.last_frame,
                        hits=cand.hits,
                    )
                )
        return alerts
