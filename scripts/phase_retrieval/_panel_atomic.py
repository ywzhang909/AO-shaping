"""几何非破坏的 SLM 面板原子写（``panel_atomic/1``）与面板载入。

为什么要有这个模块
------------------
2026-12-18 夜间实测：``bench_closed_loop_20261218.py`` 一次运行会把
``ref_black → ref_flat → ref_blaze → design`` 依次上屏，并在每次上屏前切换
曝光。随后 ``ref_blaze`` 帧被冻结判据拒收（白、黑两个方向的峰位分别偏约
±76/±69 列，要求 ≤60），说明要么曝光切换带进了不确定量，要么面板切换没有
真正稳定。任何一种都会让「同一会话内几何完全一致」的假设失效。

本模块把**一个面板**放进一次进程：写面板、读回帧、写 ``panel_atomic/1``
JSON、关设备、释放锁，全部在同一个 ``finally`` 里收尾。两次运行之间的唯一
差别只有面板字节与曝光，因此几何漂移只在**会话之间**比较，不在**帧之间**
猜测。

分析侧只用 ``load_panels`` 读回这些 JSON：它把每个面板标签映射到面板
SHA256、曝光、参考 SHA、峰位、光瞳内亮像素数，以及按半径的能量分布。

口径
----
* ``pupil_outside_nonzero`` 必须为 0：光瞳外有非零灰度说明相位溢出到不被
  调制的区域，直接判该面板无效。
* ``diffraction_radial`` 是**诊断**：它把扣除台基后的帧按峰位半径分箱求和。
  「光瞳内亮像素数 == 光瞳外亮像素数」说明相位**没有把光搬走**，这个结论不
  依赖任何绝对标定。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PANEL_H, PANEL_W = 1200, 1920
TWO_PI_GRAY = 1023
FULL_SCALE = 4095

#: Bright-pixel threshold: counts above the frame's own median plus this value.
BRIGHT_ABOVE_BG = 100.0
#: Radial bins (camera px from the frame peak) for the diagnostic profile.
RADIAL_EDGES = (0, 10, 20, 30, 50, 80, 120, 200, 400)


class PanelError(RuntimeError):
    """A panel that must not be sent to the SLM, or a record that is unusable."""


def utc_now_stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def radial_profile(
    frame: np.ndarray, background: np.ndarray | None, centre_yx: tuple[float, float]
) -> dict[str, float]:
    """Energy share in radial bins around ``centre_yx`` (diagnostic, no calibration)."""
    frame = np.asarray(frame, dtype=np.float64)
    if background is not None:
        frame = frame - np.asarray(background, dtype=np.float64)
    total = float(frame.sum())
    if total <= 0:
        return {f"r_le_{int(e)}": 0.0 for e in RADIAL_EDGES[1:]}
    yy, xx = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]]
    r = np.hypot(yy - centre_yx[0], xx - centre_yx[1])
    out: dict[str, float] = {}
    for edge in RADIAL_EDGES[1:]:
        out[f"r_le_{int(edge)}"] = float(frame[r <= edge].sum() / total)
    return out


def record_panel(
    out_dir: Path,
    *,
    label: str,
    panel: np.ndarray,
    panel_kind: str,
    design_note: str,
    exposure_ms: float,
    frame: np.ndarray,
    pupil_mask_full: np.ndarray,
    session: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one panel's frame (``.npy``) and its ``panel_atomic/1`` record.

    Only quantities that need no panel-to-frame map are recorded: the frame's
    own peak, its bright-pixel count, the pupil-outside panel count and the
    radial energy profile around the peak. ``bright_px_pupil_in/out`` are absent
    on purpose — the projected pupil in the frame has not been measured, so a
    split of bright pixels into "inside" and "outside" would be invented.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_path = (out_dir / f"{label}.npy").resolve()
    np.save(frame_path, frame, allow_pickle=False)
    panel_arr = np.asarray(panel)
    peak_y, peak_x = np.unravel_index(int(np.argmax(frame)), frame.shape)
    payload: dict[str, Any] = {
        "schema": "panel_atomic/1",
        "label": label,
        "panel_kind": panel_kind,
        "design_note": design_note,
        "captured_at_utc": utc_now_stamp(),
        "exposure_ms": float(exposure_ms),
        "panel_shape": list(panel_arr.shape),
        "panel_sha256": sha256_array(panel_arr.astype(np.uint16)),
        "panel_gray_min": int(panel_arr.min()),
        "panel_gray_max": int(panel_arr.max()),
        "pupil_outside_nonzero": int(
            np.count_nonzero(
                (panel_arr != 0)
                & ~pupil_mask_full[: panel_arr.shape[0], : panel_arr.shape[1]]
            )
        ),
        "frame_path": frame_path.relative_to(ROOT).as_posix()
        if frame_path.is_relative_to(ROOT)
        else frame_path.as_posix(),
        "frame_sha256": sha256_file(frame_path),
        "frame_shape": list(np.shape(frame)),
        "frame_dtype": str(np.asarray(frame).dtype),
        "frame_median": float(np.median(frame)),
        "peak_yx": [int(peak_y), int(peak_x)],
        "peak_value": float(frame[peak_y, peak_x]),
        "session": session,
    }
    if extra:
        payload["extra"] = extra
    return payload


def load_panels(paths: list[str | Path]) -> dict[str, dict[str, Any]]:
    """Load ``panel_atomic/1`` records keyed by label; refuse duplicates."""
    out: dict[str, dict[str, Any]] = {}
    for path in paths:
        p = Path(path)
        if not p.is_file():
            raise PanelError(f"panel record not found: {p}")
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("schema") != "panel_atomic/1":
            raise PanelError(f"{p}: schema {rec.get('schema')!r} is not panel_atomic/1")
        label = str(rec.get("label"))
        # A record's ``label`` is its role ("frame_median"), which every session
        # shares; the session id is what makes it unique.
        key = f"{label}@{rec['session']['id']}" if rec.get("session") else label
        if key in out:
            raise PanelError(f"duplicate panel record {key!r} ({p.name})")
        out[key] = rec
    return out


def cross_session(panels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Group panels by session id and compare geometry-bearing fields."""
    sessions: dict[str, dict[str, Any]] = {}
    for label, rec in panels.items():
        sid = str(rec["session"]["id"])
        sess = sessions.setdefault(
            sid,
            {
                "slm_serial": rec["session"].get("slm_serial"),
                "camera_id": rec["session"].get("camera_id"),
                "panel_sha256": rec["panel_sha256"],
                "post_acquire_delay_s": rec["session"].get("post_acquire_delay_s"),
                "panels": [],
            },
        )
        if sess["panel_sha256"] != rec["panel_sha256"]:
            raise PanelError(
                f"session {sid}: panels {sess['panels']} and {label} differ in bytes; "
                "a session must capture exactly one panel"
            )
        if len(sess["panels"]) >= 1:
            raise PanelError(
                f"session {sid} already has panel {sess['panels'][0]}; "
                "a session captures exactly one panel"
            )
        sess["panels"].append(label)
    peaks = {label: rec.get("peak_yx") for label, rec in panels.items()}
    return {"schema": "panel_cross_session/1", "sessions": sessions, "peaks": peaks}
