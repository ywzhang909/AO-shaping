"""固定孔径验收门在生产运行管线里的接线（``validate.py`` 的 accept 调用方）。

``validate._run_validate_blocks`` 只留一行调用；本模块负责：

* 用 ``run()`` 已经算好的 ``centre``（**全幅 sensor px**）构建冻结
  :class:`protocol.FixedAperture`——与 ``capture()`` 存下的 ``raw_frames``
  同一坐标系。混用窗口局部坐标会把零级重叠静默算成 0。
* 用 :func:`preflight.check_zero_overlap` 实测零级圆盘与目标框的重叠。零级未测
  （``zero_xy is None``）或该运行没有配置剔除半径（``zero_radius <= 0``）时返回
  ``None``（=「不可判定」），绝不把未测读成 0 重叠。
* CCD 判据接受后补一次**单独**的验收采集，把 ``aperture_metrics`` / 冻结阈值 /
  零级重叠 / 两条不同采集的 ``evidence`` 一起挂到候选决策上，供
  ``validate._resolve_acceptance_state`` 判读。

证据独立性（``acceptance_state`` 契约）：DEVICE_PASS 与 ACCEPTED 各需一次单独
采集。本模块只接受两条不同文件名的采集行；同一 id 直接拒绝，绝不给同一次取图
加 ``_accept`` 后缀冒充第二次。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ao_shaping.tools.slm.transfer.live_frame import capture_frames
from ao_shaping.tools.slm.transfer.preflight import ZeroOverlap, check_zero_overlap
from ao_shaping.tools.slm.transfer.protocol import FixedAperture, aperture_metrics

#: 候选决策里标明「独立 CCD 实测」的 acceptance 标签。只有这些来源允许把候选
#: 推进到 device_pass / accepted；``model_only`` 只有模型损失，永远停在
#: model_pass。``validate`` 从这里导入同一份词汇，避免两处各写一份。
CCD_DECISION_SOURCES: frozenset[str] = frozenset(
    {"paired_abba", "sequential_ccd", "nonmonotone_ccd"}
)


def fixed_aperture_from_run(
    centre: Any, args: Any, *, full_scale: float | None = None
) -> FixedAperture:
    """按运行参数构建**全幅 sensor px** 的冻结孔径。

    Args:
        centre: 目标框中心 ``(x, y)``（sensor px），即 ``run()`` 里的 ``centre``
            （``--target-xy``，否则 ``--zero-xy`` 加倾斜位移）。
        args: 运行参数；读取 ``side`` / ``core_margin`` / ``zero_xy`` /
            ``zero_radius``。
        full_scale: 采集行的满量程（ADU），用于 ``saturated_fraction`` 读数；
            ``None`` 表示位深未知，不做饱和判读。

    Raises:
        ValueError: ``--side`` 不是正的有限数（``FixedAperture`` 本身也会拒绝）。
    """
    side = float(getattr(args, "side", 0.0) or 0.0)
    if not np.isfinite(side) or side <= 0.0:
        raise ValueError(f"--side 必须是正的有限数（sensor px），收到 {side!r}")
    core_margin = getattr(args, "core_margin", None)
    zero_xy = getattr(args, "zero_xy", None)
    return FixedAperture(
        centre_xy=(float(centre[0]), float(centre[1])),
        half_side=side / 2.0,
        core_margin_px=0.0 if core_margin is None else float(core_margin),
        zero_xy=None if zero_xy is None else (float(zero_xy[0]), float(zero_xy[1])),
        zero_radius=float(getattr(args, "zero_radius", 0.0) or 0.0),
        # 零级位置未知时不剔除圆盘（也剔不了）：孔径仍可读数，重叠走
        # ``zero_overlap_unknown`` 判 indeterminate，而不是让整块实测因
        # ``FixedAperture`` 的 ``zero_radius needs zero_xy`` 校验直接崩掉。
        exclude_zero=zero_xy is not None,
        full_scale=None if full_scale is None else float(full_scale),
        resolution="sensor_px",
    )


def zero_overlap_from_run(centre: Any, args: Any, *, side: float) -> ZeroOverlap | None:
    """零级圆盘 ∩ 目标框的实测重叠；不可判定时返回 ``None``。

    ``--zero-radius 0`` 表示该运行不剔除零级：此时零级位置与重叠都不可判定，
    ``None`` 会让门禁判 indeterminate，而不是把「没测」读成「0 重叠」。
    """
    zero_xy = getattr(args, "zero_xy", None)
    radius = float(getattr(args, "zero_radius", 0.0) or 0.0)
    if zero_xy is None or radius <= 0.0:
        return None
    return check_zero_overlap(
        float(centre[0]), float(centre[1]), float(side),
        (float(zero_xy[0]), float(zero_xy[1])), radius,
    )


def read_fixed_aperture(
    frame: np.ndarray, centre: Any, args: Any, *, full_scale: float | None = None
) -> dict:
    """一帧全幅 CCD 的固定孔径读数，附带冻结阈值与零级重叠。

    Returns:
        ``{"aperture_metrics", "fixed_aperture", "zero_overlap_fraction"}``，
        三项都是 JSON-able，可直接并入 summary entry；``fixed_aperture`` 是
        :meth:`FixedAperture.describe` 的映射（阈值随读数一起冻结）。
    """
    aperture = fixed_aperture_from_run(centre, args, full_scale=full_scale)
    overlap = zero_overlap_from_run(centre, args, side=2.0 * aperture.half_side)
    metrics = aperture_metrics(np.asarray(frame, dtype=np.float32), aperture)
    return {
        "aperture_metrics": metrics,
        "fixed_aperture": aperture.describe(),
        "zero_overlap_fraction": None if overlap is None else overlap.fraction(),
    }


def evidence_pair(device_file: str, accept_file: str) -> dict:
    """DEVICE_PASS 与 ACCEPTED 各一条独立 CCD 采集记录。

    Raises:
        ValueError: id 为空，或两次验收步指向同一次采集（不是独立证据）。
    """
    device_id = str(device_file).strip()
    accept_id = str(accept_file).strip()
    if not device_id or not accept_id:
        raise ValueError("采集文件名不能为空：证据必须指向两次真实取图")
    if device_id == accept_id:
        raise ValueError(f"DEVICE_PASS 与 ACCEPTED 不能共用同一次采集：{device_id}")
    return {
        "device_pass": {"evidence_id": device_id, "kind": "ccd", "independent": True},
        "accepted": {"evidence_id": accept_id, "kind": "ccd", "independent": True},
    }


def attach_acceptance_evidence(
    decision: dict,
    entry: dict,
    device_row: Any,
    *,
    capture: Callable[[str, Any, Any], dict],
    args: Any,
    shape: str,
    block: int,
    candidate: Any,
    objective: Any,
    centre: Any,
) -> None:
    """CCD 判据接受后补一次独立验收采集，并把门禁输入挂到决策上。

    只在「有独立 CCD 证据且判据接受」时动作：拒绝 / model_only 走
    ``_resolve_acceptance_state`` 的既有分支，不额外花一次取图。

    Args:
        decision: 候选决策字典；本函数就地写入 ``aperture_metrics`` /
            ``fixed_aperture`` / ``zero_overlap_fraction`` / ``evidence``。
        entry: 该块的 summary entry（``dict(shape=..., **decision, ...)`` 的
            副本）；同步写入，保证 summary 与判读看到同一组门禁输入。
        device_row: 判据接受所依据的候选采集行（顺序/配对路径的 B1），其
            ``file`` 作为 DEVICE_PASS 证据 id。
        capture: ``validate`` 的采集闭包 ``(label, phase, objective) -> row``。
        args: 运行参数（``out`` / ``side`` / ``zero_xy`` / ``zero_radius`` /
            ``core_margin``）。
        shape: 目标形状名，用于验收采集的标签。
        block: 块号，用于验收采集的标签。
        candidate: 候选相位；验收采集重放的是同一相位。
        objective: 目标定义，交给 ``capture``。
        centre: 目标框中心（sensor px）。
    """
    if not decision.get("accepted"):
        return
    if str(decision.get("acceptance")) not in CCD_DECISION_SOURCES:
        return
    device_file = "" if device_row is None else str(device_row.get("file", ""))
    if not device_file:
        return
    row = capture(f"{shape}_{block}_ACCEPT", candidate, objective)
    frames = np.asarray(capture_frames(args.out, row["file"]))
    report = read_fixed_aperture(
        frames.mean(0, dtype=np.float32), centre, args,
        full_scale=row.get("full_scale"),
    )
    report["evidence"] = evidence_pair(device_file, row["file"])
    decision.update(report)
    entry.update(report)
