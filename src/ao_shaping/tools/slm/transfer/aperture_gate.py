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
  ``validate._resolve_acceptance_state`` 判读。读数与判读都经
  :func:`preflight.accept_fixed_aperture` **一次**产出，不各算一遍。
* 阈值来源标注为 ``frozen_default``（见 :data:`THRESHOLD_SOURCE_FROZEN_DEFAULT`）：
  阈值是冻结常量，只有读数侧用实测值（帧指标、零级重叠、重复帧噪声标度、满量程）。

证据独立性（``acceptance_state`` 契约）：DEVICE_PASS 与 ACCEPTED 各需一次单独
采集。本模块只接受两条不同文件名的采集行；同一 id 直接拒绝，绝不给同一次取图
加 ``_accept`` 后缀冒充第二次。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ao_shaping.tools.slm.transfer.live_frame import capture_frames
from ao_shaping.tools.slm.transfer.preflight import (
    ZeroOverlap,
    accept_fixed_aperture,
    check_zero_overlap,
)
from ao_shaping.tools.slm.transfer.protocol import FixedAperture

#: 候选决策里标明「独立 CCD 实测」的 acceptance 标签。只有这些来源允许把候选
#: 推进到 device_pass / accepted；``model_only`` 只有模型损失，永远停在
#: model_pass。``validate`` 从这里导入同一份词汇，避免两处各写一份。
CCD_DECISION_SOURCES: frozenset[str] = frozenset(
    {"paired_abba", "sequential_ccd", "nonmonotone_ccd"}
)

#: 固定孔径门禁四个判据（``min_snr`` / ``min_energy_fraction`` /
#: ``max_leakage_fraction`` / ``max_zero_overlap_fraction``）的来源标注。它们是
#: 预注册/保守常量，冻结在 :class:`protocol.FixedAperture` 的默认值上，**不由
#: 单帧读数反推**（读数看起来差就调低阈值，等于取消门禁）。实测值只进读数侧：
#: ``aperture_metrics`` 的 cv / ee_rel / core_snr / leakage、零级重叠（由
#: ``--zero-xy`` + ``--zero-radius`` 的解析几何给出）、噪声标度（重复帧逐像素
#: 时间标准差，见 :func:`repeat_noise_scale`）与满量程（采集行的 ``full_scale``）。
#: 这条区分随读数写进 summary entry，避免事后把「阈值也是实测的」当成结论。
THRESHOLD_SOURCE_FROZEN_DEFAULT = "frozen_default"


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


def repeat_noise_scale(frames: Any) -> float | None:
    """重复帧的逐像素时间标准差（取中位数），作为 ``core_snr`` 的实测噪声标度。

    为什么用中位数而不是均值：目标框与零级区域的逐像素时间标准差被信号涨落
    抬高，中位数只读「大多数像素的重复抖动」，不会被亮区带偏。帧数少于 2 时
    无法估计重复性，返回 ``None``，让 ``aperture_metrics`` 回退到单帧稳健噪声
    —— 单帧噪声是估计值，重复帧噪声才是实测值，两者的来源要分清。

    Args:
        frames: 一次采集的多帧栈 ``(n, H, W)``。

    Returns:
        噪声标度（ADU）；不可估计或非正时 ``None``。
    """
    stack = np.asarray(frames, dtype=np.float32)
    if stack.ndim != 3 or stack.shape[0] < 2:
        return None
    scale = float(np.median(stack.std(axis=0)))
    if not np.isfinite(scale) or scale <= 0.0:
        return None
    return scale


def read_fixed_aperture(
    frame: np.ndarray,
    centre: Any,
    args: Any,
    *,
    full_scale: float | None = None,
    noise: float | None = None,
) -> dict:
    """一帧全幅 CCD 的固定孔径读数，**经** :func:`preflight.accept_fixed_aperture` 判读。

    读数（metrics）与判读（verdict）出自同一次调用，所以归档的读数和运行当时
    用过的门禁结果不会各算一遍。阈值取自冻结的 :class:`protocol.FixedAperture`，
    见 :data:`THRESHOLD_SOURCE_FROZEN_DEFAULT`：阈值是常量，标度/读数才是实测。

    Args:
        frame: 全幅 CCD 帧（sensor px，与 ``centre`` 同一坐标系）。
        centre: 目标框中心 ``(x, y)``（sensor px）。
        args: 运行参数；读取 ``side`` / ``core_margin`` / ``zero_xy`` / ``zero_radius``。
        full_scale: 采集行的满量程（ADU）；``None`` 表示位深未知。
        noise: 重复帧实测噪声标度（:func:`repeat_noise_scale`）；``None`` 表示
            只有单帧稳健噪声估计。

    Returns:
        ``{"aperture_metrics", "fixed_aperture", "zero_overlap_fraction",
        "aperture_verdict", "aperture_threshold_source", "aperture_noise_source"}``，
        全部 JSON-able，可直接并入 summary entry。``aperture_verdict`` 是判读当时
        的门禁结果（provenance）；``validate._fixed_aperture_verdict`` 仍从归档读数
        复算，两者不一致按 indeterminate 处理。
    """
    aperture = fixed_aperture_from_run(centre, args, full_scale=full_scale)
    overlap = zero_overlap_from_run(centre, args, side=2.0 * aperture.half_side)
    verdict = accept_fixed_aperture(
        np.asarray(frame, dtype=np.float32), aperture, overlap, noise=noise
    )
    noise_source = "single_frame_robust" if noise is None else "repeat_frames"
    return {
        "aperture_metrics": verdict["metrics"],
        "fixed_aperture": aperture.describe(),
        "zero_overlap_fraction": verdict["zero_overlap_fraction"],
        "aperture_verdict": {
            key: verdict[key]
            for key in ("verdict", "available", "reasons", "checks", "summary")
        },
        "aperture_threshold_source": THRESHOLD_SOURCE_FROZEN_DEFAULT,
        "aperture_noise_source": noise_source,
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
    # 噪声标度用这次验收采集的重复帧实测（ADU），不用单帧自估：门禁的 SNR>=6
    # 是预注册判据，噪声标度要用可重复的实测值，读数里也要注明它来自哪一侧。
    report = read_fixed_aperture(
        frames.mean(0, dtype=np.float32), centre, args,
        full_scale=row.get("full_scale"),
        noise=repeat_noise_scale(frames),
    )
    report["evidence"] = evidence_pair(device_file, row["file"])
    decision.update(report)
    entry.update(report)
