"""固定曝光锁 (同曝光重采) 的判据、下游可用性与 CLI 类型。

为什么需要这组测试
------------------
``--exposure-lock-ms`` 让一次会话里所有探针共用同一个曝光。锁定模式**没有**
``adapt_exposure`` 的阶梯可以退 (clipped 就往小改一档、dim 就往大改一档), 所以
两种不可用状态必须在成片后当场判死, 而且报错要带够数字: 饱和必须能区分「真峰到
量程」与热像素, 无光必须能看出峰值与它自己噪声底的距离。

另外两件事同样容易悄悄坏掉:

* 锁定行写进 manifest 后必须仍被判为**可用** —— ``fit.valid`` 只认
  ``exposure_setting.status == "ok"``, 若给锁定态造一个新的 ``status`` 值,
  整批行会被当作不可用, ``load_dataset`` 报 "no usable rows";
* 锁定模式没有阶梯读帧, ``exposure_probe_frames`` 是空列表, 存档路径不能
  因此 ``np.stack([])`` 抛异常 (一次几十分钟的采集会在这里丢掉最后一帧证据).
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from ao_shaping.tools.slm.transfer import fit
from ao_shaping.tools.slm.transfer.capture import (
    _cap_locked_setting,
    _cap_record_dataset,
    parse_exposure_lock,
)


def _frame(background: int, spot: int, size: int = 32) -> np.ndarray:
    """均匀背景上的一块 3×3 光斑: 3×3 才活得过 ``robust_peak`` 的 3×3 中值。"""
    frame = np.full((size, size), int(background), dtype=np.uint16)
    centre = size // 2
    frame[centre - 1 : centre + 2, centre - 1 : centre + 2] = int(spot)
    return frame


def test_a_locked_frame_in_band_is_recorded_as_ok():
    raw = _frame(100, 4000)
    setting = _cap_locked_setting("ramp_x_64_-1", 0.066, raw, 4095.0)

    # "ok" = 峰值已验证在带内; 「没跑阶梯」这条出处不写进 status (见 docstring)。
    assert setting.status == "ok"
    assert setting.exposure_ms == pytest.approx(0.066)
    assert setting.peak == pytest.approx(4000.0)
    assert setting.fraction == pytest.approx(4000.0 / 4095.0)
    assert setting.reads == 1


def test_a_locked_row_stays_usable_for_the_fit():
    raw = _frame(100, 4000)
    setting = _cap_locked_setting("ramp_x_64_-1", 0.066, raw, 4095.0)
    row = {
        "exposure_ms": 0.066,
        "peak": float(raw.max()),
        "full_scale": 4095.0,
        "exposure_setting": {
            "exposure_ms": setting.exposure_ms,
            "peak": setting.peak,
            "fraction": setting.fraction,
            "status": setting.status,
            "reads": setting.reads,
        },
        "exposure_locked_ms": 0.066,
    }

    assert fit.valid(row, full_scale=4095.0) is True


def test_a_locked_frame_at_full_scale_is_fatal_not_laddered():
    raw = _frame(100, 4095)

    with pytest.raises(RuntimeError, match="saturates"):
        _cap_locked_setting("reference_start", 0.066, raw, 4095.0)


def test_a_locked_frame_at_its_noise_floor_is_fatal_with_numbers():
    # 均匀背景的 MAD 为 0 → 噪声底按 1 count 量化算, 阈值 = median + 4σ。
    # 光斑只比背景高 1 count, 稳稳落在噪声底下面。
    raw = _frame(100, 101)

    with pytest.raises(RuntimeError, match="noise floor") as excinfo:
        _cap_locked_setting("ramp_y_64_1", 0.02, raw, 4095.0)
    message = str(excinfo.value)
    assert "0.02000" in message  # 报错必须带曝光值
    assert "101.0" in message  # 与实测峰值
    assert "104.0" in message  # 以及该帧自己的噪声底阈值


def test_a_locked_probe_without_ladder_reads_still_saves_a_frame(tmp_path):
    """锁定模式 ``exposure_frames`` 为空: 存档要退回成片均值帧, 不能整段崩。"""
    mean = _frame(100, 4000).astype(np.float32)
    raw = np.stack([mean, mean])

    _cap_record_dataset(
        SimpleNamespace(out=tmp_path),
        [],  # 没有阶梯读帧
        mean,
        np.zeros((4, 4), dtype=np.uint16),
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((4, 4), dtype=np.uint8),
        "sample_0000.npz",
        raw,
        {},
        True,
    )

    payload = np.load(tmp_path / "sample_0000.npz")
    try:
        probe = np.asarray(payload["exposure_probe_frames"])
    finally:
        payload.close()
    assert probe.shape[0] == 1
    assert probe.shape[1:] == mean.shape


def test_the_cli_type_keeps_auto_and_positive_numbers_apart():
    assert parse_exposure_lock("auto") == "auto"
    assert parse_exposure_lock("AUTO") == "auto"
    assert parse_exposure_lock("0.066") == pytest.approx(0.066)

    with pytest.raises(argparse.ArgumentTypeError):
        parse_exposure_lock("0")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_exposure_lock("late")
