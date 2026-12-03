"""会话结束时 run_success 判决写入测试（纯离线，无设备）。

钉住三件事：
* 汇总文件 ``run_success.json`` 必含 ``run_success`` 字段，结构与
  :func:`run_success_verdict` 的 ``as_dict()`` 一致；
* 只有 model-only（无独立 CCD 证据）时判决不为成功；
* 缺输入（汇总缺失/不可读、USB 错误码未采集）一律不报成功。
"""

from __future__ import annotations

import json
from pathlib import Path

from ao_shaping.tools.slm.transfer.workflow import _write_run_success
from ao_shaping.utils.io.run_success import NO_SUCCESS, SUCCESS


def _write_anchored(anchored: Path, entries: list[dict]) -> None:
    anchored.mkdir(parents=True, exist_ok=True)
    (anchored / "summary.json").write_text(json.dumps(entries), encoding="utf-8")


def _read_record(out: Path) -> dict:
    payload = json.loads((out / "run_success.json").read_text(encoding="utf-8"))
    return payload["run_success"]


def _ccd_entry(state: str = "accepted") -> dict:
    return dict(shape="square", block=0, acceptance="sequential_ccd",
                accepted=True, acceptance_state=state)


def test_verdict_field_is_written_with_run_success_structure(tmp_path: Path) -> None:
    out = tmp_path / "session"
    anchored = out / "anchored"
    _write_anchored(anchored, [_ccd_entry()])

    returned = _write_run_success(out, anchored, usb_error_codes=[])

    record = _read_record(out)
    # 与 RunSuccessVerdict.as_dict() 的键一致, 并额外带 gaps / evidence。
    for key in ("verdict", "success", "device", "cache", "reasons", "gaps", "evidence"):
        assert key in record
    assert record == returned
    assert set(record["device"]) >= {"success", "rounds", "usb_error_codes", "slm_absent_seen"}


def test_all_gates_passing_with_full_inputs_is_success(tmp_path: Path) -> None:
    """证据与输入全部齐备 (含已测量的释放-重开间隔 210 s) 才可报成功。"""
    out = tmp_path / "session"
    anchored = out / "anchored"
    _write_anchored(anchored, [_ccd_entry()])

    record = _write_run_success(out, anchored, usb_error_codes=[],
                                release_reopen_interval_s=210.0)

    assert record["verdict"] == SUCCESS
    assert record["success"] is True
    assert record["gaps"] == []
    assert record["evidence"]["ccd_blocks"] == 1
    assert record["evidence"]["acceptance_states"] == {"accepted": 1}


def test_model_only_is_never_success(tmp_path: Path) -> None:
    out = tmp_path / "session"
    anchored = out / "anchored"
    _write_anchored(anchored, [dict(shape="square", block=0, acceptance="model_only",
                                    accepted=True)])

    record = _write_run_success(out, anchored, usb_error_codes=[])

    assert record["success"] is False
    assert record["verdict"] != SUCCESS
    assert record["evidence"]["ccd_blocks"] == 0
    assert any("no_independent_ccd_block" in gap for gap in record["gaps"])


def test_missing_summary_is_not_success(tmp_path: Path) -> None:
    out = tmp_path / "session"
    anchored = out / "anchored"  # 不存在

    record = _write_run_success(out, anchored, usb_error_codes=[])

    assert record["success"] is False
    assert record["verdict"] == NO_SUCCESS
    assert any("anchored_summary_missing" in gap for gap in record["gaps"])


def test_unreadable_summary_is_not_success(tmp_path: Path) -> None:
    out = tmp_path / "session"
    anchored = out / "anchored"
    anchored.mkdir(parents=True)
    (anchored / "summary.json").write_text("{not json", encoding="utf-8")

    record = _write_run_success(out, anchored, usb_error_codes=[])

    assert record["success"] is False
    assert any("anchored_summary_unreadable" in gap for gap in record["gaps"])


def test_uncaptured_usb_codes_block_success(tmp_path: Path) -> None:
    """USB 错误码未采集时, 即使有 CCD 证据也不报成功 (slm_absent 无法排除)。"""
    out = tmp_path / "session"
    anchored = out / "anchored"
    _write_anchored(anchored, [_ccd_entry()])

    record = _write_run_success(out, anchored)  # usb_error_codes 缺省 = 未采集

    assert record["success"] is False
    assert record["verdict"] == "indeterminate"
    assert record["evidence"]["usb_error_codes_captured"] is False
    assert any("usb_error_codes_not_captured" in gap for gap in record["gaps"])


def test_slm_absent_code_is_no_success(tmp_path: Path) -> None:
    out = tmp_path / "session"
    anchored = out / "anchored"
    _write_anchored(anchored, [_ccd_entry()])

    record = _write_run_success(out, anchored, usb_error_codes=[-10002])

    assert record["success"] is False
    assert record["verdict"] == NO_SUCCESS
    assert record["device"]["slm_absent_seen"] is True


def test_mixed_blocks_count_only_accepted_ccd_as_device_evidence(tmp_path: Path) -> None:
    """只有 ACCEPTED 且来源为 CCD 的块才计为设备证据; device_pass 停在阶梯中途。

    acceptance ladder 契约: device_pass 说明固定孔径门禁还没判 ACCEPTED (或门禁
    indeterminate), 不能证明 run 成功 —— 不得按 ``acceptance in CCD_SOURCES`` 简单
    按来源计数, 否则会把没验收通过的块当成设备轮数。
    """
    out = tmp_path / "session"
    anchored = out / "anchored"
    _write_anchored(anchored, [
        dict(shape="square", block=0, acceptance="model_only", accepted=True),
        _ccd_entry("device_pass"),
        _ccd_entry("accepted"),
    ])

    record = _write_run_success(out, anchored, usb_error_codes=[],
                               release_reopen_interval_s=210.0)

    assert record["evidence"]["ccd_blocks"] == 1
    assert record["evidence"]["blocks"] == 3
    assert record["evidence"]["acceptance_states"] == {
        "device_pass": 1, "accepted": 1, "unrecorded": 1,
    }
    assert record["success"] is True
    assert record["verdict"] == SUCCESS


def test_device_pass_never_counts_as_device_evidence(tmp_path: Path) -> None:
    """device_pass 块不计为设备证据 → 无 ACCEPTED → 判失败 (不报成功)。"""
    out = tmp_path / "session"
    anchored = out / "anchored"
    _write_anchored(anchored, [_ccd_entry("device_pass")])

    record = _write_run_success(out, anchored, usb_error_codes=[])

    assert record["evidence"]["ccd_blocks"] == 0
    assert record["success"] is False
    assert record["verdict"] == NO_SUCCESS
    assert any("no_independent_ccd_block" in gap for gap in record["gaps"])
