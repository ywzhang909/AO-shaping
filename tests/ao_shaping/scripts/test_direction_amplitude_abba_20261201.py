# -*- coding: utf-8 -*-
"""离线门禁：同方向多幅值 ABBA 的采集计划与离线判读。

覆盖:
- 采集计划默认配置固定为 86 个有光状态 / 430 帧，主体 72 标签唯一，
  18 个「方向 × 幅值 × 块」单元各 4 个探针且块内符号 ``+ - - +``；
- 打乱只作用于 18 个单元：同 ``seed`` 稳定、换 ``seed`` 变序但集合不变；
- ``amp`` 与 ``-amp`` 的相位逐像素互为负；
- plan-only 不建输出目录、打印 86/430；超 ``amp_bounds_rad`` 时 plan-only 只警示，
  ``--execute`` 需 ``--allow-out-of-range``；
- 判读：合成 β=1 → ``gradient_usable=true``；β≈0.5 → 不可用且原因含 β；
  无同曝光暗场 → 能量段 ``available=false``；有暗场 → ``F0``/``M0``/``S0`` 三元组。

不打开真实设备、不加设备锁、不写仓库内文件（临时目录由 pytest 管理）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

CAPTURE = pytest.importorskip(
    "scripts.slm.direction_amplitude_abba_capture_20261201"
)
ANALYSIS = pytest.importorskip(
    "scripts.slm.direction_amplitude_abba_analysis_20261201"
)
METRICS = pytest.importorskip(
    "ao_shaping.utils.image.direction_metrics"
)


# --------------------------------------------------------------------------- #
# 公共构造
# --------------------------------------------------------------------------- #


def _design_doc(directions: int = 3) -> dict:
    """合成设计文档：单位化的 7 项 Zernike 基 + 递增幅值。"""
    doc = {
        "directions": [
            {
                "name": f"E{index + 1}",
                "kind": "synthetic",
                "zernike_coefficients": [
                    math.sqrt(1.0 / 7.0) * (index + 1) * (j + 1) for j in range(7)
                ],
                "amp_rad": 0.03 + 0.01 * index,
            }
            for index in range(directions)
        ],
        "crop_origin_xy": [1164, 1040],
        "crop": 128,
        "amp_bounds_rad": [0.03, 0.10],
    }
    return doc


def _write_design(directory: Path, doc: dict) -> Path:
    """把设计文档与同名 ``.npz`` 落到临时目录，返回 JSON 路径。"""
    json_path = directory / "direction_design.json"
    json_path.write_text(json.dumps(doc), encoding="utf-8")
    np.savez_compressed(
        json_path.with_suffix(".npz"),
        predicted_diff=np.zeros((len(doc["directions"]), 8, 8), dtype=np.float64),
        direction_names=np.array([item["name"] for item in doc["directions"]]),
    )
    return json_path


def _plan(
    doc: dict,
    *,
    amps: list[float] | None = None,
    blocks: int = 2,
    references: int = CAPTURE.DEFAULT_REFERENCES,
    frames: int = 5,
    seed: int = CAPTURE.DEFAULT_SEED,
):
    """用默认参数构造探针计划，只允许少量关键字覆盖。"""
    directions = CAPTURE.choose_directions(doc, None)
    return CAPTURE.build_probe_plan(
        doc,
        directions,
        list(CAPTURE.DEFAULT_AMPS if amps is None else amps),
        blocks=blocks,
        references=references,
        frames=frames,
        seed=seed,
    )


# --------------------------------------------------------------------------- #
# 采集计划
# --------------------------------------------------------------------------- #


def test_default_plan_is_86_states_and_430_frames() -> None:
    """默认 3 方向 × 3 幅值 × 2 块 + 1+8+4+1 正好 86 个状态，×5 帧 = 430。"""
    plan = _plan(_design_doc())

    assert plan["counts"]["states"] == 86
    assert plan["counts"]["frames"] == 430
    assert len(plan["items"]) == 86


def test_body_labels_are_unique_and_follow_abba() -> None:
    """72 个主体标签唯一；18 单元各 4 个探针，符号严格 ``+ - - +``。"""
    plan = _plan(_design_doc())

    body = [item for item in plan["items"] if item["kind"] == "direction"]
    assert len(body) == 72
    labels = [str(item["label"]) for item in body]
    assert len(set(labels)) == 72

    cells: dict[tuple[str, float, int], list[int]] = {}
    for item in body:
        key = (str(item["name"]), float(item["amp"]), int(item["block"]))
        cells.setdefault(key, []).append(int(item["sign"]))
    assert len(cells) == 18
    for key, signs in cells.items():
        assert tuple(signs) == CAPTURE.SIGN_PATTERN, (key, signs)


def test_shuffle_is_seeded_and_only_reorders_cells() -> None:
    """同 seed 顺序稳定；换 seed 变序但单元集合不变。"""
    doc = _design_doc()
    first = _plan(doc)
    same = _plan(doc)
    other = _plan(doc, seed=CAPTURE.DEFAULT_SEED + 1)

    assert first["cell_order"] == same["cell_order"]
    assert first["cell_order"] != other["cell_order"]
    assert sorted(first["cell_order"]) == sorted(other["cell_order"])


def test_phase_flips_sign_with_amplitude() -> None:
    """``amp`` 与 ``-amp`` 合成的相位逐像素互为负。"""
    directions = CAPTURE.choose_directions(_design_doc(), None)
    for direction in directions:
        plus = CAPTURE.direction_phase(direction, 0.06, 32)
        minus = CAPTURE.direction_phase(direction, -0.06, 32)
        assert float(np.abs(plus + minus).max()) == 0.0


def test_plan_only_prints_budget_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """plan-only 退出 0、输出含 86/430、且不创建输出目录。"""
    design = _write_design(tmp_path, _design_doc())
    out = tmp_path / "run"

    code = CAPTURE.main(["--design", str(design), "--out", str(out)])
    text = capsys.readouterr().out

    assert code == 0
    assert "86" in text and "430" in text
    assert not out.exists()


def test_plan_only_accepts_non_default_frames(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """非默认 ``--frames 3`` / ``--blocks 3`` 仍能 plan-only，不被 86/430 断言误伤。"""
    design = _write_design(tmp_path, _design_doc())

    assert CAPTURE.main(
        ["--design", str(design), "--frames", "3", "--blocks", "3", "--references", "2"]
    ) == 0
    text = capsys.readouterr().out
    assert "frames_per_state=3" in text
    assert "states=120" in text


def test_out_of_range_amp_warns_but_execute_refuses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """超出 ``amp_bounds_rad``：plan-only 只警示；``--execute`` 无放行则退出 2。"""
    design = _write_design(tmp_path, _design_doc())

    assert CAPTURE.main(["--design", str(design), "--amps", "0.12"]) == 0
    assert "WARNING" in capsys.readouterr().out

    out = tmp_path / "run"
    code = CAPTURE.main(
        ["--design", str(design), "--amps", "0.12", "--out", str(out), "--execute"]
    )
    assert code == 2
    assert "REFUSE" in capsys.readouterr().err
    assert not out.exists()


def test_self_test_returns_zero() -> None:
    """采集脚本自检（计数/标签/打乱/相位/噪声传播）全部通过。"""
    assert CAPTURE.self_test() == 0


def test_exposure_lock_flag_parses() -> None:
    """``--exposure-lock-ms`` 复用 capture 的解析器（auto 或正数毫秒）。

    锁定曝光是「一个暗场覆盖全部探针」的前提：逐探针阶梯会让曝光漂移
    （run1 已混 0.066/0.141/0.074 ms）；锁值经 ``iterate_plan`` 原样交给
    ``capture.capture`` 的命名空间（``exposure_lock_ms``），缺省仍是旧行为。
    """
    parser = CAPTURE.build_parser()
    assert parser.parse_args(["--exposure-lock-ms", "auto"]).exposure_lock_ms == "auto"
    assert parser.parse_args(["--exposure-lock-ms", "0.07"]).exposure_lock_ms == 0.07
    assert parser.parse_args([]).exposure_lock_ms is None


# --------------------------------------------------------------------------- #
# 离线判读
# --------------------------------------------------------------------------- #


def test_analysis_self_test_returns_zero() -> None:
    """判读脚本自检（β=1、β≈0.5、参考漂移、产物）全部通过。"""
    assert ANALYSIS.self_test() == 0


def test_beta_ci_and_template_gate_fields_in_analysis(tmp_path: Path) -> None:
    """合成会话的分析文档含 #260 新字段，且旧 β 点估计不变。"""
    run, design = ANALYSIS._synthetic_run(tmp_path / "ok260", scale=1.0)
    document = ANALYSIS.analyse(run, design, dark_path=None, ref_shift_tol_px=1.0)

    assert document["schema"] == ANALYSIS.SCHEMA
    assert "estimator_config" in document
    direction = document["directions"][0]
    assert direction["beta_state_counts"]["inside"] > 0
    assert direction["l2_probe"]["template_mismatch_amps"] == []
    block = direction["amps"][0]["blocks"][0]
    assert block["beta_state"] == "inside"
    assert block["beta_ci_state"] == "inside"
    assert block["template_gate"]["state"] == "ok"
    assert block["robust_estimate"] is not None
    assert block["frame_budget"]["frames_per_probe_required"] >= 1
    assert block["beta"] == pytest.approx(1.0, abs=0.05)

    summary_seq = direction["beta_sequence"][0]
    assert summary_seq["beta_ci_low_median"] is not None
    assert summary_seq["beta_ci_high_median"] is not None
    assert summary_seq["beta_state_counts"]["inside"] > 0


def test_beta_one_is_usable_without_dark(tmp_path: Path) -> None:
    """β=1 的合成会话：方向可用；无暗场时能量段 available=false。"""
    run, design = ANALYSIS._synthetic_run(tmp_path / "ok", scale=1.0)
    document = ANALYSIS.analyse(run, design, dark_path=None, ref_shift_tol_px=1.0)

    direction = document["directions"][0]
    assert direction["gradient_usable"] is True, direction["reasons"]
    assert abs(float(direction["amps"][0]["beta_median"]) - 1.0) < 0.05
    assert document["net_energy"]["available"] is False
    assert document["net_energy"]["reason"] == "未提供同曝光暗场"


def test_half_scale_is_not_usable(tmp_path: Path) -> None:
    """差分只剩一半：β≈0.5，方向不可用且原因点名 β。"""
    run, design = ANALYSIS._synthetic_run(tmp_path / "half", scale=0.5)
    document = ANALYSIS.analyse(run, design, dark_path=None, ref_shift_tol_px=1.0)

    direction = document["directions"][0]
    assert direction["gradient_usable"] is False
    assert abs(float(direction["amps"][0]["beta_median"]) - 0.5) < 0.05
    first_block = direction["amps"][0]["blocks"][0]
    assert first_block["beta"] == pytest.approx(0.5, abs=0.05)
    assert first_block["amplitude_ratio"] * first_block["beta"] == pytest.approx(
        first_block["cosine_vs_predicted"] ** 2
    )
    assert first_block["relative_amplitude_error"] == pytest.approx(
        abs(first_block["amplitude_ratio"] - 1.0)
    )
    assert any("β" in reason for reason in direction["reasons"])


def test_legacy_beta_and_shared_amplitude_ratio_stay_distinct() -> None:
    """脚本输出的 legacy beta 与共享 ratio 使用相反分母，不得合并。"""
    predicted = np.array([1.0])
    measured = np.array([4.0])
    legacy_beta = float(measured.ravel() @ predicted.ravel() / np.dot(predicted, predicted))
    shared = METRICS.amplitude_ratio(predicted, measured)
    assert legacy_beta == pytest.approx(4.0)
    assert shared["amplitude_ratio"] == pytest.approx(0.25)
    assert shared["relative_amplitude_error"] == pytest.approx(0.75)
    assert METRICS.cosine(predicted, predicted) == pytest.approx(1.0)


def test_dark_energy_uses_shared_primitives_with_recorded_sources(
    tmp_path: Path,
) -> None:
    run, design = ANALYSIS._synthetic_run(tmp_path / "sources", scale=1.0)
    dark = tmp_path / "dark.npy"
    np.save(dark, np.zeros((24, 24), dtype=np.float64))
    document = ANALYSIS.analyse(run, design, dark_path=dark)
    energy = document["net_energy"]

    assert energy["F0"]["value"] > 0.0
    assert energy["S0"]["value"] > energy["F0"]["value"]
    assert energy["sources"]["analysis_crop"].startswith("reference_start")
    assert energy["sources"]["full_frame"] == "reference_start.full_sum_rate"
    for block in energy["per_block"]:
        assert block["M0_over_F0"] == pytest.approx(block["M0"] / energy["F0"]["value"])


def test_dark_enables_energy_triplet(tmp_path: Path) -> None:
    """提供同曝光暗场后能量段给出 F0/M0/S0 三元组，单位 counts/ms。"""
    run, design = ANALYSIS._synthetic_run(tmp_path / "dark", scale=1.0)
    dark = tmp_path / "dark.npy"
    np.save(dark, np.zeros((24, 24), dtype=np.float64))

    document = ANALYSIS.analyse(run, design, dark_path=dark)
    energy = document["net_energy"]

    assert energy["available"] is True
    assert energy["unit"] == "counts/ms"
    for key in ("F0", "M0", "S0"):
        assert key in energy
    assert energy["F0"]["value"] > 0.0
    assert energy["per_block"]


def test_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    """CLI 主路径把 ``.json`` 与同名 ``.md`` 写进 run 目录。"""
    run, design = ANALYSIS._synthetic_run(tmp_path / "cli", scale=1.0)

    assert ANALYSIS.main(["--run", str(run), "--design", str(design)]) == 0

    out_json = run / ANALYSIS.OUT_NAME
    out_md = out_json.with_suffix(".md")
    assert out_json.is_file() and out_md.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == ANALYSIS.SCHEMA
    text = out_md.read_text(encoding="utf-8")
    assert "gradient_usable" in text and "E1" in text


def test_missing_run_reports_clean_error(tmp_path: Path) -> None:
    """缺 manifest 时 CLI 退出 2，而不是抛 traceback。"""
    design = _write_design(tmp_path, _design_doc())
    code = ANALYSIS.main(["--run", str(tmp_path / "absent"), "--design", str(design)])
    assert code == 2


def test_probe_generator_runs_from_plan_alone() -> None:
    """计划自带的 7 项系数足以让 ``make_probes`` 生成 86 个状态。"""
    doc = _design_doc()
    plan = _plan(doc)
    generated = list(CAPTURE.make_probes(plan)(32, 0, 0))

    assert len(generated) == 86
    assert [row[0] for row in generated] == [
        str(item["label"]) for item in plan["items"]
    ]
    assert [item["zernike_coefficients"] for item in plan["directions"]] == [
        [float(value) for value in item["zernike_coefficients"]]
        for item in doc["directions"]
    ]


def test_full_scale_follows_run_bit_depth(tmp_path: Path) -> None:
    """12-bit 采集按 ``_optical_probe.json`` 的位深取满量程，不按 8-bit 误判饱和。"""
    run, design = ANALYSIS._synthetic_run(tmp_path / "mono12", scale=1.0)
    (run / "_optical_probe.json").write_text(
        json.dumps({"bit_depth": 12}), encoding="utf-8"
    )

    document = ANALYSIS.analyse(run, design)

    assert document["full_scale"] == 4095.0
    assert document["full_scale_source"] == "_optical_probe.json:bit_depth=12"
    assert document["directions"][0]["gradient_usable"] is True


def test_full_scale_override_wins(tmp_path: Path) -> None:
    """显式 ``--full-scale`` 优先于 run 元数据。"""
    run, design = ANALYSIS._synthetic_run(tmp_path / "override", scale=1.0)
    (run / "config.json").write_text(json.dumps({"bit_depth": 12}), encoding="utf-8")

    document = ANALYSIS.analyse(run, design, full_scale=255.0)

    assert document["full_scale"] == 255.0
    assert document["full_scale_source"] == "cli"


# --------------------------------------------------------------------------- #
# 尺度适配（run8 半分辨率帧）：模板降采样 + 漂移单位换算
# --------------------------------------------------------------------------- #


def test_downsample_predicted_mean_decimate_and_identity() -> None:
    """factor=1 原样返回；mean 为盒平均，decimate 为抽点；非法形状报错。"""
    arr = np.arange(8 * 8, dtype=np.float64).reshape(8, 8)
    predicted = {"E1": arr, "E2": arr * 2.0}

    assert ANALYSIS.downsample_predicted(predicted, 1, "mean") is predicted
    mean = ANALYSIS.downsample_predicted(predicted, 2, "mean")
    decimate = ANALYSIS.downsample_predicted(predicted, 2, "decimate")

    assert mean["E1"].shape == (4, 4)
    np.testing.assert_allclose(mean["E1"], arr.reshape(4, 2, 4, 2).mean(axis=(1, 3)))
    np.testing.assert_allclose(decimate["E1"], arr[::2, ::2])
    np.testing.assert_allclose(mean["E2"], mean["E1"] * 2.0)
    with pytest.raises(ANALYSIS.AnalysisError):
        ANALYSIS.downsample_predicted({"E1": np.zeros((7, 8))}, 2, "mean")


def test_reference_drift_converts_native_px_to_design_px() -> None:
    """原生 0.9 px（合格）×2 = 设计 1.8 px > 1 px 门限；门限本身不放宽。"""
    start = ANALYSIS.Probe(
        label="reference_start",
        file="",
        exposure_ms=1.0,
        mean=np.ones((4, 4)),
        var_of_mean=np.zeros((4, 4)),
        saturated_fraction=0.0,
        window_sum_rate=16.0,
        full_sum_rate=16.0,
        centroid_xy=(2.0, 2.0),
        n_frames=5,
    )
    mid = ANALYSIS.Probe(
        label="reference_mid02",
        file="",
        exposure_ms=1.0,
        mean=np.ones((4, 4)),
        var_of_mean=np.zeros((4, 4)),
        saturated_fraction=0.0,
        window_sum_rate=16.0,
        full_sum_rate=16.0,
        centroid_xy=(2.9, 2.0),
        n_frames=5,
    )
    references = {"reference_start": start, "reference_mid02": mid}

    native = ANALYSIS.reference_drift(references, "reference_start", 1.0)
    converted = ANALYSIS.reference_drift(
        references, "reference_start", 1.0, px_scale_to_design=2.0
    )

    assert native["drift_ok"] is True
    assert native["worst_shift_px"] == pytest.approx(0.9)
    assert "shift_px_native" not in native["entries"][0]
    assert converted["drift_ok"] is False
    assert converted["worst_shift_px"] == pytest.approx(1.8)
    assert converted["tol_px"] == 1.0
    assert converted["entries"][0]["shift_px_native"] == pytest.approx(0.9)
    assert converted["entries"][0]["shift_px"] == pytest.approx(1.8)


def test_analyse_half_resolution_matches_full_resolution(tmp_path: Path) -> None:
    """整帧 2×2 盒平均的半分辨率帧 + 降采样模板：cosine / β 与全分辨率一致。"""
    run_full, design_full = ANALYSIS._synthetic_run(tmp_path / "full", scale=1.0)
    full_doc = ANALYSIS.analyse(run_full, design_full)
    full_block = full_doc["directions"][0]["amps"][0]["blocks"][0]

    half_root = tmp_path / "half"
    run_half = half_root / "run"
    run_half.mkdir(parents=True)
    rows = json.loads((run_full / "manifest.json").read_text(encoding="utf-8"))
    for row in rows:
        with np.load(run_full / row["file"]) as bundle:
            raw = np.asarray(bundle["raw_frames"])
        binned = raw.reshape(raw.shape[0], 12, 2, 12, 2).mean(axis=(2, 4))
        np.savez_compressed(run_half / row["file"], raw_frames=binned)
    (run_half / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")

    design_doc = json.loads(design_full.read_text(encoding="utf-8"))
    design_doc["crop"] = 8
    design_doc["crop_origin_xy"] = [1, 1]
    design_half = half_root / "design.json"
    design_half.write_text(json.dumps(design_doc), encoding="utf-8")
    with np.load(design_full.with_suffix(".npz")) as bundle:
        predicted = np.asarray(bundle["predicted_diff"])
        names = np.asarray(bundle["direction_names"])
    np.savez_compressed(
        design_half.with_suffix(".npz"), predicted_diff=predicted, direction_names=names
    )

    half_doc = ANALYSIS.analyse(
        run_half,
        design_half,
        origin_xy=(1, 1),
        crop=8,
        template_downsample=2,
        downsample_mode="mean",
    )
    half_block = half_doc["directions"][0]["amps"][0]["blocks"][0]

    assert half_doc["template_downsample"]["predicted_shape_used"] == [8, 8]
    assert half_doc["template_downsample"]["crop_matches_template"] is True
    assert half_block["cosine_vs_predicted"] == pytest.approx(
        full_block["cosine_vs_predicted"], abs=2e-3
    )
    assert half_block["beta"] == pytest.approx(full_block["beta"], abs=2e-3)

    code = ANALYSIS.main(
        [
            "--run",
            str(run_half),
            "--design",
            str(design_half),
            "--origin",
            "1",
            "1",
            "--crop",
            "8",
            "--template-downsample",
            "2",
            "--downsample-mode",
            "decimate",
        ]
    )
    assert code == 0
    cli_doc = json.loads((run_half / ANALYSIS.OUT_NAME).read_text(encoding="utf-8"))
    assert cli_doc["template_downsample"]["mode"] == "decimate"
    assert "模板降采样" in (run_half / "amplitude_abba_analysis.md").read_text(
        encoding="utf-8"
    )

