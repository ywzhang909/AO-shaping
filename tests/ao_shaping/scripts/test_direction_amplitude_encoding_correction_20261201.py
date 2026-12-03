# -*- coding: utf-8 -*-
"""E1 幅值 β 塌缩修正的窄测试：SLM 相位编码回绕 + 压缩因子。

只读仓库数据、不打开设备；配置重定向到 tmp_path，避免用户本机 [slm].two_pi_grayscale
影响编码标度断言。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.utils.io import paths
from ao_shaping.utils.slm import gray_scale
from ao_shaping.utils.slm.gray_scale import (
    DEFAULT_MAX_GRAYSCALE,
    phase_after_slm_encoding,
)
from ao_shaping.utils.wavefront.zernike_utils import generate_zernike_phase

ANALYSIS = pytest.importorskip(
    "scripts.slm.direction_amplitude_abba_analysis_20261201"
)

#: E1 设计场的 7 项 Zernike 系数（Noll 5..11, design.json 逐字复制）。
E1_COEFFICIENTS = (
    -0.5178831010523537,
    0.019110010982859523,
    0.022114455877011975,
    -0.6151394974045877,
    0.06730947932252998,
    -0.5779259585794035,
    0.11839455685181062,
)
E1_DESIGN_AMP = 0.030688539119024635
PHYSICAL_GRAY = 993.0


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = tmp_path / "ao_shaping.toml"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv(paths.ENV_CONFIG_FILE, str(config))
    monkeypatch.setattr(paths, "_CONFIG_CACHE", None)
    yield config
    monkeypatch.setattr(paths, "_CONFIG_CACHE", None)


def _e1_field() -> np.ndarray:
    coeffs = dict(zip(range(5, 12), E1_COEFFICIENTS, strict=True))
    return np.nan_to_num(generate_zernike_phase(coeffs, (128, 128), n_max=6))


def test_small_phase_matches_piecewise_analytic_form() -> None:
    """|φ|<0.36 rad: enc(φ)=1.0302φ + 0.1898·[φ<0]（1023/993 过调制）。"""
    phase = np.linspace(-0.35, 0.35, 141)
    encoded = phase_after_slm_encoding(
        phase,
        encoding_max_gray=DEFAULT_MAX_GRAYSCALE,
        physical_two_pi_gray=PHYSICAL_GRAY,
    )
    expected = np.remainder(
        phase * (1023.0 / 993.0)
        + np.where(phase < 0.0, 2.0 * np.pi * (1023.0 - 993.0) / 993.0, 0.0),
        2.0 * np.pi,
    )
    np.testing.assert_allclose(encoded, expected, rtol=0.0, atol=1e-12)


def test_wrap_at_physical_two_pi_and_encoding_full_scale() -> None:
    """物理 2π 灰度处回绕到 0；编码满量程尾部的正相位 pedestal 保留。"""
    command = np.array([2.0 * np.pi * 993.0 / 1023.0, 2.0 * np.pi * 1000.0 / 1023.0])
    encoded = phase_after_slm_encoding(
        command,
        encoding_max_gray=1023,
        physical_two_pi_gray=PHYSICAL_GRAY,
    )
    np.testing.assert_allclose(encoded, [0.0, 2.0 * np.pi * 7.0 / 993.0], atol=1e-12)


def test_encoding_scale_comes_from_resolver_not_call_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "ao_shaping.toml"
    config.write_text("[slm]\ntwo_pi_grayscale = 511\n", encoding="utf-8")
    monkeypatch.setattr(paths, "_CONFIG_CACHE", None)
    phase = 0.2
    configured = phase_after_slm_encoding(
        phase, physical_two_pi_gray=PHYSICAL_GRAY
    )
    explicit = phase_after_slm_encoding(
        phase, encoding_max_gray=1023, physical_two_pi_gray=PHYSICAL_GRAY
    )
    assert float(configured) == pytest.approx(phase * 511.0 / 993.0, abs=1e-12)
    assert float(explicit) == pytest.approx(phase * 1023.0 / 993.0, abs=1e-12)


def test_invalid_physical_gray_raises() -> None:
    with pytest.raises(ValueError, match="physical_two_pi_gray"):
        phase_after_slm_encoding(0.1, physical_two_pi_gray=0.0)
    with pytest.raises(ValueError, match="physical_two_pi_gray"):
        phase_after_slm_encoding(0.1, physical_two_pi_gray=math.nan)


def test_e1_rms_and_encoding_compression_table() -> None:
    """E1 的 rms(z)、rms(d_enc)、fac 与已确证数值逐项一致。"""
    z = _e1_field()
    assert math.sqrt(float(np.mean(z**2))) == pytest.approx(0.889289, abs=1e-6)
    expected = {
        0.030: (0.1303, 2.442, 1.029),
        0.060: (0.1079, 1.011, 0.426),
        0.090: (0.1111, 0.694, 0.292),
    }
    for amp, (rms_ref, k_ref, fac_ref) in expected.items():
        d_rms = ANALYSIS.encoded_diff_rms(
            z, amp,
            physical_two_pi_gray=PHYSICAL_GRAY,
            encoding_max_gray=1023,
        )
        k = d_rms / (2.0 * amp * math.sqrt(float(np.mean(z**2))))
        fac = ANALYSIS.encoding_factor_from_field(
            z, amp, E1_DESIGN_AMP,
            physical_two_pi_gray=PHYSICAL_GRAY,
            encoding_max_gray=1023,
        )
        assert d_rms == pytest.approx(rms_ref, abs=5e-4)
        assert k == pytest.approx(k_ref, abs=0.001)
        assert fac == pytest.approx(fac_ref, abs=0.001)


def test_two_prediction_algorithms_agree() -> None:
    """pred×fac 与 predicted×rms(d_enc(amp))/rms(d_enc(design)) 数值一致。"""
    z = _e1_field()
    predicted = z / math.sqrt(float(np.mean(z**2)))
    for amp in (0.030, 0.060, 0.090):
        fac = ANALYSIS.encoding_factor_from_field(
            z, amp, E1_DESIGN_AMP,
            physical_two_pi_gray=PHYSICAL_GRAY,
            encoding_max_gray=1023,
        )
        pred_linear = predicted * (amp / E1_DESIGN_AMP)
        corrected_a = pred_linear * fac
        corrected_b = predicted * (
            ANALYSIS.encoded_diff_rms(
                z, amp,
                physical_two_pi_gray=PHYSICAL_GRAY,
                encoding_max_gray=1023,
            )
            / ANALYSIS.encoded_diff_rms(
                z, E1_DESIGN_AMP,
                physical_two_pi_gray=PHYSICAL_GRAY,
                encoding_max_gray=1023,
            )
        )
        np.testing.assert_allclose(corrected_a, corrected_b, rtol=0.0, atol=1e-12)


def test_physical_two_pi_gray_source_priority(tmp_path: Path) -> None:
    """manifest > 同级采集日志 > fallback=993，来源随值一起返回。"""
    run = tmp_path / "run3"
    run.mkdir()
    empty_rows: list[dict] = []
    fallback, source = ANALYSIS.resolve_slm_physical_two_pi_gray(run, empty_rows)
    assert fallback == 993.0
    assert source.startswith("fallback:993")

    (tmp_path / "run3_capture.log").write_text(
        "\x1b[36m当前波长: 1064nm, 2π对应灰度值: 993\x1b[0m\n", encoding="utf-8"
    )
    logged, source = ANALYSIS.resolve_slm_physical_two_pi_gray(run, empty_rows)
    assert logged == 993.0
    assert "capture.log" in source

    from_manifest, source = ANALYSIS.resolve_slm_physical_two_pi_gray(
        run, [{"slm_physical_two_pi_gray": 777}]
    )
    assert from_manifest == 777.0
    assert source == "manifest.json:slm_physical_two_pi_gray"


def test_design_bundle_json_still_parses(tmp_path: Path) -> None:
    """只读校验：仓库内 design.json 的 mode_order / E1 系数与本测试一致。"""
    design_path = (
        Path(__file__).resolve().parents[3]
        / "report/shape_trials/direction_abba_20261201/direction_design.json"
    )
    design = json.loads(design_path.read_text(encoding="utf-8"))
    e1 = next(item for item in design["directions"] if item["name"] == "E1")
    assert design["mode_order"] == [5, 6, 7, 8, 9, 10, 11]
    np.testing.assert_allclose(e1["zernike_coefficients"], E1_COEFFICIENTS, atol=1e-12)
    assert e1["amp_rad"] == pytest.approx(E1_DESIGN_AMP, abs=1e-14)
    assert e1["amp_rad"] == pytest.approx(0.030688539, abs=1e-9)
    assert gray_scale.DEFAULT_MAX_GRAYSCALE == 1023
