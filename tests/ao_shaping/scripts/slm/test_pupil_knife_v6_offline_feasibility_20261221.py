"""光瞳刀口候选估计器的离线回归测试，无设备依赖。"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "scripts/slm/pupil_knife_v6_offline_feasibility_20261221.py"
)
spec = importlib.util.spec_from_file_location("knife_v6", SCRIPT)
assert spec and spec.loader
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)


def test_disk() -> None:
    result = v6.analytic_check()
    assert result["k0"] == pytest.approx(0.807945506599)
    assert result["disk_cdf_quarter"] == pytest.approx(0.25)
    for key in ("centre_error_px", "radius_error_px"):
        assert abs(result[key]) < 0.001


def test_crossings() -> None:
    x = np.arange(-50, 51, dtype=float)
    assert not v6.estimate(x, np.ones_like(x))["ok"]
    result = v6.estimate(x, 3 + 7 * np.clip(0.5 - (x - 3) / 40, 0, 1))
    assert result["centre_px"] == pytest.approx(3)
    assert result["width_px"] == pytest.approx(20)
    assert result["half_width_asym_rel"] == pytest.approx(0)


@pytest.mark.parametrize("blur", [40.0, 100.0])
def test_gaussian_fwhm(blur: float) -> None:
    # 极小圆盘近似点源，刀口曲线的负导数应恢复指定半高全宽。
    x = np.arange(-300.0, 301.0, 0.5)
    y = v6.synthetic_profile(x, centre=0.0, radius=0.1, blur=blur)
    density = -np.gradient(y, x)
    assert np.ptp(x[density >= density.max() / 2]) == pytest.approx(blur, abs=1)
    assert v6.estimate(x, y)["centre_px"] == pytest.approx(0, abs=0.01)


def test_density() -> None:
    rows = {r["step_px"]: r for r in v6.scan_steps()["rows"]}
    for step, row in rows.items():
        assert row["samples_per_W"] == pytest.approx(row["width_px"] / step)
    assert rows[8]["samples_per_W"] >= 25 > rows[16]["samples_per_W"]


def test_mean_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    scales: list[float] = []
    generator = np.random.default_rng(123)

    class Recorder:
        def normal(self, loc: float, scale: float, size: int) -> np.ndarray:
            scales.append(scale)
            return generator.normal(loc, scale, size)

    monkeypatch.setattr(v6, "N_MC", 4)
    monkeypatch.setattr(np.random, "default_rng", lambda seed: Recorder())
    v6.noise_resolvability()
    assert v6.PROFILE_MEAN_FRAMES == 64
    assert set(scales) == {0.00914, 0.02942, 0.005}


def test_screen_and_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(v6, "ARCHIVE_SPECS", {"absent": {"path": Path("missing.json")}})
    out = tmp_path / "result.json"
    v6.run(out)
    result = json.loads(out.read_text(encoding="utf8"))
    screen = result["assessment"]["candidate_screen"]
    for key in (
        "centre_cross_half_px",
        "centre_repeat_px",
        "radius_cross_half_rel",
        "noise_over_span_max",
    ):
        assert screen[key]["status"] == "fail"
    assert screen["samples_per_W_min"]["status"] == "pass_at_step8_fail_at_step16"
    assert screen["radius_cross_date_rel"]["status"].startswith("not_assessable")
    checks = result["hash_self_check"]
    assert checks["script"]["sha256"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    assert checks["inputs"]["absent"]["sha256"] is None
    md = (tmp_path / "result_findings.md").read_text(encoding="utf8")
    assert all(line in md for line in result["findings"] + result["remaining"])
