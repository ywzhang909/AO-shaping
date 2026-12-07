"""``scripts/slm/pilot_multishape_acceptance_live_20261128.py`` 的离线测试。

只测纯逻辑：外壳命令构造、前置自检、seed/final 汇总、可达性判定与判读入口。
**不启动设备、不调用外壳**：``--execute`` 分支不在测试覆盖范围内。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "scripts/slm/pilot_multishape_acceptance_live_20261128.py"
)

SIZE = 10
PAD = 2


def _load():
    spec = importlib.util.spec_from_file_location(
        "pilot_multishape_acceptance_live_20261128_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


live = _load()


def _target() -> np.ndarray:
    target = np.zeros((SIZE, SIZE), dtype=np.float32)
    target[PAD:-PAD, PAD:-PAD] = 1.0
    return target


def _xy() -> np.ndarray:
    rows, cols = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
    return np.stack([cols, rows], axis=-1).astype(np.float64)


def _capture(run: Path, label: str, gain: float) -> str:
    """写一个按 ``gain`` 缩放的目标形状帧（模拟能量落进/漏出核心区）。"""
    target = _target()
    raw = np.where(target > 0.5, 100 * gain, 10).astype(np.uint8)[None, ...]
    name = f"capture_{label}.npz"
    np.savez_compressed(
        run / name,
        raw_frames=raw,
        camera_xy=_xy(),
        target=target,
        core=binary_erosion(target > 0.5, iterations=2),
    )
    return name


def _write_run(tmp_path: Path, shapes: tuple[str, ...] = ("square",)) -> Path:
    rows = []
    for shape in shapes:
        rows.append(
            {
                "file": _capture(tmp_path, f"{shape}_seed", 1.0),
                "label": f"{shape}_seed",
                "metrics": {},
            }
        )
        rows.append(
            {
                "file": _capture(tmp_path, f"{shape}_final", 2.0),
                "label": f"{shape}_final",
                "metrics": {},
            }
        )
    (tmp_path / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    (tmp_path / "square_champion.json").write_text(
        json.dumps({"best_cv": 0.123}), encoding="utf-8"
    )
    return tmp_path


def test_build_wrapper_command_forwards_extra_options(tmp_path: Path) -> None:
    cmd = live._build_wrapper_command(
        tmp_path / "frozen_parameters.json",
        tmp_path / "run",
        ["square", "star"],
        ["--bit-depth", "12"],
    )
    assert cmd[1].endswith("validate_transfer_shapes_hardware.py")
    assert cmd[2] == "--execute"
    assert cmd[cmd.index("--shapes") + 1 : cmd.index("--shapes") + 3] == [
        "square",
        "star",
    ]
    assert cmd[cmd.index("--bit-depth") + 1] == "12"


def test_build_wrapper_command_defaults_to_twelve_bit(tmp_path: Path) -> None:
    """2026-11-28 实验教训：不传 --bit-depth 时链路跑 8-bit，2.0 ms 直接饱和。"""
    cmd = live._build_wrapper_command(
        tmp_path / "frozen_parameters.json", tmp_path / "run", ["square"], []
    )
    assert cmd[cmd.index("--bit-depth") + 1] == "12"
    assert cmd.count("--bit-depth") == 1


def test_build_wrapper_command_defaults_to_recording(tmp_path: Path) -> None:
    """采集脚本必须默认落逐迭代历史与阶段计时（2026-11-28 pilot 漏传只能事后反推）。"""
    cmd = live._build_wrapper_command(
        tmp_path / "frozen_parameters.json", tmp_path / "run", ["square"], []
    )
    assert cmd.count("--dump-history") == 1
    assert cmd.count("--timing-out") == 1
    # 调用方显式给过就不重复注入
    explicit = live._build_wrapper_command(
        tmp_path / "frozen_parameters.json",
        tmp_path / "run",
        ["square"],
        ["--timing-out"],
    )
    assert explicit.count("--timing-out") == 1
    assert explicit.count("--dump-history") == 1


def test_offline_analysis_reports_missing_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "ANALYZE_SCRIPT", tmp_path / "nope.py")
    assert live._run_offline_analysis(tmp_path / "run") == 1


def test_preflight_requires_zero_xy(tmp_path: Path) -> None:
    checkpoint = tmp_path / "frozen_parameters.json"
    checkpoint.write_text("{}", encoding="utf-8")
    # 旧调用（不传 forwarded）不校验，保持兼容。
    assert live._preflight(checkpoint, tmp_path / "run", ["square"]) == []
    problems = live._preflight(checkpoint, tmp_path / "run", ["square"], [])
    assert any("缺 --zero-xy" in p for p in problems)
    ok = live._preflight(
        checkpoint, tmp_path / "run", ["square"], ["--zero-xy", "1", "2"]
    )
    assert ok == []


def test_preflight_rejects_missing_checkpoint_and_dirty_out(tmp_path: Path) -> None:
    out = tmp_path / "run"
    out.mkdir()
    (out / "stale.npz").write_bytes(b"x")
    problems = live._preflight(tmp_path / "nope.json", out, ["square"])
    joined = " | ".join(problems)
    assert "checkpoint 不存在" in joined
    assert "已存在且非空" in joined


def test_preflight_rejects_unknown_shape(tmp_path: Path) -> None:
    checkpoint = tmp_path / "frozen_parameters.json"
    checkpoint.write_text("{}", encoding="utf-8")
    problems = live._preflight(checkpoint, tmp_path / "run", ["hexagon"])
    assert any("未知形状" in p for p in problems)


def test_preflight_passes_for_clean_inputs(tmp_path: Path) -> None:
    checkpoint = tmp_path / "frozen_parameters.json"
    checkpoint.write_text("{}", encoding="utf-8")
    assert live._preflight(checkpoint, tmp_path / "run", ["square", "triangle"]) == []


def test_judge_run_reports_seed_final_and_cv_gain(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    report = live._judge_run(run, full_scale=255.0)

    assert report["pilot_only"] is True
    square = report["per_shape"]["square"]
    assert square["seed"]["frames"] == 1
    assert square["final"]["frames"] == 1
    # 核心区在两帧里都是常数 → cv 恒为 0；增益因此也是 0。
    assert square["seed"]["cv"]["median"] == pytest.approx(0.0)
    assert square["cv_gain"] == pytest.approx(0.0)
    assert square["champion_best_cv"] == pytest.approx(0.123)
    assert square["final"]["clipped_px"] == 0


def _capture_u16(run: Path, label: str, value: int) -> str:
    target = _target()
    raw = np.where(target > 0.5, value, 10).astype(np.uint16)[None, ...]
    name = f"capture_{label}.npz"
    np.savez_compressed(
        run / name,
        raw_frames=raw,
        camera_xy=_xy(),
        target=target,
        core=binary_erosion(target > 0.5, iterations=2),
    )
    return name


def test_judge_run_uses_recorded_full_scale(tmp_path: Path) -> None:
    """2026-11-28 pilot 复盘：不传 ``--full-scale`` 时不许按 65535 猜。

    12-bit 帧装在 uint16 容器里，按时 65535 猜会漏掉真正的饱和；manifest 里
    采集端写下的 ``full_scale=4095`` 才是这一层的满量程。
    """
    rows = [
        {
            "file": _capture_u16(tmp_path, "square_seed", 3000),
            "label": "square_seed",
            "metrics": {},
            "full_scale": 4095.0,
        },
        {
            "file": _capture_u16(tmp_path, "square_final", 5000),
            "label": "square_final",
            "metrics": {},
            "full_scale": 4095.0,
        },
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")

    report = live._judge_run(tmp_path, full_scale=None)
    square = report["per_shape"]["square"]
    assert square["seed"]["clipped_px"] == 0
    assert square["final"]["clipped_px"] == 36
    assert report["reachability"]["square"]["no_clipping"] is False

    # CLI 显式给定满量程时仍然以 CLI 为准。
    overridden = live._judge_run(tmp_path, full_scale=65535.0)
    assert overridden["per_shape"]["square"]["final"]["clipped_px"] == 0
    assert overridden["reachability"]["square"]["no_clipping"] is True


def test_judge_run_marks_incomplete_shape(tmp_path: Path) -> None:
    run = _write_run(tmp_path, shapes=("square",))
    # 只保留 square 的 seed 行，模拟采集中断。
    rows = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["label"] != "square_final"]
    (run / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")

    report = live._judge_run(run, full_scale=255.0)
    assert report["per_shape"]["square"]["final"] is None
    assert "cv_gain" not in report["per_shape"]["square"]
    assert "无法判断" in report["reachability"]["square"]["note"]


def test_reachability_flags_are_binary_or_none() -> None:
    per_shape = {
        "square": {
            "final": {
                "target_pearson": {"median": 0.90},
                "ee_roi": {"median": 0.60},
                "cv": None,
                "clipped_px": 0,
            }
        },
        "star": {"final": None},
    }
    verdict = live._reachability(per_shape)["square"]
    assert verdict["pearson_ok"] is True
    assert verdict["ee_ok"] is False
    assert verdict["cv_ok"] is None
    assert verdict["no_clipping"] is True
    assert "无法判断" in live._reachability(per_shape)["star"]["note"]


def test_cli_from_run_is_offline_and_writes_report(tmp_path: Path) -> None:
    run = _write_run(tmp_path)
    report_path = tmp_path / "out" / "pilot.json"
    assert (
        live.main(
            [
                "--from-run",
                str(run),
                "--report",
                str(report_path),
                "--full-scale",
                "255",
            ]
        )
        == 0
    )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["pilot_only"] is True
    assert "square" in payload["per_shape"]


def test_cli_dry_run_touches_no_device(tmp_path: Path) -> None:
    checkpoint = tmp_path / "frozen_parameters.json"
    checkpoint.write_text("{}", encoding="utf-8")
    # 不传 --execute：即便输入合法，也必须在空跑后返回 0。
    rc = live.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--out",
            str(tmp_path / "run"),
            "--forward",
            "--zero-xy",
            "1227.5",
            "1103.4",
        ]
    )
    assert rc == 0
    assert not (tmp_path / "run").exists()


def test_cli_blocks_when_zero_xy_missing(tmp_path: Path) -> None:
    checkpoint = tmp_path / "frozen_parameters.json"
    checkpoint.write_text("{}", encoding="utf-8")
    assert (
        live.main(["--checkpoint", str(checkpoint), "--out", str(tmp_path / "run")])
        == 2
    )


def test_cli_preflight_failure_returns_two(tmp_path: Path) -> None:
    assert (
        live.main(
            [
                "--checkpoint",
                str(tmp_path / "missing.json"),
                "--out",
                str(tmp_path / "run"),
            ]
        )
        == 2
    )
