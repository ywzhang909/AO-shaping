"""WS-OPMPC 分层解耦、可复用性、模块规模与无界面 CLI 架构守卫测试。"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from click.testing import CliRunner

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / "src" / "ao_shaping"

_WS_OPMPC_MODULES = (
    SRC / "utils/image/offaxis_roi.py",
    SRC / "utils/slm/offaxis_calibration.py",
    SRC / "algorithm/signal_processing/offaxis_cuda_solver.py",
    SRC / "algorithm/signal_processing/offaxis_physical_shaper.py",
    SRC / "tools/slm/ws_opmpc/__init__.py",
    SRC / "tools/slm/ws_opmpc/bench.py",
    SRC / "tools/slm/ws_opmpc/session.py",
    SRC / "tools/slm/ws_opmpc/__main__.py",
    SRC / "gui/slm/ws_opmpc_widgets.py",
    SRC / "gui/slm/ws_opmpc_page.py",
    SRC / "gui/slm/ws_opmpc_core.py",
    SRC / "gui/slm/ws_opmpc_bench.py",
)


def _all_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"禁止包内相对导入: {path}"
            if node.module:
                found.add(node.module)
    return found


def test_every_ws_opmpc_module_stays_below_800_lines_and_uses_absolute_imports() -> None:
    for mod in _WS_OPMPC_MODULES:
        assert mod.is_file(), f"缺少预期模块: {mod}"
        lines = mod.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 800, f"{mod.relative_to(REPO)} 超过 800 行门限: {len(lines)}"
        _all_imports(mod)


def test_utils_leaves_have_zero_torch_and_zero_higher_layer_imports() -> None:
    forbidden_prefixes = (
        "torch",
        "ctypes",
        "PySide6",
        "ao_shaping.algorithm",
        "ao_shaping.drivers",
        "ao_shaping.optimizer",
        "ao_shaping.runners",
        "ao_shaping.tools",
        "ao_shaping.gui",
    )
    for leaf in (
        SRC / "utils/image/offaxis_roi.py",
        SRC / "utils/slm/offaxis_calibration.py",
    ):
        imps = _all_imports(leaf)
        bad = [m for m in imps if m.startswith(forbidden_prefixes)]
        assert not bad, f"utils 叶子越界导入 ({leaf.name}): {bad}"


def test_algorithm_operators_have_zero_hardware_and_zero_gui_imports() -> None:
    forbidden_prefixes = (
        "PySide6",
        "ao_shaping.drivers",
        "ao_shaping.tools",
        "ao_shaping.gui",
        "ao_shaping.runners",
    )
    for mod in (
        SRC / "algorithm/signal_processing/offaxis_cuda_solver.py",
        SRC / "algorithm/signal_processing/offaxis_physical_shaper.py",
    ):
        imps = _all_imports(mod)
        bad = [m for m in imps if m.startswith(forbidden_prefixes)]
        assert not bad, f"algorithm 算子越界导入 ({mod.name}): {bad}"


def test_tools_ws_opmpc_package_is_completely_headless() -> None:
    forbidden_prefixes = ("PySide6", "ao_shaping.gui")
    for mod in (
        SRC / "tools/slm/ws_opmpc/__init__.py",
        SRC / "tools/slm/ws_opmpc/bench.py",
        SRC / "tools/slm/ws_opmpc/session.py",
        SRC / "tools/slm/ws_opmpc/__main__.py",
    ):
        imps = _all_imports(mod)
        bad = [m for m in imps if m.startswith(forbidden_prefixes)]
        assert not bad, f"tools 无界面包越界导入 GUI ({mod.name}): {bad}"


def test_gui_compat_facades_reexport_canonical_objects() -> None:
    from ao_shaping.algorithm.signal_processing.offaxis_physical_shaper import (
        OffAxisPhysicalShaper as CanonicalShaper,
    )
    from ao_shaping.gui.slm.ws_opmpc_bench import (
        RealWSOPMPCBench as FacadeRealBench,
    )
    from ao_shaping.gui.slm.ws_opmpc_bench import (
        SimulatedWSOPMPCBench as FacadeSimBench,
    )
    from ao_shaping.gui.slm.ws_opmpc_core import (
        OffAxisPhysicalShaper as FacadeShaper,
    )
    from ao_shaping.gui.slm.ws_opmpc_core import (
        Stage1Calibration as FacadeCal,
    )
    from ao_shaping.gui.slm.ws_opmpc_core import (
        WSOPMPCSession as FacadeSession,
    )
    from ao_shaping.gui.slm.ws_opmpc_core import (
        build_target_mask as facade_build_target_mask,
    )
    from ao_shaping.tools.slm.ws_opmpc.bench import (
        RealWSOPMPCBench as CanonicalRealBench,
    )
    from ao_shaping.tools.slm.ws_opmpc.bench import (
        SimulatedWSOPMPCBench as CanonicalSimBench,
    )
    from ao_shaping.tools.slm.ws_opmpc.session import (
        WSOPMPCSession as CanonicalSession,
    )
    from ao_shaping.utils.image.offaxis_roi import (
        build_target_mask as canonical_build_target_mask,
    )
    from ao_shaping.utils.slm.offaxis_calibration import (
        Stage1Calibration as CanonicalCal,
    )

    assert FacadeShaper is CanonicalShaper
    assert FacadeCal is CanonicalCal
    assert FacadeSession is CanonicalSession
    assert FacadeRealBench is CanonicalRealBench
    assert FacadeSimBench is CanonicalSimBench
    assert facade_build_target_mask is canonical_build_target_mask


def test_headless_cli_runs_simulated_sequence_without_qt() -> None:
    from ao_shaping.tools.slm.ws_opmpc.__main__ import main

    runner = CliRunner()
    res = runner.invoke(
        main,
        ["--shapes", "square,circle", "--max-rounds", "2", "--device", "cpu"],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["mode"] == "simulated"
    assert payload["state"] == "stopped"
    assert [row["shape"] for row in payload["targets"]] == ["square", "circle"]
    assert all(row["pearson"] >= 0.85 for row in payload["targets"])
