"""Structure, no-shim and leaf-layer guards for the split ``target`` package.

The former flat ``ao_shaping.utils.image.targets`` module was split by type into
``ao_shaping.utils.image.target.{patterns,geometry,masks,metrics,square,ccd,
objective}`` and the legacy ``targets.py`` compat shim has been removed. These
tests pin:

* every submodule exports its expected symbols;
* the package re-exports the full public surface;
* the retired ``ao_shaping.utils.image.targets`` shim path no longer resolves;
* the package stays a leaf (no torch / algorithm / drivers / optimizer / runners
  imports), matching the module's documented contract.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import ao_shaping.utils.image.target as target_pkg

PACKAGE_DIR = Path(target_pkg.__file__).resolve().parent

# module -> symbols that MUST be defined in that submodule
EXPECTED_EXPORTS: dict[str, tuple[str, ...]] = {
    "patterns": ("create_target_shape", "create_target_mask", "load_target_image"),
    "geometry": ("ShapeName", "shape_vertices", "polygon_area", "points_in_polygon"),
    "masks": (
        "SHAPES",
        "build_polygon_masks",
        "build_box_core_masks",
        "shift_mask",
    ),
    "metrics": (
        "TARGET_SHAPE_CHOICES",
        "TargetShape",
        "target_shape_roi",
        "spot_waist_sigma",
        "roi_energy_loss",
        "roi_pib_metric",
        "rms_pib_terms",
        "rmse_shape_metric",
        "SHAPE_STAGE_WEIGHTS",
        "shape_stage",
        "shape_stage_from_energy",
        "shape_metric",
    ),
    "square": ("compute_square_side", "build_square_target_amplitude", "square_mask"),
    "ccd": (
        "crop_resize_to_grid",
        "square_target_from_measurement",
        "generate_target_mask",
        "build_ccd_target",
        "build_target_from_frame",
        "_resize_bilinear",
        "_rectangle_mask",
        "_SHAPE_ALIASES",
    ),
    "objective": (
        "ShapeScoringParams",
        "ShapingObjectiveParams",
        "ObjectiveResult",
        "SHAPING_OBJECTIVE_CHOICES",
        "GUARDED_OBJECTIVES",
        "ShapingObjective",
        "_update_dynamic_weights",
        "_resolve_init_weights",
    ),
}

ALL_EXPECTED = tuple(
    name for names in EXPECTED_EXPORTS.values() for name in names
)


class TestSubmoduleStructure:
    @pytest.mark.parametrize("module", sorted(EXPECTED_EXPORTS))
    def test_submodule_is_importable(self, module: str) -> None:
        importlib.import_module(f"ao_shaping.utils.image.target.{module}")

    @pytest.mark.parametrize("module", sorted(EXPECTED_EXPORTS))
    def test_submodule_defines_its_symbols(self, module: str) -> None:
        mod = importlib.import_module(f"ao_shaping.utils.image.target.{module}")
        for name in EXPECTED_EXPORTS[module]:
            assert hasattr(mod, name), f"{module} is missing {name}"

class TestPackageReExports:
    @pytest.mark.parametrize("name", ALL_EXPECTED)
    def test_package_exposes_symbol(self, name: str) -> None:
        assert hasattr(target_pkg, name), f"target package is missing {name}"

    def test_dunder_all_covers_the_full_surface(self) -> None:
        assert set(ALL_EXPECTED) <= set(target_pkg.__all__)

    def test_dunder_all_has_no_missing_attributes(self) -> None:
        for name in target_pkg.__all__:
            assert hasattr(target_pkg, name), f"__all__ lists absent name {name}"


class TestLegacyShimRemoved:
    """The retired ``ao_shaping.utils.image.targets`` compat shim must not exist."""

    def test_old_targets_shim_is_absent(self) -> None:
        assert importlib.util.find_spec("ao_shaping.utils.image.targets") is None
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("ao_shaping.utils.image.targets")

    def test_package_exposes_private_weight_helpers(self) -> None:
        assert hasattr(target_pkg, "_update_dynamic_weights")
        assert hasattr(target_pkg, "_resolve_init_weights")


class TestLeafLayer:
    """The package must stay a pure-NumPy leaf (no torch / higher packages)."""

    FORBIDDEN_PREFIXES = (
        "torch",
        "ao_shaping.algorithm",
        "ao_shaping.drivers",
        "ao_shaping.optimizer",
        "ao_shaping.runners",
    )

    def _imported_modules(self, path: Path) -> list[str]:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        mods: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                mods.append(node.module or "")
        return mods

    def test_package_modules_have_no_forbidden_imports(self) -> None:
        modules = sorted(PACKAGE_DIR.glob("*.py"))
        assert modules, "no package modules found"
        for path in modules:
            for mod in self._imported_modules(path):
                assert not mod.startswith(self.FORBIDDEN_PREFIXES), (
                    f"{path.name} imports forbidden module {mod!r}"
                )


class TestBehaviourThroughCanonicalPackage:
    """Hand-computed smoke checks via the canonical ``target`` package."""

    def test_create_target_shape_square(self) -> None:
        out = target_pkg.create_target_shape("square", 7, side=3)
        assert out.shape == (7, 7)
        assert out.sum() == 9.0

    def test_target_shape_roi(self) -> None:
        roi = target_pkg.target_shape_roi((10, 10), (5, 5), "square", 3)
        assert roi.dtype == bool
        assert roi.sum() == 9

    def test_tracking_choices(self) -> None:
        assert set(target_pkg.TARGET_SHAPE_CHOICES) == {
            "circle",
            "square",
            "rectangle",
            "annular",
            "grid",
            "cross",
            "gaussian",
            "pentagon",
            "triangle",
            "star",
            "spot",
            "airy",
        }

    def test_square_amplitude_and_mask(self) -> None:
        expected = np.zeros((6, 6))
        expected[1:5, 1:5] = 1.0
        out = target_pkg.build_square_target_amplitude(6, 6, 4)
        assert np.array_equal(out, expected)
        mask = target_pkg.square_mask((6, 6), cy=3, cx=3, side=4)
        assert mask.dtype == bool
        assert np.array_equal(mask, expected.astype(bool))
