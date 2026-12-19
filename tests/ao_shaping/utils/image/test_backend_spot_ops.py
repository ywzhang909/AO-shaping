"""后端惰性加载、解析语义与 GPU 失败回退。"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from ao_shaping.utils.image import backend, region_ops
from _spot_ops_helpers import requires_gpu


def test_backend_module_does_not_import_cuda_at_module_scope() -> None:
    """模块级 AST 中不得出现 torch/cupy 导入。"""
    path = Path(backend.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module.split(".")[0])
    assert "torch" not in imported
    assert "cupy" not in imported
    assert "cupyx" not in imported


def test_resolve_backend_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    assert backend.resolve_backend("cpu") == "cpu"
    monkeypatch.setattr(backend, "available", lambda: True)
    assert backend.resolve_backend("auto") == "gpu"
    assert backend.resolve_backend("gpu") == "gpu"
    monkeypatch.setattr(backend, "available", lambda: False)
    assert backend.resolve_backend("auto") == "cpu"
    assert backend.resolve_backend("gpu") == "cpu"
    with pytest.raises(ValueError):
        backend.resolve_backend("tpu")


@requires_gpu
def test_warmup_reports_ready() -> None:
    assert backend.warmup() is True
    assert backend.device_name() != "CPU"


@pytest.mark.parametrize(
    "error_type", [RuntimeError, MemoryError, Exception], ids=["runtime", "oom", "other"]
)
def test_gpu_runtime_failure_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """GPU 路径抛任意运行异常时返回 CPU 结果并记录去向。"""
    warnings: list[str] = []
    monkeypatch.setattr(backend, "resolve_backend", lambda requested: "gpu")
    monkeypatch.setattr(
        backend.logger,
        "warning",
        lambda message, *args: warnings.append(message.format(*args)),
    )

    def broken_cupy() -> object:
        raise error_type("模拟GPU异常")

    monkeypatch.setattr(backend, "_cupy", broken_cupy)
    image = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    result = region_ops.box_mean(image, backend="gpu")
    np.testing.assert_array_equal(result, region_ops.box_mean(image, backend="cpu"))
    assert any("盒式均值" in item and "去向=CPU" in item for item in warnings)

