"""Shared numeric pieces used by both offline tasks.

Everything here is plain numpy/torch: no statistics and no metric definitions
live in this package, those come from :mod:`ml.zernike.eval_stats` and
:mod:`ml.zernike.metrics`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: Repo-relative root for every artefact this experiment writes.  Physical-device
#: data of the bench also lives under ``data/debug``; offline runs keep the same
#: root so a report figure and its raw JSON are never far apart.
DEFAULT_ROOT = Path("data/debug/jepa")


def run_dir(run_id: str, *, root: Path | None = None) -> Path:
    """Create and return ``<root>/<run_id>``."""
    base = (Path(root) if root is not None else DEFAULT_ROOT) / run_id
    base.mkdir(parents=True, exist_ok=True)
    return base


def resolve_device(spec: str | None) -> str:
    """Map a CLI device request to what this machine can actually use.

    ``None``/``"auto"`` picks CUDA when torch sees it, ``"cpu"`` always stays on
    the CPU (the degraded path required by the protocol's compute budget).
    """
    import torch

    if spec in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if spec not in ("cpu", "cuda"):
        raise ValueError(f"unknown device request: {spec!r}")
    if spec == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but torch.cuda.is_available() is False")
    return spec


def to_jsonable(value: Any) -> Any:
    """Recursively convert dataclasses, tensors, numpy scalars and paths."""
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach"):  # torch tensor, without importing torch here
        return value.detach().cpu().numpy().tolist()
    return value


def write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically enough for a shared worktree (tmp + replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]], *, columns: list[str]) -> None:
    """Write a CSV in the frozen column order (order is part of the contract)."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def sha256_of(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
