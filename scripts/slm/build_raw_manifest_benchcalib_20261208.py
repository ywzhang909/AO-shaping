# -*- coding: utf-8 -*-
"""构建本车道原始（未入库）数据文件的 sha256/路径清单。

本脚本**不占用任何硬件**，只扫描本车道 ``data/debug/bench_forward_calib_20261208/``
下应保持被 ``.gitignore`` 忽略的原始数据（``.npy`` / ``.npz`` 与 pupil 原始扫描剖面
``.brnh`` / ``.json``），逐个计算 sha256，输出清单 JSON。

用途：白名单只入库小体积 JSON 证据；原始数据不入库，但保留路径+sha256 清单，
使克隆复算可区分「可从库复算的指标」与「只能追溯、不能从克隆重算的指标」。

输出：``data/debug/bench_forward_calib_20261208/raw_manifest_benchcalib_20261208.json``

口径：
* 只列 ``.npy`` / ``.npz`` 与 ``pupil/`` 下的原始扫描剖面；其他小 JSON 属白名单，
  由入库流程管理，不在本清单内。
* sha256 为大写十六进制。
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

LOG = logging.getLogger("ao_shaping.slm.build_raw_manifest_benchcalib_20261208")

REPO_ROOT = Path(__file__).resolve().parents[2]
LANE_DATA = REPO_ROOT / "data" / "debug" / "bench_forward_calib_20261208"
OUT_JSON = LANE_DATA / "raw_manifest_benchcalib_20261208.json"

_RAW_EXTS = (".npy", ".npz")
_PUPIL_DIR = "pupil"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _is_raw(rel: str) -> bool:
    p = Path(rel)
    if p.suffix.lower() in _RAW_EXTS:
        return True
    # pupil 原始扫描剖面：位于 pupil/ 下的 .brnh / .json（落盘产物，非白名单 JSON）
    if _PUPIL_DIR in p.parts and p.suffix.lower() in (".brnh", ".json"):
        return True
    return False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    entries: list[dict[str, Any]] = []
    for f in sorted(LANE_DATA.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(LANE_DATA).as_posix()
        if not _is_raw(rel):
            continue
        entries.append(
            {
                "path": rel,
                "bytes": f.stat().st_size,
                "sha256": _sha256(f),
            }
        )
    manifest = {
        "script": "scripts/slm/build_raw_manifest_benchcalib_20261208.py",
        "lane": "bench_forward_calib_20261208",
        "note": (
            "raw data NOT tracked in git (kept ignored by .gitignore data/*); "
            "this manifest records path + sha256 so a clone can verify the raw "
            "data it references is unchanged. Not recomputable from the clone."
        ),
        "raw_files": entries,
        "count": len(entries),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    LOG.info("wrote %s (%d raw files)", OUT_JSON, len(entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
