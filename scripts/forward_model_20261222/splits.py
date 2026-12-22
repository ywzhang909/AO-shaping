"""严格按冻结预注册划分样本，重复帧只合并、不作独立样本。"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "debug" / "forward_model_20261222"
META_PATH = WORK / "dataset" / "dataset_meta.json"
SPLIT_SEED = 20261222


def load_meta() -> dict[str, Any]:
    """Load derived dataset metadata produced by build_dataset.py."""
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def by_key(records: list[dict[str, Any]], key_field: str = "gray_sha256") -> dict[str, list[int]]:
    """Group frame indices by unique command hash, preserving capture order."""
    groups: dict[str, list[int]] = defaultdict(list)
    for pos, rec in enumerate(records):
        groups[str(rec[key_field])].append(pos)
    return dict(groups)


def deterministic_split(keys: list[str], *, seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Split unique keys 80/20 by a deterministic SHA256 ordering."""
    ordered = sorted(keys, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())
    cut = int(round(0.8 * len(ordered)))
    return ordered[:cut], ordered[cut:]


def holdout_frames(meta: dict[str, Any]) -> dict[int, list[int]]:
    """Return probe_id -> 6 chronological frame positions for the 30 frozen holdouts."""
    groups: dict[int, list[int]] = defaultdict(list)
    for pos, rec in enumerate(meta["A"]["records"]):
        if rec["group"] == "holdout":
            groups[int(rec["probe_id"])].append(pos)
    return {pid: sorted(frames, key=lambda i: meta["A"]["records"][i]["frame_index"]) for pid, frames in sorted(groups.items())}


def domain_c_test_keys(meta: dict[str, Any]) -> dict[str, Any]:
    """Resolve the frozen C-domain test set and disclose A-domain overlap."""
    c_manifest = ROOT / "data" / "debug" / "sim2f_issue272_onsite_20261222" / "capture_20261222T0836Z" / "manifest.json"
    manifest = json.loads(c_manifest.read_text(encoding="utf-8"))
    c_rows = [r for r in manifest["frames"] if r.get("gray_file")]
    a_lut_values: set[int] = set()
    c_lut_values: dict[str, int] = {}
    for rec in meta["A"]["records"]:
        if rec["group"] == "lut":
            a_lut_values.add(int(rec["frame_index"]))
    for row in c_rows:
        name = str(row["gray_file"])
        if "lut_g" in name:
            token = name.split("lut_g")[-1].split("_")[0].split(".")[0]
            if token.isdigit():
                c_lut_values[str(row["gray_sha256"])] = int(token)
    # A-domain LUT gray values are read from the frozen pattern generator, not from frame indices.
    from scripts.slm.issue272_patterns import plan  # noqa: PLC0415

    a_values = set()
    for spec in plan(993):
        if spec.get("group") == "lut":
            for key in ("low", "high", "value", "g0", "g1"):
                if key in spec and isinstance(spec[key], int):
                    a_values.add(spec[key])
    exclusive = sorted({k for k, val in c_lut_values.items() if val not in a_values})
    return {
        "a_lut_values": sorted(a_values),
        "c_lut_values": sorted(set(c_lut_values.values())),
        "c_lut_keys": sorted(c_lut_values),
        "exclusive_keys": exclusive,
        "fallback_all_unique": len(exclusive) == 0,
    }


def build(meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute every frozen split from the derived metadata."""
    meta = meta or load_meta()
    holdout = holdout_frames(meta)
    a_nonholdout: list[dict[str, Any]] = []
    for pos, rec in enumerate(meta["A"]["records"]):
        if rec["group"] != "holdout":
            a_nonholdout.append({**rec, "_pos": pos})
    a_groups = by_key(a_nonholdout, "gray_sha256")
    train_keys, val_keys = deterministic_split(sorted(a_groups))
    a_train = [a_nonholdout[i]["_pos"] for k in train_keys for i in a_groups[k]]
    a_val = [a_nonholdout[i]["_pos"] for k in val_keys for i in a_groups[k]]

    b_groups = by_key(meta["B"]["records"])
    b_test_keys = [k for k, idxs in b_groups.items() if meta["B"]["records"][idxs[0]]["group"] == "diff"]
    b_train_keys = [k for k in b_groups if k not in b_test_keys]
    b_test = [i for k in sorted(b_test_keys) for i in b_groups[k]]
    b_train = [i for k in sorted(b_train_keys) for i in b_groups[k]]

    c_info = domain_c_test_keys(meta)
    c_groups = by_key(meta["C"]["records"])
    c_keys = sorted(c_groups)
    c_test_keys = c_info["exclusive_keys"] or c_keys
    c_test = [i for k in c_test_keys for i in c_groups[k]]
    c_train = [i for k in c_keys if k not in c_test_keys for i in c_groups[k]]

    d_groups = by_key(meta["D"]["records"])
    d_keys = sorted(d_groups)
    d_test_keys = d_keys[::5]
    d_test = [i for k in d_test_keys for i in d_groups[k]]
    d_train = [i for k in d_keys if k not in d_test_keys for i in d_groups[k]]

    return {
        "holdout": {str(k): v for k, v in holdout.items()},
        "A_train": a_train,
        "A_val": a_val,
        "A_train_keys": train_keys,
        "A_val_keys": val_keys,
        "B_train": b_train,
        "B_test": b_test,
        "B_test_keys": sorted(b_test_keys),
        "C_train": c_train,
        "C_test": c_test,
        "C_test_keys": sorted(c_test_keys),
        "C_disclosure": c_info,
        "D_train": d_train,
        "D_test": d_test,
        "D_test_keys": d_test_keys,
    }


def averaged_samples(data: np.ndarray, indices: list[int]) -> np.ndarray:
    """Average repeat frames of one unique command into a single sample."""
    return data[indices].mean(axis=0)


def main() -> None:
    """Print the frozen split summary for audit."""
    meta = load_meta()
    splits = build(meta)
    print("holdout unique:", len(splits["holdout"]))
    print("A train/val frames:", len(splits["A_train"]), len(splits["A_val"]),
          "unique:", len(splits["A_train_keys"]), len(splits["A_val_keys"]))
    for domain in "BCD":
        print(f"{domain} train/test frames:", len(splits[f"{domain}_train"]), len(splits[f"{domain}_test"]),
              "test unique:", len(splits[f"{domain}_test_keys"]))
    print("C disclosure:", {k: v for k, v in splits["C_disclosure"].items() if k != "a_lut_values"})


if __name__ == "__main__":
    main()
