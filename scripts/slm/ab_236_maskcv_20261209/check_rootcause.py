"""Check the root-cause claim: CV measured inside the lane mask vs full frame."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Projects\TIFO\AO-shaping\src")
from ao_shaping.tools.slm.transfer import fit as fitmod

DATASET = Path(r"D:\Projects\TIFO\AO-shaping\data\debug\slm_transfer\b1_single_mode_train_20261203"
               r"\derived\refit_forward_20261207\dataset")
rows, phases, images, xy, _m, _r, train = fitmod.load_dataset(DATASET, 128, 160)
val = np.asarray(images)[[i for i, r in enumerate(rows) if r.get("split") == "validation"]]
c = val.shape[1] // 2
out = {}
for half in (4, 15, 30, 76):
    box = val[:, c - half:c + half + 1, c - half:c + half + 1]
    cv_full = val.std(axis=(1, 2)) / val.mean(axis=(1, 2))
    cv_box = box.std(axis=(1, 2)) / box.mean(axis=(1, 2))
    out[f"half={half}"] = {
        "cv_full_median": float(np.median(cv_full)),
        "cv_core_median": float(np.median(cv_box)),
        "cv_core_min": float(cv_box.min()),
        "cv_core_max": float(cv_box.max()),
        "abs_cv_error_core_median": float(np.median(np.abs(cv_box - cv_full))),
    }
for k, v in out.items():
    print(k, {kk: round(vv, 4) for kk, vv in v.items()})