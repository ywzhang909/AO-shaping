"""#262 ablation: deployed-path metrics for Sobel off vs on."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path.insert(0, r"D:\Projects\TIFO\AO-shaping\src")
sys.path.insert(0, r"D:\Projects\TIFO\AO-shaping\scripts\slm")

DATASET = Path(r"D:\Projects\TIFO\AO-shaping\data\debug\slm_transfer\b1_single_mode_train_20261203"
               r"\derived\refit_forward_20261207\dataset")

from phase_b_correction_eval_20261209 import _predict, row_metrics, summary
from ao_shaping.algorithm.signal_processing.differentiable_defocus_uniformity import (
    FrozenDefocusForward,
    _torch,
    load_frozen_parameters,
)
from ao_shaping.tools.slm.transfer import fit as fitmod


def score(ckpt: Path) -> dict:
    torch = _torch()
    params = load_frozen_parameters(ckpt)
    rows, phases, images, xy, _m, _r, _t = fitmod.load_dataset(DATASET, 128, 160)
    val_idx = [i for i, r in enumerate(rows) if r.get("split") == "validation"]
    model = FrozenDefocusForward(params, xy, device="cpu")
    phases_t = torch.tensor(np.asarray(phases)[val_idx], dtype=torch.float32)
    pred = _predict(model, phases_t, torch, batched=True)
    meas = np.asarray(images)[val_idx]
    metrics = [row_metrics(pred[i], meas[i]) for i in range(len(val_idx))]
    out = {k: summary(metrics, k) for k in ("correlation", "relative_l2", "cv_abs_error")}
    out["positive_rows"] = int(sum(1 for m in metrics if m["correlation"] > 0))
    return out


evidence = {}
for tag in ("S_off", "S_on_p001", "S_on_p01"):
    ckpt = RUNS / tag / "frozen_parameters.json"
    res = json.loads((RUNS / tag / "result.json").read_text(encoding="utf-8"))
    d = score(ckpt)
    evidence[tag] = {"final_loss": res["loss"], "deployed": d}
    print(tag, "loss", f"{res['loss']:.6g}",
          "| corr", f"{d['correlation']['median']:.6f}",
          "| l2", f"{d['relative_l2']['median']:.6f}",
          "| cv", f"{d['cv_abs_error']['median']:.6f}",
          "| pos", d["positive_rows"], flush=True)

off = evidence["S_off"]["deployed"]
for tag in ("S_on_p001", "S_on_p01"):
    d = evidence[tag]["deployed"]
    evidence[f"{tag}_delta_vs_off"] = {
        k: {"delta": d[k]["median"] - off[k]["median"],
            "better": (d[k]["median"] > off[k]["median"]) if k == "correlation"
                      else (d[k]["median"] < off[k]["median"])}
        for k in ("correlation", "relative_l2", "cv_abs_error")}
    print(tag, "delta", json.dumps(evidence[f"{tag}_delta_vs_off"]))

(HERE / "ablation_deployed.json").write_text(
    json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")