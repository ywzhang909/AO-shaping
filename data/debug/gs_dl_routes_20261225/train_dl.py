"""Train one route: dd | tpd | physennet | hybrid.

Usage:
    .venv\\Scripts\\python.exe train_dl.py --route dd
"""

from __future__ import annotations

import argparse
import json

import torch

import bench
from bench import RESULTS_DIR, WEIGHTS_DIR, OpticalSystem, load_config, resolve_device
import routes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", required=True, choices=["dd", "tpd", "physennet", "hybrid"])
    parser.add_argument("--epochs", type=int, default=None, help="override epoch count (smoke)")
    args = parser.parse_args()

    config = load_config()
    device = resolve_device(config["device"])
    system = OpticalSystem(config, device)
    train_set = routes.load_split_tensors("train", system)
    val_set = routes.load_split_tensors("val", system)
    train_cfg = config["training"]
    epochs = int(args.epochs) if args.epochs is not None else None

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = WEIGHTS_DIR / f"{args.route}.pt"
    hist_path = RESULTS_DIR / f"history_{args.route}.json"

    if args.route == "dd":
        model = routes.build_model("dd", config)
        hist = routes.train_model(
            kind="dd", model=model, system=system, train_set=train_set, val_set=val_set,
            epochs=epochs or int(train_cfg["dd_epochs"]),
            lr=float(train_cfg.get("dd_lr", train_cfg["lr"])),
            weight_decay=float(train_cfg["weight_decay"]),
            batch_size=int(train_cfg["batch_size"]), seed=int(train_cfg["seed"]),
            label_weight=1.0, physics_weight=0.0, ckpt_path=ckpt,
        )
        with open(hist_path, "w", encoding="utf-8") as handle:
            json.dump(hist, handle, indent=2)
    elif args.route == "tpd":
        model = routes.build_model("tpd", config)
        hist = routes.train_model(
            kind="tpd", model=model, system=system, train_set=train_set, val_set=val_set,
            epochs=epochs or int(train_cfg["tpd_epochs"]), lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            batch_size=int(train_cfg["batch_size"]), seed=int(train_cfg["seed"]),
            label_weight=0.0, physics_weight=1.0, ckpt_path=ckpt,
        )
        with open(hist_path, "w", encoding="utf-8") as handle:
            json.dump(hist, handle, indent=2)
    elif args.route == "physennet":
        model = routes.build_model("physennet", config)
        pre_ckpt = WEIGHTS_DIR / "physennet_pretrain.pt"
        hist_pre = routes.train_model(
            kind="physennet_pretrain", model=model, system=system,
            train_set=train_set, val_set=val_set,
            epochs=epochs or int(train_cfg["physennet_pretrain_epochs"]),
            lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]),
            batch_size=int(train_cfg["batch_size"]), seed=int(train_cfg["seed"]) + 1,
            label_weight=1.0, physics_weight=0.0, ckpt_path=pre_ckpt,
        )
        hist = routes.train_model(
            kind="physennet", model=model, system=system, train_set=train_set, val_set=val_set,
            epochs=epochs or int(train_cfg["physennet_finetune_epochs"]),
            lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]),
            batch_size=int(train_cfg["batch_size"]), seed=int(train_cfg["seed"]) + 2,
            label_weight=0.0, physics_weight=1.0, fine_tune_from=pre_ckpt, ckpt_path=ckpt,
        )
        hist["pretrain"] = hist_pre
        with open(hist_path, "w", encoding="utf-8") as handle:
            json.dump(hist, handle, indent=2)
    else:  # hybrid
        model = routes.build_model("hybrid", config)
        hist = routes.train_model(
            kind="hybrid", model=model, system=system, train_set=train_set, val_set=val_set,
            epochs=epochs or int(train_cfg["hybrid_epochs"]), lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            batch_size=int(train_cfg["batch_size"]), seed=int(train_cfg["seed"]),
            label_weight=1.0, physics_weight=float(train_cfg["hybrid_physics_weight"]),
            ckpt_path=ckpt,
        )
        with open(hist_path, "w", encoding="utf-8") as handle:
            json.dump(hist, handle, indent=2)
    print(f"{args.route}: best_val_rel_intensity_error="
          f"{hist['best_val_rel_intensity_error']:.4f} elapsed={hist['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
