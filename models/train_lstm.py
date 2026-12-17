# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
"""Train a Sat-, Meteo- or Fusion-LSTM with NeuralHydrology from a results/cv/<model>/config.yml.

Cross-validation fold k: trains on processed_data/splits/fold_k/train_basins.txt, validates every
epoch on fold_k/val_basins.txt, seed = config seed + k.
Final model (--final): trains on every non-test station for --epochs epochs (mean of the CV best
epochs, see results/cv/<model>/summary.json) and evaluates once on the test stations.

Usage:
    python models/train_lstm.py --config results/cv/fusion/config.yml --fold 0
    python models/train_lstm.py --config results/cv/fusion/config.yml --final --epochs 26
"""

import argparse
import sys
from pathlib import Path

import yaml
from neuralhydrology.datasetzoo import register_dataset
from neuralhydrology.training.train import start_training
from neuralhydrology.utils.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from nh_dataset import SwotDischargeDataset  # noqa: E402

register_dataset("swot_discharge", SwotDischargeDataset)


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("processed_data"))
    p.add_argument("--run-dir", type=Path, default=Path("runs"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=int, choices=range(5))
    g.add_argument("--final", action="store_true")
    p.add_argument("--epochs", type=int, default=None, help="Required with --final.")
    args = p.parse_args()
    if args.final and args.epochs is None:
        p.error("--final requires --epochs")

    cfg = yaml.safe_load(args.config.read_text())
    splits = args.data_dir / "splits"
    model = args.config.parent.name
    cfg.update(
        {
            "dataset": "swot_discharge",
            "data_dir": str(args.data_dir.resolve()),
            "run_dir": str(args.run_dir.resolve()),
            "device": cfg.get("device", "cuda:0"),
            "metrics": ["NSE", "KGE"],
            "save_validation_results": True,
            "log_tensorboard": False,
            "allow_subsequent_nan_losses": 10,
        }
    )
    for period in ("validation", "test"):
        cfg[f"{period}_start_date"] = cfg["train_start_date"]
        cfg[f"{period}_end_date"] = cfg["train_end_date"]
    test_file = splits / "test_basins.txt"
    cfg["test_basin_file"] = str(test_file.resolve())

    if args.final:
        test = set(test_file.read_text().split())
        basins = (args.data_dir / "basins.txt").read_text().split()
        train_file = args.run_dir / f"{model}_final_train_basins.txt"
        args.run_dir.mkdir(parents=True, exist_ok=True)
        train_file.write_text("\n".join(b for b in basins if b not in test) + "\n")
        cfg.update(
            {
                "experiment_name": f"{model}_final",
                "epochs": args.epochs,
                "train_basin_file": str(train_file.resolve()),
                "validation_basin_file": str(test_file.resolve()),
                "validate_every": args.epochs,
                "save_weights_every": args.epochs,
            }
        )
    else:
        fold = splits / f"fold_{args.fold}"
        cfg.update(
            {
                "experiment_name": f"{model}_fold{args.fold}",
                "seed": int(cfg["seed"]) + args.fold,
                "train_basin_file": str((fold / "train_basins.txt").resolve()),
                "validation_basin_file": str((fold / "val_basins.txt").resolve()),
                "validate_every": 1,
                "save_weights_every": 1,
            }
        )
    with Path(cfg["validation_basin_file"]).open() as f:
        cfg["validate_n_random_basins"] = sum(1 for line in f if line.strip())
    start_training(Config(cfg))


if __name__ == "__main__":
    main()
