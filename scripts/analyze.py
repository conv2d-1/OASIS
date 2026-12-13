"""Plot training logs or replay saved matches and rebuild their score plots."""

import argparse
import csv
from pathlib import Path

import yaml

from evaluation.checkpoints import training_records
from evaluation.metrics import summarize
from evaluation.plots import evaluation_figures, training_curves

TRAINING_COLUMNS = [
    "updates",
    "games",
    "positions",
    "restarts",
    "batch_size",
    "policy_loss",
    "value_loss",
    "regret_loss",
    "ranking_loss",
]


def analyze_training(path: Path) -> Path:
    """Collect the logged batches for each player and training seed."""
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    root = (path.parent / config.get("checkpoint_dir", ".")).resolve()
    runs = {}
    for name, player in config["players"].items():
        for seed, folder in player.get("runs", {}).items():
            rows = []
            for record in training_records(root / folder, player["type"], seed):
                if record["event"] == "metrics" and "policy_loss" in record:
                    rows.append(record)

            if not rows:
                raise ValueError(f"No loss records in {folder}/train.jsonl")
            runs[name, seed] = rows

    if not runs:
        raise ValueError("Training analysis needs players with a runs mapping")

    output = (path.parent / config["output_dir"]).resolve() / path.stem
    output.mkdir(parents=True, exist_ok=True)

    config["checkpoint_dir"] = str(root)
    config["output_dir"] = str(output.parent)
    with (output / "config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)

    with (output / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["player", "training_seed", *TRAINING_COLUMNS])
        for (name, seed), rows in runs.items():
            for row in rows:
                values = [row.get(column) for column in TRAINING_COLUMNS]
                writer.writerow([name, seed, *values])

    training_curves(runs, output / "figures")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="directory with games.jsonl and config.yaml")
    source.add_argument("--config", type=Path, help="plot the training runs in this YAML file")
    args = parser.parse_args()

    if args.config:
        output = analyze_training(args.config.resolve())
        print(output)
        return

    rows = summarize(args.input, replay=True)
    evaluation_figures(rows, args.input / "figures")

    games = sum(row["games"] for row in rows)
    print(f"Verified {games} games in {args.input.resolve()}")


if __name__ == "__main__":
    main()
