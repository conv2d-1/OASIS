"""Load fixed weights or pair checkpoints by training seed and update."""

import json
import re
import warnings
from collections.abc import Iterator
from pathlib import Path

from agents.base import Agent
from agents.factory import build_agent


def milestones(directory: Path) -> dict[int, Path]:
    """Index the step files written by training.async_othello.Checkpoints."""
    files = {}
    for path in (directory / "milestones").glob("step-*.pth.tar"):
        step = path.name.removeprefix("step-").removesuffix(".pth.tar")
        files[int(step)] = path
    return files


def training_records(directory: Path, algorithm: str, seed: int) -> Iterator[dict]:
    """
    Check the algorithm and seed each time training resumes.
    Older runs recorded the seed only in the supervisor log.
    """
    supervisor = directory / "supervisor.log"
    if supervisor.exists():
        text = supervisor.read_text(encoding="utf-8")
        seeds = {int(value) for value in re.findall(r"\bseed=(\d+)", text)}
        if seeds and seeds != {seed}:
            raise ValueError(f"Training seed mismatch in {supervisor}")

    with (directory / "train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "start":
                wrong_seed = "seed" in row and row["seed"] != seed
                if row["algorithm"] != algorithm or wrong_seed:
                    raise ValueError(f"Training algorithm or seed mismatch in {directory}")
            yield row


def pair_checkpoints(players: dict, root: Path, steps: list[int] | str) -> Iterator[tuple]:
    """
    Yield the training seed, update and player settings for each match.

    A player with a fixed checkpoint keeps the same weights at every step.
    When both players have training runs, pair them by seed before selecting steps.
    """
    runs = {}
    for side, player in players.items():
        if "runs" in player:
            runs[side] = player["runs"]

    if not runs:
        raise ValueError("A steps comparison needs at least one player with training runs")

    seeds = set(next(iter(runs.values())))
    for group in runs.values():
        if set(group) != seeds:
            raise ValueError("Both players must have the same training seeds")

    for seed in sorted(seeds):
        files = {}
        positions = {}
        for side, group in runs.items():
            directory = root / group[seed]
            files[side] = milestones(directory)

            # The same update can correspond to different numbers of training positions.
            if (directory / "train.jsonl").exists():
                algorithm = players[side]["type"]
                records = training_records(directory, algorithm, seed)
                positions[side] = {
                    row["updates"]: row["positions"]
                    for row in records
                    if row["event"] == "milestone"
                }

        selected = steps
        if steps == "common":
            step_sets = [set(paths) for paths in files.values()]
            selected = sorted(set.intersection(*step_sets))

        if not selected:
            raise ValueError(f"No paired checkpoints for seed {seed}")

        for step in selected:
            pair = players.copy()
            for side, paths in files.items():
                if step not in paths:
                    folder = runs[side][seed]
                    raise FileNotFoundError(f"{folder} has no checkpoint at update {step}")

                player = players[side].copy()
                player["checkpoint"] = str(paths[step])
                player["updates"] = step
                if side in positions:
                    if step in positions[side]:
                        player["positions"] = positions[side][step]
                    else:
                        warnings.warn(
                            f"No milestone for update {step} in {runs[side][seed]}/train.jsonl. "
                            "Leaving positions unset.",
                            stacklevel=2,
                        )
                pair[side] = player

            yield seed, step, pair


def load_player(
    game, config: dict, root: Path, *, device: str | None = None
) -> tuple[Agent, dict]:
    """Return the agent and its effective settings for the game log."""
    config = config.copy()
    if "checkpoint" in config:
        path = root / config["checkpoint"]
        config["checkpoint"] = str(path.resolve(strict=True))

    agent = build_agent(root, game, config, device=device)
    if agent is None:
        raise ValueError("Batch evaluation requires two AI players")

    info = {
        "name": config["name"],
        "type": config["type"],
    }

    if "checkpoint" in config:
        model = agent.model
        if device == "cpu" and model.device.type != "cpu":
            raise RuntimeError(f"Expected CPU inference, got {model.device}")

        updates = model.checkpoint_updates
        if "updates" in config and updates != config["updates"]:
            raise ValueError(
                f"{config['checkpoint']} contains {updates} updates, expected {config['updates']}"
            )

        info["checkpoint"] = config["checkpoint"]
        info["updates"] = updates
        info["device"] = str(model.device)
        if "positions" in config:
            info["positions"] = config["positions"]

    if hasattr(agent, "args"):
        info["simulations"] = agent.args.numMCTSSims
        info["cpuct"] = agent.args.cpuct

    if hasattr(agent, "depth"):
        info["depth"] = agent.depth

    return agent, info
