"""Run the matches in an evaluation schedule."""

import json
import subprocess
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from tqdm import tqdm

from evaluation.checkpoints import load_player, pair_checkpoints
from evaluation.metrics import summarize
from games import make_game
from training.evaluator import Arena


@dataclass(frozen=True)
class Match:
    """One pair of players with fixed weights and search settings."""

    players: dict
    parameter: str = ""
    value: int | float | None = None
    training_seed: int | None = None

    def __str__(self) -> str:
        first = self.players["player1"]["name"]
        second = self.players["player2"]["name"]
        label = f"{first} vs {second}"

        if self.parameter:
            label += f" {self.parameter}={self.value}"
        if self.training_seed is not None:
            label += f" seed={self.training_seed}"
        return label


def read_openings(settings: dict, directory: Path) -> list[list[int]]:
    """
    Read the opening moves in the order they appear in the schedule.
    A saved game log contains both colors of the same opening.
    """
    if "from_jsonl" not in settings:
        return settings["moves"][:settings.get("limit")]

    pairs = {}
    path = directory / settings["from_jsonl"]
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["event"] != "game":
                continue

            pair = row["pair"]
            opening = row["opening"]
            if pair in pairs and pairs[pair] != opening:
                raise ValueError(f"Inconsistent openings for pair {pair}")
            pairs[pair] = opening

    return list(pairs.values())[:settings.get("limit")]


def matchups(config: dict, root: Path) -> Iterator[Match]:
    """
    Expand each entry into matches. A sweep changes one search parameter.
    A step comparison selects weights for each training seed and update.
    """
    for entry in config["matches"]:
        if "sweep" in entry and "steps" in entry:
            raise ValueError("Use separate matches for search sweeps and training steps")

        players = {}
        for side in ("player1", "player2"):
            name = entry[side]
            player = config["players"][name].copy()
            player["name"] = name
            players[side] = player

        if "steps" in entry:
            for seed, step, pair in pair_checkpoints(players, root, entry["steps"]):
                yield Match(pair, parameter="updates", value=step, training_seed=seed)

        elif "sweep" in entry:
            (axis, values), = entry["sweep"].items()
            side, parameter = axis.split(".")
            for value in values:
                pair = players.copy()
                pair[side] = players[side].copy()
                pair[side][parameter] = value
                yield Match(pair, parameter=axis, value=value)

        else:
            yield Match(players)


class _GameRunner:
    """
    Each process keeps the players for its current match.
    Arena resets both search trees at the start of each game.
    """

    def __init__(self, game, root, trials, openings, seed, device):
        self.game = game
        self.root = root
        self.trials = trials
        self.openings = openings
        self.seed = seed
        self.device = device

        self.current_trial = None
        self.players = None
        self.info = None

    def load_match(self, trial: int) -> None:
        match = self.trials[trial]
        first = match.players["player1"]
        second = match.players["player2"]

        player1, info1 = load_player(self.game, first, self.root, device=self.device)
        player2, info2 = load_player(self.game, second, self.root, device=self.device)
        self.players = (player1, player2)
        self.info = {
            "trial": trial,
            "player1": info1,
            "player2": info2,
            "parameter": match.parameter,
            "value": match.value,
            "training_seed": match.training_seed,
        }

        # Check the value the agent actually uses after construction.
        if "." in match.parameter:
            side, parameter = match.parameter.split(".")
            if self.info[side][parameter] != match.value:
                raise ValueError(f"{match.parameter} did not take the requested value {match.value}")

        self.current_trial = trial

    def play(self, job: tuple[int, int, int]) -> dict:
        """
        Play one opening with player1 as black (1) or white (-1).
        Record the outcome and the final disc margin from player1's side.
        """
        trial, pair, side = job
        if trial != self.current_trial:
            self.load_match(trial)

        # The same opening and color use the same seed in every match.
        opening = self.openings[pair]
        game_seed = self.seed + 2 * pair + int(side == -1)
        np.random.seed(game_seed)

        black, white = self.players
        if side == -1:
            black, white = white, black

        start = perf_counter()
        arena = Arena(black, white, self.game)
        board, moves, seconds = arena.play_opening(opening)
        elapsed = perf_counter() - start

        row = {
            **self.info,
            "event": "game",
            "pair": pair,
            "opening": opening,
            "side": side,
            "seed": game_seed,
            "moves": moves,
            "ply": len(moves),
            "outcome": int(self.game.getGameEnded(board, side)),
            "seconds": elapsed,
            "player1_seconds": sum(seconds[side]),
            "player2_seconds": sum(seconds[-side]),
            "player1_moves": len(seconds[side]),
            "player2_moves": len(seconds[-side]),
        }
        if self.game.name == "othello":
            row["disc_margin"] = int(self.game.getScore(board, side))

        return row


# Each spawned process receives the schedule once. Jobs carry only three indices.
_worker: _GameRunner


def _init_worker(runner: _GameRunner, threads: int) -> None:
    global _worker

    torch.set_num_threads(threads)
    actual_threads = torch.get_num_threads()
    if actual_threads != threads:
        raise RuntimeError(f"Expected {threads} PyTorch threads, got {actual_threads}")

    _worker = runner


def _play_in_worker(job: tuple[int, int, int]) -> dict:
    return _worker.play(job)


def _play_series(runner: _GameRunner, sides: tuple, workers: int, threads: int) -> Iterator[dict]:
    trials = range(len(runner.trials))
    openings = range(len(runner.openings))
    jobs = product(trials, openings, sides)

    if workers == 1:
        torch.set_num_threads(threads)
        for job in jobs:
            yield runner.play(job)
        return

    # Keep the game log in schedule order even when workers finish out of order.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(runner, threads),
    ) as pool:
        yield from pool.map(_play_in_worker, jobs)


def _print_plan(config: dict, trials: list[Match], root: Path) -> None:
    names = dict.fromkeys(entry["name"] for entry in config["matches"] if "name" in entry)
    if names:
        print("Available --match values:", ", ".join(names))

    for match in trials:
        print(match)
        for player in match.players.values():
            if "checkpoint" in player:
                path = root / player["checkpoint"]
                print(" ", path.resolve(strict=True))


def _create_run(path: Path, config: dict) -> Path:
    """Save the resolved configuration and software versions before the first game."""
    run = f"{path.stem}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    output = Path(config["output_dir"]) / run
    output.mkdir(parents=True)

    repo = Path(__file__).resolve().parents[1]
    revision = None
    if (repo / ".git").exists():
        command = ["git", "describe", "--always", "--dirty"]
        revision = subprocess.check_output(command, cwd=repo, text=True).strip()

    config["source"] = {
        "revision": revision,
        "config": str(path),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cpu_threads": config["cpu_threads"],
    }
    if config["game"] == "othello":
        config["source"]["forced_pass"] = "automatic"

    with (output / "config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)

    return output


def run_series(
    path: Path,
    *,
    match_name: str | None = None,
    workers: int | None = None,
    plan: bool = False,
    plots: bool = False,
) -> Path | None:
    """
    Run the selected matches on the same openings.

    Return the directory containing the games and scores. With plan enabled,
    print the schedule and checkpoint paths without creating a run.
    """
    path = path.resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if match_name is not None:
        matches = config["matches"]
        config["matches"] = [entry for entry in matches if entry.get("name") == match_name]
        if not config["matches"]:
            raise ValueError(f"No match named {match_name!r} in {path.name}")

    game = make_game(config["game"], config["board_size"])
    root = (path.parent / config.get("checkpoint_dir", ".")).resolve()
    trials = list(matchups(config, root))
    openings = read_openings(config["openings"], path.parent)
    swap_colors = config["openings"]["swap_colors"]
    sides = (1, -1) if swap_colors else (1,)

    if not trials or not openings:
        raise ValueError("An evaluation needs at least one matchup and one opening")

    total = len(trials) * len(openings) * len(sides)
    if workers is None:
        workers = config.get("workers", 1)
    if workers < 1:
        raise ValueError("workers must be positive")

    # Serial evaluation keeps the original device and thread defaults.
    device = "cpu" if workers > 1 else None
    default_threads = 1 if workers > 1 else torch.get_num_threads()
    threads = config.get("cpu_threads", default_threads)
    workers = min(workers, total)

    print(f"{game.name} {game.getBoardSize()} | {len(trials)} settings | "
          f"{len(openings)} openings | {total} games")
    print(f"{workers} worker(s), {threads} PyTorch thread(s) per worker")
    if plan:
        _print_plan(config, trials, root)
        return None

    config["checkpoint_dir"] = str(root)
    config["output_dir"] = str((path.parent / config["output_dir"]).resolve())
    config["openings"] = {"moves": openings, "swap_colors": swap_colors}
    config["trial_count"] = len(trials)
    config["workers"] = workers
    config["cpu_threads"] = threads
    output = _create_run(path, config)

    runner = _GameRunner(game, root, trials, openings, config["seed"], device)
    games = _play_series(runner, sides, workers, threads)
    with (output / "games.jsonl").open("w", encoding="utf-8") as log:
        with tqdm(total=total, unit="game") as progress:
            for row in games:
                match = trials[row["trial"]]
                progress.set_description(str(match), refresh=False)
                log.write(json.dumps(row) + "\n")
                log.flush()
                progress.update()

    summaries = summarize(output, replay=plots)
    if plots:
        from evaluation.plots import evaluation_figures

        evaluation_figures(summaries, output / "figures")
        print(f"Verified {total} games by replay")

    return output
