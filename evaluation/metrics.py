"""Compute match scores from saved games."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from games import make_game


def match_stats(rows: list[dict], config: dict) -> dict:
    """
    Summarize one matchup at one training seed.

    Each opening has one game with player1 as black and, when colors
    are swapped, one with player1 as white. A draw counts as half a point.
    """
    openings = config["openings"]["moves"]
    swap_colors = config["openings"]["swap_colors"]
    sides = [1, -1] if swap_colors else [1]

    # Keep the black game first so the score columns always refer to the same color.
    rows = sorted(rows, key=lambda row: (row["pair"], -row["side"]))
    expected = [(pair, side) for pair in range(len(openings)) for side in sides]
    actual = [(row["pair"], row["side"]) for row in rows]
    if actual != expected:
        raise ValueError("Missing or duplicate games in the opening schedule")

    for row in rows:
        if row["opening"] != openings[row["pair"]]:
            raise ValueError("Recorded opening differs from the evaluation protocol")

    first = rows[0]
    player1 = first["player1"]
    player2 = first["player2"]
    outcomes = np.array([row["outcome"] for row in rows])
    scores = (outcomes + 1) / 2
    scores = scores.reshape(len(openings), len(sides))

    stats = {
        "trial": first["trial"],
        "player1": player1["name"],
        "player2": player2["name"],
        "parameter": first["parameter"],
        "value": first["value"],
        "training_seed": first["training_seed"],
        "player1_updates": player1.get("updates"),
        "player2_updates": player2.get("updates"),
        "player1_positions": player1.get("positions"),
        "player2_positions": player2.get("positions"),
        "openings": len(openings),
        "games": len(rows),
        "wins": int(np.sum(outcomes == 1)),
        "draws": int(np.sum(outcomes == 0)),
        "losses": int(np.sum(outcomes == -1)),
        "win_rate": float(np.mean(outcomes == 1)),
        "score_rate": float(scores.mean()),
        "black_score": float(scores[:, 0].mean()),
        "white_score": float(scores[:, 1].mean()) if swap_colors else None,
        "mean_ply": float(np.mean([row["ply"] for row in rows])),
        "mean_seconds": float(np.mean([row["seconds"] for row in rows])),
        "mean_disc_margin": None,
        "elo_vs_anchor": None,
    }

    if config["game"] == "othello":
        margins = [row["disc_margin"] for row in rows]
        stats["mean_disc_margin"] = float(np.mean(margins))

    if player2["name"] == config.get("elo_anchor"):
        anchor = config["players"][player2["name"]]
        if "runs" in anchor or first["parameter"].startswith("player2."):
            raise ValueError("An Elo anchor must keep the same weights and search settings")

        score = stats["score_rate"]
        if 0 < score < 1:
            stats["elo_vs_anchor"] = float(400 * np.log10(score / (1 - score)))

    # A forced win after the opening may leave one player with no decisions.
    for player in ("player1", "player2"):
        moves = sum(row[f"{player}_moves"] for row in rows)
        seconds = sum(row[f"{player}_seconds"] for row in rows)
        stats[f"{player}_ms_per_move"] = 1000 * seconds / moves if moves else None

    return stats


def seed_summary(rows: list[dict]) -> list[dict]:
    """Give each training seed equal weight at a given update."""
    groups = defaultdict(dict)
    for row in rows:
        seed = row["training_seed"]
        if seed is None:
            continue

        key = (row["player1"], row["player2"], row["value"])
        groups[key][seed] = row["score_rate"]

    results = []
    for (first, second, step), scores in groups.items():
        values = list(scores.values())
        sample_std = None
        if len(values) > 1:
            sample_std = float(np.std(values, ddof=1))

        results.append({
            "player1": first,
            "player2": second,
            "updates": step,
            "seeds": len(values),
            "mean_score": float(np.mean(values)),
            "sample_std": sample_std,
        })

    return results


def verify_game(game, record: dict) -> None:
    """
    Replay the entire game, including the opening and forced passes.
    Check the recorded result from player1's side.
    """
    moves = record["moves"]
    opening = record["opening"]
    if moves[:len(opening)] != opening or len(moves) != record["ply"]:
        raise ValueError("Move list disagrees with the opening or game length")

    board = game.getInitBoard()
    player = 1
    for action in moves:
        if game.getGameEnded(board, player) or not game.getValidMoves(board, player)[action]:
            raise ValueError(f"Illegal replay action {action}")
        board, player = game.getNextState(board, player, action)

    side = record["side"]
    result = game.getGameEnded(board, side)
    if not result or int(result) != record["outcome"]:
        raise ValueError("Recorded outcome differs from replay")

    if game.name == "othello" and game.getScore(board, side) != record["disc_margin"]:
        raise ValueError("Recorded disc margin differs from replay")


def summarize(directory: Path, *, replay: bool = False) -> list[dict]:
    """Write the scores for each trial and the averages across training seeds."""
    with (directory / "config.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    game = make_game(config["game"], config["board_size"])
    trials = defaultdict(list)
    with (directory / "games.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if replay:
                verify_game(game, row)
            trials[row["trial"]].append(row)

    if set(trials) != set(range(config["trial_count"])):
        raise ValueError("Evaluation has unfinished trials")

    summaries = [match_stats(rows, config) for rows in trials.values()]
    tables = {
        "summary.csv": summaries,
        "by_step.csv": seed_summary(summaries),
    }

    for filename, rows in tables.items():
        if not rows:
            continue

        with (directory / filename).open("w", newline="", encoding="utf-8") as table:
            writer = csv.DictWriter(table, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    return summaries
