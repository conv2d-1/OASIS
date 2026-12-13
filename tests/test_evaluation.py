import json

import numpy as np
import pytest
import torch
import yaml

from evaluation.checkpoints import load_player, pair_checkpoints, training_records
from evaluation.metrics import match_stats, seed_summary, summarize
from evaluation.runner import read_openings, run_series
from games import make_game
from models.networks import NNetWrapper
from scripts import evaluate
from scripts.analyze import analyze_training
from training.async_othello import Checkpoints
from training.evaluator import Arena


def test_default_schedule_and_named_match(tmp_path, monkeypatch, capsys):
    config = {
        "game": "othello",
        "board_size": 8,
        "seed": 17,
        "output_dir": "results",
        "openings": {"moves": [[], [44]], "swap_colors": True},
        "players": {
            "greedy": {"type": "greedy"},
            "random": {"type": "random"},
            "mcts": {"type": "mcts"},
            "rgsc": {"type": "rgsc", "runs": {17: "run"}},
        },
        "matches": [
            {
                "name": "fixed_match",
                "player1": "greedy",
                "player2": "random",
            },
            {
                "name": "parameter_sweep",
                "player1": "mcts",
                "player2": "greedy",
                "sweep": {"player1.simulations": [3, 5]},
            },
            {
                "name": "checkpoint_sweep",
                "player1": "rgsc",
                "player2": "greedy",
                "steps": [3000],
            },
        ],
    }
    path = tmp_path / "first.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(evaluate, "DEFAULT_CONFIG", path)

    # A fixed match can run before the training runs are downloaded.
    with pytest.raises(FileNotFoundError, match="update 3000"):
        evaluate.main([])

    evaluate.main(["--match", "fixed_match"])
    output, = (tmp_path / "results").iterdir()
    saved = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
    assert output.name.startswith("first-")
    assert saved["matches"] == config["matches"][:1]
    assert summarize(output, replay=True)[0]["games"] == 4

    with pytest.raises(ValueError, match="No match named"):
        run_series(path, match_name="unknown", plan=True)

    # Planning checks the paths without loading weights.
    milestones = tmp_path / "run" / "milestones"
    milestones.mkdir(parents=True)
    (milestones / "step-000003000.pth.tar").touch()

    evaluate.main(["--plan"])
    plan = capsys.readouterr().out
    assert "4 settings | 2 openings | 16 games" in plan
    assert plan.count("mcts vs greedy player1.simulations=") == 2
    assert "rgsc vs greedy updates=3000 seed=17" in plan

    # Reuse a label with different opponents in a second experiment.
    other = tmp_path / "second.yaml"
    config["players"]["opponent"] = {"type": "alphabeta", "depth": 1}
    config["matches"][0]["player2"] = "opponent"
    config["matches"].append({
        "name": "fixed_match",
        "player1": "random",
        "player2": "opponent",
    })
    other.write_text(yaml.safe_dump(config), encoding="utf-8")

    evaluate.main(["--config", str(other), "--match", "fixed_match"])
    second, = (tmp_path / "results").glob("second-*")
    rows = summarize(second, replay=True)
    pairs = [(row["player1"], row["player2"]) for row in rows]
    assert pairs == [("greedy", "opponent"), ("random", "opponent")]
    assert summarize(output)[0]["player2"] == "random"


def test_odd_opening_swaps_colors_and_preserves_sweep_controls(tmp_path):
    # White has an immediate vertical win in column 1 after these seven moves.
    opening = [0, 1, 0, 1, 2, 1, 3]
    match = {
        "player1": "a",
        "player2": "b",
        "sweep": {"player1.depth": [1, 2]},
    }
    config = {
        "game": "connect4",
        "board_size": 4,
        "seed": 17,
        "output_dir": "results",
        "players": {
            "a": {"type": "alphabeta", "depth": 2},
            "b": {"type": "alphabeta", "depth": 1},
        },
        "openings": {"moves": [opening], "swap_colors": True},
        "matches": [match],
    }
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(config))
    output = run_series(path)

    log = output / "games.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["player1"]["depth"] for row in rows] == [1, 1, 2, 2]
    assert [row["player2"]["depth"] for row in rows] == [1, 1, 1, 1]
    assert [row["seed"] for row in rows] == [17, 18, 17, 18]
    assert [row["outcome"] for row in rows] == [-1, 1, -1, 1]
    assert [row["player1_moves"] for row in rows] == [0, 1, 0, 1]
    assert all(row["moves"] == opening + [1] for row in rows)

    assert read_openings({"from_jsonl": log.name}, output) == [opening]
    scores = summarize(output, replay=True)
    assert all(row["score_rate"] == 0.5 for row in scores)

    rows[0]["outcome"] = 1
    log.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="outcome"):
        summarize(output, replay=True)

    log.write_text("\n".join(map(json.dumps, rows[1:])))
    with pytest.raises(ValueError, match="Missing"):
        summarize(output)


def test_parallel_games_keep_serial_order_and_random_choices(tmp_path):
    match = {
        "player1": "search",
        "player2": "random",
        "sweep": {"player1.simulations": [3, 5]},
    }
    config = {
        "game": "connect4",
        "board_size": 4,
        "seed": 17,
        "output_dir": "results",
        "workers": 2,
        "cpu_threads": 1,
        "players": {
            "search": {"type": "mcts"},
            "random": {"type": "random"},
        },
        "openings": {"moves": [[], [0], [1, 2]], "swap_colors": True},
        "matches": [match],
    }
    path = tmp_path / "schedule.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    serial = run_series(path, workers=1)
    parallel = run_series(path)

    def records(directory):
        games = []
        with (directory / "games.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                game = json.loads(line)
                del game["seconds"]
                del game["player1_seconds"]
                del game["player2_seconds"]
                games.append(game)
        return games

    assert records(parallel) == records(serial)
    summaries = summarize(parallel, replay=True)
    assert sum(row["games"] for row in summaries) == 12

    for directory, workers in [(serial, 1), (parallel, 2)]:
        saved = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        assert saved["workers"] == workers
        assert saved["cpu_threads"] == 1


def test_scores_by_color_and_training_seed():
    openings = [[], [0], [1]]
    config = {
        "game": "connect4",
        "elo_anchor": "fixed",
        "players": {"fixed": {"type": "greedy"}},
        "openings": {"moves": openings, "swap_colors": True},
    }

    # Black wins every game, so each player scores half the available points.
    rows = []
    for pair, opening in enumerate(openings):
        for side in (1, -1):
            rows.append({
                "player1": {"name": "test"},
                "player2": {"name": "fixed"},
                "trial": 0,
                "pair": pair,
                "opening": opening,
                "side": side,
                "outcome": side,
                "ply": 12,
                "seconds": 1,
                "parameter": "updates",
                "value": 3000,
                "training_seed": 17,
                "player1_seconds": 0.4,
                "player2_seconds": 0.6,
                "player1_moves": 5,
                "player2_moves": 5,
            })

    summary = match_stats(rows, config)
    assert summary["score_rate"] == 0.5
    assert summary["black_score"] == 1
    assert summary["white_score"] == 0
    assert summary["elo_vs_anchor"] == 0
    assert np.isclose(summary["player1_ms_per_move"], 80)

    other = dict(summary, training_seed=18, score_rate=0.75)
    assert seed_summary([summary, other])[0]["mean_score"] == 0.625


def test_milestone_selection_matches_seed_and_step(tmp_path):
    players = {
        "player1": {"runs": {117: "rgsc"}},
        "player2": {"runs": {117: "az"}},
    }
    for name, steps in (("rgsc", [3, 6]), ("az", [6, 9])):
        folder = tmp_path / name / "milestones"
        folder.mkdir(parents=True)
        for step in steps:
            (folder / f"step-{step:09d}.pth.tar").touch()

    seed, step, pair = next(pair_checkpoints(players, tmp_path, "common"))
    assert (seed, step) == (117, 6)
    assert pair["player1"]["checkpoint"] != pair["player2"]["checkpoint"]

    with pytest.raises(FileNotFoundError, match="update 3"):
        list(pair_checkpoints(players, tmp_path, [3]))

    players["player2"]["runs"] = {118: "az"}
    with pytest.raises(ValueError, match="training seeds"):
        list(pair_checkpoints(players, tmp_path, "common"))


def test_checkpoint_saved_before_its_milestone_log(tmp_path):
    players = {
        "player1": {"type": "rgsc", "runs": {117: "run"}},
        "player2": {"type": "greedy"},
    }
    run = tmp_path / "run"
    folder = run / "milestones"
    folder.mkdir(parents=True)
    for step in (3000, 6000):
        (folder / f"step-{step:09d}.pth.tar").touch()
    record = {"event": "milestone", "updates": 3000, "positions": 12345}
    (run / "train.jsonl").write_text(json.dumps(record))

    with pytest.warns(UserWarning, match="6000"):
        pairs = pair_checkpoints(players, tmp_path, "common")
        checkpoints = {step: pair["player1"] for _, step, pair in pairs}

    assert checkpoints[3000]["positions"] == 12345
    assert checkpoints[6000]["updates"] == 6000
    assert "positions" not in checkpoints[6000]


def test_training_runs_default_to_yaml_directory(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    record = {"event": "metrics", "updates": 10, "policy_loss": 0.8, "value_loss": 0.2}
    (run / "train.jsonl").write_text(json.dumps(record))
    config = {
        "players": {"AZ": {"type": "alphazero", "runs": {117: "run"}}},
        "output_dir": "results",
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))

    output = analyze_training(path)
    saved = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
    assert saved["checkpoint_dir"] == str(tmp_path.resolve())
    assert (output / "training.csv").is_file()


def test_async_export_loads_with_actual_update_count(tmp_path):
    torch.set_num_threads(1)
    game = make_game("othello", 8)
    model = NNetWrapper(game, device="cpu", regret=True)
    store = Checkpoints(tmp_path, tmp_path, 3000)
    checkpoint = store.save({
        "updates": 3000,
        "rgsc": True,
        "model": model.nnet.state_dict(),
    })

    config = {
        "name": "agent",
        "type": "rgsc",
        "checkpoint": checkpoint.name,
        "updates": 3000,
        "simulations": 2,
        "cpuct": 1.5,
    }
    agent, info = load_player(game, config, checkpoint.parent)
    assert info["updates"] == 3000
    assert agent.args.cpuct == 1.5

    config["updates"] = 6000
    with pytest.raises(ValueError, match="expected 6000"):
        load_player(game, config, checkpoint.parent)


def test_seed_is_checked_on_resume(tmp_path):
    log = tmp_path / "train.jsonl"
    with log.open("w", encoding="utf-8") as stream:
        for seed in [117, 118]:
            start = {"event": "start", "algorithm": "rgsc", "seed": seed}
            stream.write(json.dumps(start) + "\n")

    with pytest.raises(ValueError, match="seed mismatch"):
        list(training_records(tmp_path, "rgsc", 117))


def test_legacy_arena_keeps_black_perspective():
    game = make_game("connect4", 4)
    arena = Arena(lambda board: 0, lambda board: 1, game)
    assert arena.playGame() == 1
    assert arena.playGames(2) == (1, 1, 0)
