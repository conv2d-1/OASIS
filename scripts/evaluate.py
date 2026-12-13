"""Run an evaluation schedule or play a match in the terminal."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.base import HumanOthelloPlayer
from agents.factory import build_agent
from games import DEFAULT_SIZES, make_game, parse_size
from models.registry import checkpoint_spec
from training.evaluator import Arena

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "evaluation_yaml_template.yaml"


def make_player(spec, game, simulations):
    """Resolve a terminal player name or a checkpoint path."""
    if spec == "human":
        return HumanOthelloPlayer(game)

    config = {"type": spec, "simulations": simulations}
    if spec not in ("random", "greedy"):
        checkpoint = Path(spec)
        _, _, regret = checkpoint_spec(checkpoint)
        config["type"] = "rgsc" if regret else "alphazero"
        config["checkpoint"] = checkpoint

    return build_agent(Path.cwd(), game, config)


def _play_terminal(options, parser):
    first = options.player1 or "greedy"
    second = options.player2
    games = 1 if options.games is None else options.games
    simulations = 50 if options.simulations is None else options.simulations

    if games < 1 or simulations < 1:
        parser.error("games and simulations must be positive")

    try:
        game = make_game(options.game or "othello", options.board_size)
    except ValueError as exc:
        parser.error(str(exc))

    player1 = make_player(first, game, simulations)
    player2 = make_player(second, game, simulations)
    arena = Arena(player1, player2, game, display=game.display)

    verbose = options.verbose or "human" in (first, second)
    wins1, wins2, draws = arena.playGames(games, verbose)
    print(f"{first} wins: {wins1} | {second} wins: {wins2} | Draws: {draws}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    series = parser.add_argument_group("Batch evaluation (default)")
    series.add_argument(
        "--config",
        type=Path,
        help=f"experiment YAML (default: configs/{DEFAULT_CONFIG.name})",
    )
    series.add_argument("--match", help="run all matches with this name")
    series.add_argument("--workers", type=int, help="CPU processes, 1 for serial play")
    series.add_argument("--plan", action="store_true", help="preview matches and game count")
    series.add_argument("--plots", action="store_true", help="replay games and plot scores")

    terminal = parser.add_argument_group("Terminal match")
    player_help = "human, random, greedy, or a checkpoint path"
    terminal.add_argument("player1", nargs="?", help=player_help)
    terminal.add_argument("player2", nargs="?", default="random", help=player_help)
    terminal.add_argument("--game", choices=DEFAULT_SIZES)
    terminal.add_argument("--board-size", type=parse_size)
    terminal.add_argument("--games", type=int)
    terminal.add_argument("--simulations", type=int)
    terminal.add_argument("--verbose", action="store_true", help="print the board at each turn")
    options = parser.parse_args(argv)

    # With no arguments, run the default YAML schedule.
    terminal_args = (
        options.player1,
        options.game,
        options.board_size,
        options.games,
        options.simulations,
    )
    if options.verbose or any(arg is not None for arg in terminal_args):
        batch_args = (options.config, options.match, options.workers)
        if options.plan or options.plots or any(arg is not None for arg in batch_args):
            parser.error("Batch evaluation and terminal match arguments cannot be combined")

        _play_terminal(options, parser)
        return

    from evaluation.runner import run_series

    output = run_series(
        options.config or DEFAULT_CONFIG,
        match_name=options.match,
        workers=options.workers,
        plan=options.plan,
        plots=options.plots,
    )
    if output:
        print(output)


if __name__ == "__main__":
    main()
