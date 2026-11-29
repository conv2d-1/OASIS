"""Train OASIS AlphaZero or RGSC through self-play."""

import argparse
import logging
from pathlib import Path
import random
import sys
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from games import DEFAULT_SIZES, make_game, parse_size
from models.networks import NNetWrapper
from training.coach import Coach
from training.distributed import rank, training_device
from training.rgsc import RegretCoach, RegretConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=DEFAULT_SIZES, default="othello")
    parser.add_argument("--board-size", type=parse_size, help="N or ROWSxCOLS")
    parser.add_argument("--algorithm", choices=("alphazero", "rgsc"), default="alphazero")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=100, help="Self-play games per iteration")
    parser.add_argument("--simulations", type=int, default=25, help="MCTS simulations per turn")
    parser.add_argument("--arena-games", type=int, default=40, help="Evaluation games per iteration")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs per iteration")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--load-model", type=Path, help="Start training from an existing model")
    parser.add_argument("--rgsc-capacity", type=int, default=100)
    parser.add_argument("--rgsc-restart", type=float, default=0.5)
    parser.add_argument("--rgsc-temperature", type=float, default=0.1)
    parser.add_argument("--rgsc-ema", type=float, default=0.5)
    parser.add_argument("--rgsc-warmup-rounds", type=int, default=0)
    options = parser.parse_args()
    if min(options.iterations, options.episodes, options.simulations, options.epochs) < 1:
        parser.error("iterations, episodes, simulations and epochs must be positive")
    if options.arena_games < 2 or options.arena_games % 2:
        parser.error("arena-games must be a positive even number")

    try:
        game = make_game(options.game, options.board_size)
        regret = options.algorithm == "rgsc"
        config = RegretConfig(options.rgsc_capacity, options.rgsc_restart, options.rgsc_temperature,
                              options.rgsc_ema, options.rgsc_warmup_rounds) if regret else None
    except ValueError as exc:
        parser.error(str(exc))

    args = SimpleNamespace(
        numIters=options.iterations,
        numEps=options.episodes,
        tempThreshold=15,
        updateThreshold=0.6,
        maxlenOfQueue=200000,
        numMCTSSims=options.simulations,
        arenaCompare=options.arena_games,
        cpuct=1.0,
        checkpoint=options.checkpoint_dir,
        numItersForTrainExamplesHistory=20,
    )
    with training_device(options.device) as device:
        logging.basicConfig(level=logging.INFO if rank() == 0 else logging.WARNING, format="%(levelname)s %(message)s")
        seed = options.seed + rank() if options.seed is not None else None
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        model = NNetWrapper(game, epochs=options.epochs, device=device, regret=regret)
        if options.load_model is not None:
            model.load_checkpoint(options.load_model.parent, options.load_model.name, initialize_regret=regret)
        coach = RegretCoach(game, model, args, config=config, seed=seed) if regret else Coach(game, model, args)
        coach.learn()


if __name__ == "__main__":
    main()

