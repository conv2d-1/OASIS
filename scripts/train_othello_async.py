"""Run asynchronous 8×8 Othello self-play on one CUDA device."""

import argparse
from pathlib import Path

from training.async_othello import AsyncConfig, train
from training.rgsc import RegretConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--algorithm", choices=("alphazero", "rgsc"), default="alphazero")
    mode.add_argument("--rgsc", dest="algorithm", action="store_const", const="rgsc")
    parser.add_argument("--checkpoint-dir", "--persist-dir", dest="output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, help="Optional directory for rolling resume state")
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument("--simulations", type=int, default=25)
    parser.add_argument("--actors", type=int, default=12)
    parser.add_argument("--games-per-actor", type=int, default=24)
    parser.add_argument("--inference-batch", type=int, default=512)
    parser.add_argument("--max-batch", type=int, default=33792)
    parser.add_argument("--replay", type=int, default=500000)
    parser.add_argument("--warmup", type=int, default=4096)
    parser.add_argument("--reuse", type=int, default=48)
    parser.add_argument("--checkpoint-every", type=int, default=3000)
    parser.add_argument("--stop-after-updates", type=int, default=0, help="Zero means no update limit")
    parser.add_argument("--learning-rate", type=float, help="Override the base or resumed learning rate")
    parser.add_argument("--rgsc-capacity", type=int, default=100)
    parser.add_argument("--rgsc-restart", type=float, default=0.5)
    parser.add_argument("--rgsc-temperature", type=float, default=0.1)
    parser.add_argument("--rgsc-ema", type=float, default=0.5)
    options = parser.parse_args(argv)

    args = vars(options).copy()
    try:
        regret = RegretConfig(
            capacity=args.pop("rgsc_capacity"),
            restart_probability=args.pop("rgsc_restart"),
            temperature=args.pop("rgsc_temperature"),
            ema=args.pop("rgsc_ema"),
        )
        args["work_dir"] = args["work_dir"] or args["output"]
        train(AsyncConfig(**args, regret=regret))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
