"""Agent construction helpers for the API service."""

from pathlib import Path
from pickle import UnpicklingError

from agents.alphabeta_agent import AlphaBetaAgent
from agents.alphazero_agent import AlphaZeroAgent
from agents.greedy_agent import GreedyOthelloPlayer
from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomPlayer
from agents.rgsc_agent import RGSCAgent
from models.registry import checkpoint_spec

AGENT_TYPES = {
    "human": {"label": "真人", "requires_checkpoint": False, "available": True},
    "mcts": {"label": "MCTS", "requires_checkpoint": False, "available": True},
    "alphabeta": {"label": "Alpha-Beta", "requires_checkpoint": False, "available": True},
    "random": {"label": "随机", "requires_checkpoint": False, "available": True},
    "greedy": {"label": "贪心", "requires_checkpoint": False, "available": True},
    "alphazero": {"label": "AlphaZero", "requires_checkpoint": True, "available": False},
    "rgsc": {"label": "RGSC", "requires_checkpoint": True, "available": False},
}


def discover_checkpoints(root: Path) -> list[str]:
    paths = []
    for base in (root / "results", root / "models", root / "checkpoints"):
        if base.exists():
            paths.extend(path.relative_to(root).as_posix() for path in base.rglob("*.pth.tar"))
    return sorted(set(paths))


def agent_catalog(root: Path, game=None) -> list[dict]:
    checkpoints = {"alphazero": [], "rgsc": []}
    for path in discover_checkpoints(root):
        try:
            name, size, regret = checkpoint_spec(root / path)
        except (OSError, RuntimeError, ValueError, KeyError, EOFError, UnpicklingError):
            continue
        if game is None or (name, size) == (game.name, game.getBoardSize()):
            checkpoints["rgsc" if regret else "alphazero"].append(path)
    return [
        {
            "type": agent_type,
            "label": meta["label"],
            "available": bool(meta["available"] or checkpoints.get(agent_type)),
            "requires_checkpoint": meta["requires_checkpoint"],
            "checkpoints": checkpoints.get(agent_type, []),
        }
        for agent_type, meta in AGENT_TYPES.items()
    ]


def resolve_checkpoint(root: Path, checkpoint: str | None) -> Path:
    if not checkpoint:
        raise FileNotFoundError("checkpoint is required")
    candidate = Path(checkpoint)
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    candidate = root / checkpoint
    if candidate.is_file():
        return candidate
    for base in (root / "results", root / "models", root / "checkpoints"):
        if base.exists():
            matches = list(base.rglob(candidate.name))
            if matches:
                return matches[0]
    raise FileNotFoundError(f"checkpoint not found: {checkpoint}")


def build_agent(root: Path, game, config: dict):
    agent_type = config["type"]
    if agent_type == "human":
        return None
    if agent_type == "random":
        return RandomPlayer(game)
    if agent_type == "greedy":
        return GreedyOthelloPlayer(game)
    if agent_type == "mcts":
        return MCTSAgent(game, simulations=config.get("simulations", 50))
    if agent_type == "alphabeta":
        return AlphaBetaAgent(game, depth=config.get("depth", 4))
    if agent_type in ("alphazero", "rgsc"):
        checkpoint = resolve_checkpoint(root, config.get("checkpoint"))
        metadata = checkpoint_spec(checkpoint)
        if metadata != (game.name, game.getBoardSize(), agent_type == "rgsc"):
            raise ValueError("checkpoint does not match the selected game, board size or algorithm")
        agent = RGSCAgent if agent_type == "rgsc" else AlphaZeroAgent
        return agent(game, checkpoint, config.get("simulations", 50))
    raise ValueError(f"unknown agent type: {agent_type}")


def choose_action(agent, board):
    if hasattr(agent, "choose_action"):
        return int(agent.choose_action(board))
    if hasattr(agent, "play"):
        return int(agent.play(board))
    return int(agent(board))
