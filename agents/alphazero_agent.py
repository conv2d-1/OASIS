from pathlib import Path
from types import SimpleNamespace

import numpy as np

from models.networks import NNetWrapper
from search.mcts import MCTS


class AlphaZeroAgent:
    """Use a saved policy and value network to guide MCTS."""

    def __init__(self, game, checkpoint, simulations, *, regret=False, cpuct=1.0, device=None):
        self.game = game
        self.args = SimpleNamespace(numMCTSSims=simulations, cpuct=cpuct)

        path = Path(checkpoint)
        self.model = NNetWrapper(game, regret=regret, device=device)
        self.model.load_checkpoint(path.parent, path.name)
        self.startGame()

    def startGame(self):
        self.search = MCTS(self.game, self.model, self.args)

    def __call__(self, board: np.ndarray) -> int:
        probabilities = self.search.getActionProb(board, temp=0)
        return int(np.argmax(probabilities))
