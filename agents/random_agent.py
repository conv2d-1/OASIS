import numpy as np


class RandomPlayer:
    """Random legal-action player retained from the original CLI implementation."""

    def __init__(self, game):
        self.game = game

    def __call__(self, board: np.ndarray) -> int:
        actions = np.flatnonzero(self.game.getValidMoves(board, 1))
        return int(np.random.choice(actions))
