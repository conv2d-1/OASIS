import numpy as np


class GreedyOthelloPlayer:
    """One-step piece-count player retained from the original CLI implementation."""

    def __init__(self, game):
        self.game = game

    def __call__(self, board: np.ndarray) -> int:
        valids = self.game.getValidMoves(board, 1)
        candidates = []
        for action in np.flatnonzero(valids):
            next_board, _ = self.game.getNextState(board, 1, action)
            candidates.append((-self.game.getScore(next_board, 1), action))
        return int(min(candidates)[1])
