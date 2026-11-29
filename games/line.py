"""Gomoku and Connect Four with OASIS state, action and value conventions."""

import numpy as np

from othello.game import Game
from othello.rules import DRAW_VALUE


class LineGame(Game):
    def __init__(self, rows, cols, *, gravity):
        self.rows, self.cols = rows, cols
        self.gravity = gravity
        self.name = "connect4" if gravity else "gomoku"
        target = 4 if gravity else 5
        if min(rows, cols) < 4 or not target <= max(rows, cols) <= 19:
            raise ValueError(f"{self.name} needs dimensions from 4 to 19 and room for {target} in a line")
        self.lines = np.array([
            [(r + i * dr) * cols + c + i * dc for i in range(target)]
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
            for r in range(rows)
            for c in range(cols)
            if 0 <= r + (target - 1) * dr < rows and 0 <= c + (target - 1) * dc < cols
        ])
        self.target = target

    def getBoardSize(self):
        return self.rows, self.cols

    def getInitBoard(self):
        return np.zeros(self.getBoardSize(), dtype=np.int8)

    def getActionSize(self):
        return self.cols if self.gravity else self.rows * self.cols

    def getValidMoves(self, board, player):
        return board[0] == 0 if self.gravity else board.ravel() == 0

    def getNextState(self, board, player, action):
        if not 0 <= action < self.getActionSize() or not self.getValidMoves(board, player)[action]:
            raise ValueError("illegal action")
        following = board.copy()
        if self.gravity:
            following[np.flatnonzero(board[:, action] == 0)[-1], action] = player
        else:
            following.flat[action] = player
        return following, -player

    def getGameEnded(self, board, player):
        lines = board.ravel()[self.lines] * player
        if (lines == 1).all(axis=1).any():
            return 1
        if (lines == -1).all(axis=1).any():
            return -1
        return DRAW_VALUE if board.all() else 0

    def getScore(self, board, player):
        result = self.getGameEnded(board, player)
        if result:
            return int(result) * board.size
        lines = board.ravel()[self.lines] * player
        own = (lines == 1).sum(axis=1)
        opponent = (lines == -1).sum(axis=1)
        advantage = np.sum(own[opponent == 0] ** 2) - np.sum(opponent[own == 0] ** 2)
        return int(np.clip(advantage, 1 - board.size, board.size - 1))

    def getSymmetries(self, board, pi):
        if self.gravity:
            return [(board, pi), (np.fliplr(board), list(reversed(pi)))]
        grid = np.asarray(pi).reshape(board.shape)
        rotations = (1, 2, 3, 4) if self.rows == self.cols else (2, 4)
        forms = []
        for rotation in rotations:
            position, policy = np.rot90(board, rotation), np.rot90(grid, rotation)
            forms.extend(((np.fliplr(position), np.fliplr(policy).ravel().tolist()),
                          (position, policy.ravel().tolist())))
        return forms

    @staticmethod
    def display(board):
        print(board)
