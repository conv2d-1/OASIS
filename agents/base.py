from collections.abc import Callable

import numpy as np

# The player to move is +1 on the canonical board. Return a game action index.
Agent = Callable[[np.ndarray], int]


class HumanOthelloPlayer:
    """Terminal human player retained from the original CLI implementation."""

    def __init__(self, game):
        self.game = game

    def __call__(self, board: np.ndarray) -> int:
        valid = self.game.getValidMoves(board, 1)
        pass_action = self.game.pass_action
        if pass_action is not None and valid[pass_action]:
            print("No legal placement. Passing.")
            return pass_action

        rows, cols = self.game.getBoardSize()
        actions = np.flatnonzero(valid)
        gravity = self.game.name == "connect4"
        print("Legal columns:" if gravity else "Legal moves (row, column):",
              actions.tolist() if gravity else [divmod(int(action), cols) for action in actions])
        while True:
            try:
                if gravity:
                    row, column = 0, int(input("Enter column: "))
                else:
                    row, column = map(int, input("Enter row and column: ").split())
            except ValueError:
                print("Enter a column." if gravity else "Enter two integers.")
                continue
            if 0 <= row < rows and 0 <= column < cols:
                action = row * cols + column
                if valid[action]:
                    return action
            print("Illegal move.")
