import numpy as np


class HumanOthelloPlayer:
    """Terminal human player retained from the original CLI implementation."""

    def __init__(self, game):
        self.game = game

    def play(self, board):
        valid = self.game.getValidMoves(board, 1)
        rows, cols = self.game.getBoardSize()
        pass_action = rows * cols
        if self.game.name == "othello" and valid[pass_action]:
            print("No legal placement. Passing.")
            return pass_action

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


# TODO: Introduce a shared typed Agent interface after the legacy player call sites are migrated.
