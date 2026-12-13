import logging
from time import perf_counter

from tqdm import tqdm

from agents.base import Agent

log = logging.getLogger(__name__)


class Arena():
    """
    An Arena class where any 2 agents can be pit against each other.
    """

    def __init__(self, player1: Agent, player2: Agent, game, display=None):
        """
        Input:
            player1, player2: agents that take a canonical board and return an action
            game: Game object
            display: a function that takes board as input and prints it (e.g.
                     display in othello.game). Is necessary for verbose
                     mode.

        see agents/ for player implementations. See scripts/evaluate.py for pitting
        human players/other baselines with each other.
        """
        self.player1 = player1
        self.player2 = player2
        self.game = game
        self.display = display

    def playGame(self, verbose=False):
        """
        Executes one episode of a game.

        Returns:
            either
                winner: player who won the game (1 if player1, -1 if player2)
            or
                draw result returned from the game that is neither 1, -1, nor 0.
        """
        board, _, _ = self.play_opening((), verbose=verbose)
        return self.game.getGameEnded(board, 1)

    def play_opening(self, opening, *, verbose=False):
        """
        Play the opening moves before asking either player to choose an action.

        Return the final board, all moves and the decision times in seconds
        for each color. Opening moves and forced passes count toward game
        length but require no player decision.
        """
        players = [self.player2, None, self.player1]
        curPlayer = 1
        board = self.game.getInitBoard()
        moves = list(opening)
        seconds = {1: [], -1: []}
        pass_action = self.game.pass_action

        for action in moves:
            if (self.game.getGameEnded(board, curPlayer) or
                    not self.game.getValidMoves(board, curPlayer)[action]):
                raise ValueError(f"illegal opening action: {action}")
            board, curPlayer = self.game.getNextState(board, curPlayer, action)

        for player in players[0], players[2]:
            if hasattr(player, "startGame"):
                player.startGame()

        while self.game.getGameEnded(board, curPlayer) == 0:
            if verbose:
                assert self.display
                print("Turn ", len(moves) + 1, "Player ", str(curPlayer))
                self.display(board)

            canonical = self.game.getCanonicalForm(board, curPlayer)
            valids = self.game.getValidMoves(canonical, 1)
            if pass_action is not None and valids[pass_action]:
                action = pass_action
                if verbose:
                    print("No legal placement. Passing.")
            else:
                start = perf_counter()
                action = players[curPlayer + 1](canonical)
                seconds[curPlayer].append(perf_counter() - start)

            moves.append(int(action))
            if valids[action] == 0:
                log.error(f'Action {action} is not valid!')
                log.debug(f'valids = {valids}')
                assert valids[action] > 0

            # Notifying the opponent for the move
            opponent = players[-curPlayer + 1]
            if hasattr(opponent, "notify"):
                opponent.notify(board, action)

            board, curPlayer = self.game.getNextState(board, curPlayer, action)

        for player in players[0], players[2]:
            if hasattr(player, "endGame"):
                player.endGame()

        if verbose:
            assert self.display
            result = self.game.getGameEnded(board, 1)
            print("Game over: Turn ", len(moves), "Result ", str(result))
            self.display(board)

        return board, moves, seconds

    def playGames(self, num, verbose=False):
        """
        Plays num games, alternating which player starts.

        Returns:
            oneWon: games won by player1
            twoWon: games won by player2
            draws:  games won by nobody
        """

        oneWon = 0
        twoWon = 0
        draws = 0
        swapped = Arena(self.player2, self.player1, self.game, self.display)
        for game_number in tqdm(range(num), desc="Arena"):
            if game_number % 2 == 0:
                gameResult = self.playGame(verbose=verbose)
            else:
                gameResult = -swapped.playGame(verbose=verbose)
            if gameResult == 1:
                oneWon += 1
            elif gameResult == -1:
                twoWon += 1
            else:
                draws += 1

        return oneWon, twoWon, draws

