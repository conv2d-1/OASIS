"""Bitboard adapter for batched 8×8 search with OASIS action IDs."""

from dataclasses import dataclass

import numpy as np

from othello.game import OthelloGame

FULL = (1 << 64) - 1
NOT_LEFT = 0xFEFEFEFEFEFEFEFE
NOT_RIGHT = 0x7F7F7F7F7F7F7F7F
DIRECTIONS = (
    (1, NOT_RIGHT), (-1, NOT_LEFT), (8, FULL), (-8, FULL),
    (9, NOT_RIGHT), (-9, NOT_LEFT), (7, NOT_LEFT), (-7, NOT_RIGHT),
)
SHIFTS = np.arange(64, dtype=np.uint64)
BIT = np.uint64(1)


def _shift(bits, distance, mask):
    bits &= mask
    return (bits << distance) & FULL if distance > 0 else bits >> -distance


def _opponent_run(bits, opponent, distance, mask):
    run = _shift(bits, distance, mask) & opponent
    for _ in range(5):
        run |= _shift(run, distance, mask) & opponent
    return run


def _legal(player, opponent):
    empty = FULL ^ (player | opponent)
    legal = 0
    for distance, mask in DIRECTIONS:
        run = _opponent_run(player, opponent, distance, mask)
        legal |= _shift(run, distance, mask) & empty
    return legal


def _play(player, opponent, action):
    if action == 64:
        return player, opponent
    piece = 1 << action
    flips = 0
    for distance, mask in DIRECTIONS:
        run = _opponent_run(piece, opponent, distance, mask)
        if _shift(run, distance, mask) & player:
            flips |= run
    return player | piece | flips, opponent ^ flips


@dataclass(frozen=True, slots=True, eq=False)
class Position:
    board: np.ndarray
    player: int
    black: int
    white: int
    moves: int
    winner: int | None
    ply: int
    previous: "Position | None" = None
    last_action: int | None = None

    def value_for(self, player):
        if self.winner is None:
            raise ValueError("The game has not ended")
        return self.winner * player


class BatchedOthello:
    action_size = 65
    pass_action = 64

    def __init__(self):
        board = OthelloGame(8).getInitBoard().ravel()
        black, white = (sum(1 << int(i) for i in np.flatnonzero(board == side)) for side in (1, -1))
        self._initial = self._position(black, white, 1)

    def initial_state(self):
        return self._initial

    @staticmethod
    def _position(black, white, player, previous=None, action=None):
        own, other = (black, white) if player == 1 else (white, black)
        moves = _legal(own, other)
        winner = None
        if not moves and not _legal(other, own):
            difference = black.bit_count() - white.bit_count()
            winner = int(difference > 0) - int(difference < 0)
        black_stones = ((np.uint64(black) >> SHIFTS) & BIT).astype(np.int8)
        white_stones = ((np.uint64(white) >> SHIFTS) & BIT).astype(np.int8)
        board = (black_stones - white_stones).reshape(8, 8)
        board.flags.writeable = False
        ply = 0 if previous is None else previous.ply + 1
        return Position(board, player, black, white, moves, winner, ply, previous, action)

    def legal_actions_batch(self, states):
        moves = np.fromiter((state.moves for state in states), dtype=np.uint64, count=len(states))
        result = np.empty((len(states), self.action_size), dtype=bool)
        result[:, :64] = ((moves[:, None] >> SHIFTS) & BIT) != 0
        result[:, self.pass_action] = [state.winner is None and not state.moves for state in states]
        return result

    def step_batch(self, states, actions, *, validate=True):
        following = []
        for state, action in zip(states, actions, strict=True):
            action = int(action)
            if validate:
                placement = 0 <= action < self.pass_action and bool(state.moves & (1 << action))
                passing = action == self.pass_action and not state.moves
                if state.winner is not None or not (placement or passing):
                    raise ValueError("Illegal Othello action")
            if state.player == 1:
                black, white = _play(state.black, state.white, action)
            else:
                white, black = _play(state.white, state.black, action)
            following.append(self._position(black, white, -state.player, state, action))
        return following

    def step(self, state, action):
        return self.step_batch([state], [action])[0]
