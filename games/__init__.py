"""Construct games using the existing OASIS game interface."""

from othello.game import OthelloGame

from .line import LineGame


DEFAULT_SIZES = {"othello": (8, 8), "gomoku": (9, 9), "connect4": (6, 7)}


def parse_size(value):
    parts = str(value).lower().split("x")
    if len(parts) == 1:
        return int(parts[0])
    if len(parts) == 2:
        return tuple(map(int, parts))
    raise ValueError("Use N or ROWSxCOLS")


def make_game(name, size=None):
    if name not in DEFAULT_SIZES:
        raise ValueError(f"unknown game: {name}")
    if size is None:
        size = DEFAULT_SIZES[name]
    if isinstance(size, int):
        size = (size, size)
    rows, cols = size
    if name == "othello":
        if rows != cols or rows not in (6, 8):
            raise ValueError("Othello supports 6x6 and 8x8")
        return OthelloGame(rows)
    return LineGame(rows, cols, gravity=name == "connect4")
