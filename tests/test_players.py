import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from api import main
from api.game_service import GameManager
from evaluation.checkpoints import load_player
from games import make_game
from models.networks import NNetWrapper
from scripts.evaluate import make_player
from training.evaluator import Arena


@pytest.mark.parametrize("kind", ["random", "greedy", "alphabeta", "mcts", "alphazero", "rgsc"])
def test_api_and_arena_play_the_same_moves(kind, tmp_path, monkeypatch):
    game = make_game("connect4", 4)
    black = {"type": "greedy"}
    white = {"type": kind, "depth": 2, "simulations": 3, "cpuct": 1.5}

    if kind in ("alphazero", "rgsc"):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        model = NNetWrapper(game, device="cpu", regret=kind == "rgsc")
        white["checkpoint"] = f"{kind}.pth.tar"
        model.save_checkpoint(tmp_path, white["checkpoint"])
        (tmp_path / "MODEL_CARD.yaml").write_text(
            f"description: Untrained {kind} network for Connect Four, no data or updates. "
            "The API and Arena load identical weights to compare move selection.\n"
        )

    manager = GameManager(tmp_path)
    monkeypatch.setattr(main, "manager", manager)
    request = {"game": game.name, "board_size": 4, "black": black, "white": white}
    with TestClient(main.app) as client:
        response = client.post("/api/games", json=request)
        assert response.status_code == 200
        state = response.json()
        url = f"/api/games/{state['id']}/step"
        np.random.seed(17)
        while state["status"] != "finished":
            response = client.post(url)
            assert response.status_code == 200
            state = response.json()

    online = manager.get(state["id"]).agents["white"]
    first, _ = load_player(game, {"name": "black", **black}, tmp_path)
    second, info = load_player(game, {"name": "white", **white}, tmp_path)
    assert type(online) is type(second)
    if kind in ("mcts", "alphazero", "rgsc"):
        assert online.args.cpuct == info["cpuct"] == white["cpuct"]
        assert online.args.numMCTSSims == info["simulations"] == white["simulations"]

    # Reuse the same agents to check that a new game starts with a fresh tree.
    arena = Arena(first, second, game)
    for _ in range(2):
        np.random.seed(17)
        board, moves, _ = arena.play_opening([])
        assert moves == [move["action"] for move in state["moves"]]
        assert board.tolist() == state["board"]


def test_othello_forced_pass_matches_api(tmp_path):
    # Searching during a forced pass can change later moves in the same tree.
    player = {"type": "mcts", "simulations": 5}
    manager = GameManager(tmp_path)
    session = manager.create(8, {"black": player, "white": player})
    np.random.seed(117)
    while not session.finished:
        manager.step(session)

    passes = [move for move in session.moves if move["source"] == "pass"]
    assert passes
    assert all(move["inference_ms"] is None for move in passes)

    game = session.game
    black, _ = load_player(game, {"name": "black", **player}, tmp_path)
    white, _ = load_player(game, {"name": "white", **player}, tmp_path)
    np.random.seed(117)
    board, moves, seconds = Arena(black, white, game).play_opening([])

    assert moves == [move["action"] for move in session.moves]
    np.testing.assert_array_equal(board, session.state.board)
    for side in (1, -1):
        decisions = sum(
            move["player"] == side and move["source"] == "agent"
            for move in session.moves
        )
        assert len(seconds[side]) == decisions


def test_terminal_players_use_the_same_action_format(monkeypatch):
    game = make_game("othello", 6)
    board = game.getInitBoard()
    legal = np.flatnonzero(game.getValidMoves(board, 1))
    row, col = divmod(legal[0], 6)
    monkeypatch.setattr("builtins.input", lambda prompt: f"{row} {col}")

    for name in ("human", "random", "greedy"):
        player = make_player(name, game, simulations=3)
        action = player(board)
        assert isinstance(action, int)
        assert action in legal
