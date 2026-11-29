from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
import torch
from fastapi.testclient import TestClient

from api import main
from api.game_service import GameManager
from games import make_game
from models.networks import NNetWrapper
from training.rgsc import suffix_regrets


def test_line_games_use_oasis_actions_and_value_perspective():
    for name, size, moves in (
        ("gomoku", 5, [0, 10, 1, 11, 2, 12, 3, 13, 4]),
        ("connect4", (6, 7), [0, 1, 0, 1, 0, 1, 0]),
    ):
        game = make_game(name, size)
        state = game.getInitialState()
        for move in moves:
            assert game.getValidMoves(state.board, state.current_player)[move]
            state = game.nextState(state, move)
        assert state.status == "finished" and state.result == -1
        assert game.getGameEnded(state.board, 1) == 1
    assert state.board[-4:, 0].tolist() == [1, 1, 1, 1]


def test_oasis_symmetry_remaps_actions_and_regret_labels():
    game = make_game("connect4", (6, 7))
    board, _ = game.getNextState(game.getInitBoard(), 1, 0)
    reflected, policy = game.getSymmetries(board, [1, 0, 0, 0, 0, 0, 0])[1]
    assert reflected[-1, -1] == 1 and policy == [0, 0, 0, 0, 0, 0, 1]
    assert np.allclose(suffix_regrets([0.5, -0.5, 0], [1, 1, -1]), [3.5 / 3, 3.25 / 2, 1])


def test_oasis_api_loads_rgsc_and_respects_game_and_size():
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        models = root / "checkpoints"
        game = make_game("connect4", 4)
        NNetWrapper(game, device="cpu", regret=True).save_checkpoint(models, "rgsc.pth.tar")
        with patch.multiple(main, ROOT=root, manager=GameManager(root)), TestClient(main.app) as client:
            agents = client.get("/api/agents?game=connect4&board_size=4").json()["agents"]
            catalog = {a["type"]: a["checkpoints"] for a in agents}
            checkpoint, = catalog["rgsc"]
            assert not catalog["alphazero"]
            request = {
                "game": "connect4", "board_size": 4, "black": {"type": "human"},
                "white": {"type": "rgsc", "checkpoint": checkpoint, "simulations": 2},
            }
            incompatible = client.post("/api/games", json={**request, "board_size": [6, 7]})
            assert incompatible.status_code == 400
            response = client.post("/api/games", json=request)
            assert response.status_code == 200
            state = response.json()
            url = f"/api/games/{state['id']}"
            assert state["legal_actions"] == [0, 1, 2, 3]
            moved = client.post(f"{url}/moves", json={"action": 0}).json()
            assert moved["board"][-1][0] == 1
            played = client.post(f"{url}/step").json()
            assert played["move_number"] == 2 and played["moves"][-1]["source"] == "agent"
