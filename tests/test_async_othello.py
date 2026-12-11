import tempfile
import unittest
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic

import numpy as np
import torch

from models.registry import checkpoint_spec
from othello.batched import BatchedOthello
from othello.game import OthelloGame
from search.batched_mcts import BatchedMCTS
from training.async_othello import AsyncConfig, Checkpoints, Replay, _actor
from training.rgsc import RegretConfig, RegretPool


class AsyncOthelloTests(unittest.TestCase):
    def test_batched_rules_match_oasis_for_complete_games(self):
        game, reference = BatchedOthello(), OthelloGame(8)
        rng = np.random.default_rng(19)
        passes = 0
        for _ in range(12):
            state = game.initial_state()
            while state.winner is None:
                valid, = game.legal_actions_batch([state])
                np.testing.assert_array_equal(valid, reference.getValidMoves(state.board, state.player))
                action = int(rng.choice(np.flatnonzero(valid)))
                passes += int(action == game.pass_action)
                board, side = reference.getNextState(state.board, state.player, action)
                state = game.step(state, action)
                np.testing.assert_array_equal(state.board, board)
                self.assertEqual(state.player, side)
                result = reference.getGameEnded(board, 1)
                self.assertEqual(state.winner, None if result == 0 else int(result))
            self.assertFalse(game.legal_actions_batch([state]).any())
        self.assertGreater(passes, 0)

    def test_batched_search_uses_every_simulation_and_respects_legal_moves(self):
        game = BatchedOthello()
        first = game.initial_state()
        mask, = game.legal_actions_batch([first])
        states = [first, game.step(first, np.flatnonzero(mask)[0])]
        search = BatchedMCTS(
            game, lambda states, legal: (legal / legal.sum(axis=1, keepdims=True), np.zeros(len(states))),
            25, np.random.default_rng(117), batch_size=16,
        )
        results = search.search_batch(states, add_noise=True, collect_records=True)
        for state, result, valid in zip(states, results, game.legal_actions_batch(states), strict=True):
            self.assertEqual(int(result.visits.sum()), 25)
            self.assertAlmostEqual(float(result.policy.sum()), 1)
            self.assertEqual(int(result.visits[~valid].sum()), 0)
            self.assertIs(result.records[0], state)

    def test_milestones_keep_original_weights_and_store_resume_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = Checkpoints(root / "output", root / "work", 3000)

            def save(updates, value):
                return store.save(dict(updates=updates, rgsc=True, model={"weight": torch.tensor(value)}))

            self.assertIsNone(save(2999, 1))
            first = save(3000, 2)
            self.assertEqual(first.name, "step-000003000.pth.tar")
            self.assertIsNone(save(3000, 9))
            self.assertIsNone(save(3001, 3))
            self.assertEqual(store.load()["updates"], 3001)
            self.assertEqual(torch.load(store.durable, weights_only=True)["updates"], 3000)
            second = save(6000, 4)
            self.assertEqual(second.name, "step-000006000.pth.tar")
            self.assertEqual(checkpoint_spec(first), ("othello", (8, 8), True))
            self.assertEqual(torch.load(first, weights_only=True)["state_dict"]["weight"].item(), 2)
            self.assertEqual(Checkpoints(store.output, root / "new-work", 3000).load()["updates"], 6000)

    def test_rgsc_actor_finishes_a_game_with_batched_predictions(self):
        class LocalQueue(Queue):
            def cancel_join_thread(self):
                pass

        requests, response, samples, archives, errors = (LocalQueue() for _ in range(5))
        stop = Event()
        config = AsyncConfig(Path("."), Path("."), algorithm="rgsc", simulations=2, games_per_actor=1)
        worker = Thread(
            target=_actor, daemon=True,
            args=(config, 0, 0, requests, response, samples, archives, errors, stop, ()),
        )
        worker.start()
        result = None
        deadline = monotonic() + 10
        try:
            while result is None and monotonic() < deadline:
                try:
                    result = samples.get_nowait()
                    continue
                except Empty:
                    if not errors.empty():
                        self.fail(errors.get_nowait())
                try:
                    _, _, legal = requests.get(timeout=0.1)
                except Empty:
                    continue
                values = np.zeros(len(legal), dtype=np.float32)
                response.put((legal / legal.sum(axis=1, keepdims=True), values, values, values))
        finally:
            stop.set()
            worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertIsNotNone(result)
        (boards, policies, values, regrets), restarted = result
        self.assertFalse(restarted)
        self.assertGreaterEqual(len(boards), 8)
        self.assertEqual(len(boards) % 8, 0)
        self.assertEqual((len(policies), len(values), len(regrets)), (len(boards),) * 3)
        self.assertTrue(np.isfinite(regrets).all())

    def test_replay_can_expand_a_full_ring_and_rejects_too_small_resume(self):
        replay = Replay(3, "cpu")
        arrays = (
            np.zeros((5, 8, 8), dtype=np.int8), np.zeros((5, 65), dtype=np.float16),
            np.arange(5, dtype=np.int8), np.zeros(5, dtype=np.float16),
        )
        replay.append(arrays)
        expanded = Replay(5, "cpu")
        expanded.restore(replay.state(), replay.cursor)
        self.assertEqual(expanded.state()[2].tolist(), [2, 3, 4])
        self.assertEqual(expanded.cursor, 3)
        with self.assertRaisesRegex(ValueError, "smaller than the checkpoint"):
            Replay(2, "cpu").restore(replay.state(), replay.cursor)

    def test_regret_archive_snapshot_loads_as_weights_only(self):
        game = BatchedOthello()
        state = game.initial_state()
        action = int(np.flatnonzero(game.legal_actions_batch([state])[0])[0])
        state = game.step(state, action)
        pool = RegretPool(RegretConfig())
        pool.offer((action,), state, np.float32(0.5))
        pool.update((action,), 1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.pt"
            torch.save(pool.snapshot(), path)
            self.assertEqual(torch.load(path, weights_only=True), [((action,), 0.75)])


if __name__ == "__main__":
    unittest.main()
