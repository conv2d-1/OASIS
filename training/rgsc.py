"""Regret-guided self-play on the existing OASIS coach and search tree."""

import logging
from dataclasses import dataclass

import numpy as np

from search.mcts import MCTS
from training.coach import Coach

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegretConfig:
    capacity: int = 100
    restart_probability: float = 0.5
    temperature: float = 0.1
    ema: float = 0.5
    warmup_rounds: int = 0

    def __post_init__(self):
        if self.capacity < 1 or self.warmup_rounds < 0 or not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("invalid RGSC capacity, temperature or warm-up")
        if not 0 <= self.restart_probability <= 1 or not 0 <= self.ema <= 1:
            raise ValueError("RGSC restart probability and EMA must be between 0 and 1")


def suffix_regrets(chosen_q, outcomes):
    errors = np.square(np.asarray(chosen_q, dtype=np.float64) - outcomes)
    return np.cumsum(errors[::-1])[::-1] / np.arange(len(errors), 0, -1)


def _sample_priority(priorities, rng, temperature):
    priorities = np.asarray(priorities)
    weights = np.ones_like(priorities, dtype=np.float64)
    positive = priorities > 0
    if positive.any():
        logits = np.log(priorities[positive])
        weights.fill(0)
        weights[positive] = np.exp((logits - logits.max()) / temperature)
    return int(rng.choice(len(weights), p=weights / weights.sum()))


class RegretPool:
    """A per-actor archive of restart positions keyed by their move prefixes."""

    def __init__(self, config):
        self.config = config
        self.entries = {}

    def offer(self, prefix, state, regret):
        if not prefix or state.winner is not None or prefix in self.entries:
            return
        if len(self.entries) >= self.config.capacity:
            lowest = min(self.entries, key=lambda key: self.entries[key][1])
            if regret <= self.entries[lowest][1]:
                return
            del self.entries[lowest]
        self.entries[prefix] = state, float(regret)

    def sample(self, rng):
        keys = list(self.entries)
        priorities = [self.entries[key][1] for key in keys]
        prefix = keys[_sample_priority(priorities, rng, self.config.temperature)]
        return prefix, self.entries[prefix][0]

    def update(self, prefix, regret):
        if prefix in self.entries:
            state, previous = self.entries[prefix]
            ema = self.config.ema
            self.entries[prefix] = state, (1 - ema) * previous + ema * regret

    def snapshot(self):
        return [(prefix, regret) for prefix, (_, regret) in self.entries.items()]


class RegretCoach(Coach):
    def __init__(self, game, nnet, args, *, config, seed):
        super().__init__(game, nnet, args)
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.archive = {}
        self.restarts = self.main_insertions = self.tree_insertions = 0

    @property
    def warming_up(self):
        return self.iteration <= self.config.warmup_rounds

    def _new_search(self):
        return MCTS(self.game, self.nnet, self.args, evaluate_leaf=self._predict_candidate)

    def _start_episode(self):
        self.opening = self.candidate = None
        self.moves = []
        if not self.warming_up and self.archive and self.rng.random() < self.config.restart_probability:
            keys = list(self.archive)
            priorities = [item[0] for item in self.archive.values()]
            self.opening = keys[_sample_priority(priorities, self.rng, self.config.temperature)]
            _, board, player, ply = self.archive[self.opening]
            self.restarts += 1
            # The tree stores a canonical board. The episode needs the real colors.
            return board * player, player, ply
        return super()._start_episode()

    def _search_policy(self, board, temp, ply):
        self.ply = ply
        return self.mcts.getActionProb(board, temp=temp, player=self.curPlayer)

    def _predict_candidate(self, board, player, depth):
        ply = self.ply + depth
        if self.warming_up or self.opening is not None or ply == 0:
            return self.nnet.predict(board)
        policy, value, regret, rank = self.nnet.predict(board, return_regret=True)
        if self.candidate is None or rank > self.candidate[0]:
            position = self.game.stringRepresentation(board), player
            self.candidate = rank, regret, position, board.copy(), player, ply
        return policy, value

    def _observe_move(self, board, action, copies):
        key = self.game.stringRepresentation(board)
        self.moves.append((key, self.curPlayer, self.mcts.Qsa.get((key, action), 0.0), copies))

    def _finish_episode(self, examples, result):
        samples = super()._finish_episode(examples, result)
        value = result if abs(result) == 1 else 0
        outcomes = [value * player * self.curPlayer for _, player, _, _ in self.moves]
        regrets = suffix_regrets([q for _, _, q, _ in self.moves], outcomes)
        if self.opening is not None:
            old, board, player, ply = self.archive[self.opening]
            self.archive[self.opening] = (old + self.config.ema * (float(regrets[0]) - old), board, player, ply)
        elif self.candidate is not None:
            _, estimate, key, board, player, ply = self.candidate
            actual = {(position, side): regret for (position, side, _, _), regret in zip(self.moves, regrets)}
            regret = float(actual.get(key, estimate))
            if key not in self.archive:
                if len(self.archive) == self.config.capacity:
                    lowest = min(self.archive, key=lambda pos: self.archive[pos][0])
                    if regret > self.archive[lowest][0]:
                        del self.archive[lowest]
                if len(self.archive) < self.config.capacity:
                    self.archive[key] = regret, board, player, ply
                    self.main_insertions += int(key in actual)
                    self.tree_insertions += int(key not in actual)
        expanded = np.repeat(regrets, [copies for _, _, _, copies in self.moves])
        return [(*sample, float(regret)) for sample, regret in zip(samples, expanded, strict=True)]

    def _train(self, examples):
        log.info("RGSC warmup=%s restarts=%d buffer=%d main=%d tree=%d",
                 self.warming_up, self.restarts, len(self.archive), self.main_insertions, self.tree_insertions)
        self.nnet.train(examples, warmup=self.warming_up)

    def _accept(self, previous_wins, new_wins):
        return self.warming_up or super()._accept(previous_wins, new_wins)
