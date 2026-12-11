"""Batched PUCT for the asynchronous learner."""

from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from othello.batched import Position


@dataclass(slots=True)
class _Node:
    state: Position
    prior: np.ndarray
    value: float
    actions: np.ndarray
    children: list = field(init=False)
    visits: np.ndarray = field(init=False)
    sums: np.ndarray = field(init=False)
    pending: np.ndarray = field(init=False)
    selection_prior: np.ndarray = field(init=False)

    def __post_init__(self):
        size = len(self.actions)
        self.children = [None] * size
        self.visits = np.zeros(size, dtype=np.int32)
        self.sums = np.zeros(size, dtype=np.float32)
        self.pending = np.zeros(size, dtype=np.int32)
        self.selection_prior = self.prior[self.actions]


@dataclass(slots=True)
class _Tree:
    root: _Node
    remaining: int
    records: list[Position] = field(default_factory=list)


class SearchResult(NamedTuple):
    policy: np.ndarray
    visits: np.ndarray
    action_values: np.ndarray
    records: list[Position]


class BatchedMCTS:
    """Reserve paths with virtual loss, then evaluate new leaves in waves."""

    def __init__(self, game, predict, simulations, rng, *, max_depth=32, batch_size=96, cpuct=1.0):
        self.game = game
        self.predict = predict
        self.simulations = simulations
        self.rng = rng
        self.max_depth = max_depth
        self.batch_size = batch_size
        self.cpuct = cpuct

    def search_batch(self, states, *, add_noise=False, collect_records=False):
        roots = []
        for start in range(0, len(states), self.batch_size):
            roots.extend(self._evaluate(states[start:start + self.batch_size]))
        trees = [_Tree(root, self.simulations) for root in roots]
        active = deque(tree for tree in trees if len(tree.root.actions))
        for tree in trees:
            if collect_records:
                tree.records.append(tree.root.state)
        if add_noise:
            for tree in active:
                root = tree.root
                count = len(root.actions)
                root.selection_prior = (
                    0.75 * root.selection_prior + 0.25 * self.rng.dirichlet([10.0 / count] * count)
                )

        while active:
            wave = []
            blocked = 0
            while active and len(wave) < self.batch_size and blocked < len(active):
                tree = active.popleft()
                selection = self._reserve(tree.root)
                if selection is None:
                    blocked += 1
                else:
                    wave.append((tree, *selection))
                    tree.remaining -= 1
                    blocked = 0
                if tree.remaining:
                    active.append(tree)
            self._finish(wave, collect_records)
        return [self._result(tree) for tree in trees]

    def _reserve(self, root):
        node = root
        path = []
        while node is not None and len(path) < self.max_depth and len(node.actions):
            available = np.asarray([child is not None for child in node.children]) | (node.pending == 0)
            if not available.any():
                return None
            effective = node.visits + node.pending
            q = (node.sums - node.pending) / np.maximum(effective, 1)
            bonus = self.cpuct * node.selection_prior * np.sqrt(max(1, effective.sum())) / (1 + effective)
            scores = q + bonus
            tied = np.flatnonzero(available & (scores == scores[available].max()))
            index = int(self.rng.choice(tied)) if len(tied) > 1 else int(tied[0])
            path.append((node, index))
            node = node.children[index]
        for parent, index in path:
            parent.pending[index] += 1
        return path, node

    def _finish(self, wave, collect_records):
        missing = [path[-1] for _, path, leaf in wave if leaf is None]
        states = self.game.step_batch(
            [parent.state for parent, _ in missing],
            [parent.actions[index] for parent, index in missing],
            validate=False,
        )
        new_nodes = iter(self._evaluate(states))
        for tree, path, leaf in wave:
            if leaf is None:
                leaf = next(new_nodes)
                parent, index = path[-1]
                parent.children[index] = leaf
                if collect_records:
                    tree.records.append(leaf.state)
            for parent, index in reversed(path):
                value = leaf.value * leaf.state.player * parent.state.player
                parent.pending[index] -= 1
                parent.visits[index] += 1
                parent.sums[index] += value

    def _evaluate(self, states):
        if not states:
            return []
        legal = self.game.legal_actions_batch(states)
        ongoing = np.flatnonzero(legal.any(axis=1))
        policies = np.zeros(legal.shape, dtype=np.float32)
        values = np.asarray(
            [state.value_for(state.player) if state.winner is not None else 0 for state in states],
            dtype=np.float32,
        )
        if ongoing.size:
            policies[ongoing], values[ongoing] = self.predict([states[i] for i in ongoing], legal[ongoing])
        return [
            _Node(state, policy, float(value), np.flatnonzero(mask))
            for state, policy, value, mask in zip(states, policies, values, legal, strict=True)
        ]

    def _result(self, tree):
        root = tree.root
        visits = np.zeros(self.game.action_size, dtype=np.int32)
        visits[root.actions] = root.visits
        q = np.zeros(self.game.action_size, dtype=np.float32)
        q[root.actions] = root.sums / np.maximum(root.visits, 1)
        total = visits.sum()
        policy = (visits / total).astype(np.float32) if total else root.prior.copy()
        return SearchResult(policy, visits, q, tree.records)
