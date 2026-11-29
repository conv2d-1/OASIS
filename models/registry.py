"""Identify OASIS checkpoint compatibility for the existing agent catalog."""

from functools import lru_cache
from pathlib import Path

import torch


def checkpoint_spec(path):
    path = Path(path)
    stat = path.stat()
    return _checkpoint_spec(path.resolve(), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=128)
def _checkpoint_spec(path, modified, length):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if "game" in payload:
        return payload["game"], tuple(payload["size"]), bool(payload["regret"])
    actions = payload["state_dict"]["fc3.bias"].numel()
    size = {37: 6, 65: 8}.get(actions)
    if size is None:
        raise ValueError(f"unknown legacy Othello checkpoint: {path.name}")
    return "othello", (size, size), False
