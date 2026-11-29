"""Use torchrun with the same OASIS coach and network."""

import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@contextmanager
def training_device(requested):
    kind = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if "RANK" not in os.environ:
        yield torch.device(kind)
        return
    device = torch.device(kind)
    if kind == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if kind == "cuda" else "gloo")
    try:
        yield device
    finally:
        dist.destroy_process_group()


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def episodes_for_rank(episodes):
    if not dist.is_initialized():
        return episodes
    size = dist.get_world_size()
    if episodes < size:
        raise ValueError("--episodes must be at least the number of DDP ranks")
    return episodes // size + int(rank() < episodes % size)


def sync_model(model):
    if dist.is_initialized():
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)


def distributed_training(model, device, batch_count, batch_size):
    if not dist.is_initialized():
        return model, batch_count, batch_size
    # All ranks must take the same number of optimizer steps with equal batch sizes.
    budget = torch.tensor([batch_count, -batch_size], device=device)
    dist.all_reduce(budget, op=dist.ReduceOp.MAX)
    steps, negative_size = budget.tolist()
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    return wrapped, steps, -negative_size
