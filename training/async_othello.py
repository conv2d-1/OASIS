"""Asynchronous self-play and CUDA learning for 8×8 Othello."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
import json
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full
import signal
from tempfile import NamedTemporaryFile
import threading
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from models.networks import OthelloNNet, args as network_args
from othello.batched import BatchedOthello, Position
from othello.game import OthelloGame
from search.batched_mcts import BatchedMCTS
from training.rgsc import RegretConfig, RegretPool, suffix_regrets


@dataclass(frozen=True)
class AsyncConfig:
    output: Path
    work_dir: Path
    algorithm: str = "alphazero"
    seed: int = 117
    simulations: int = 25
    actors: int = 12
    games_per_actor: int = 24
    inference_batch: int = 512
    max_batch: int = 33792
    replay: int = 500000
    warmup: int = 4096
    reuse: int = 48
    checkpoint_every: int = 3000
    stop_after_updates: int = 0
    learning_rate: float | None = None
    regret: RegretConfig = field(default_factory=RegretConfig)

    def __post_init__(self):
        if self.algorithm not in {"alphazero", "rgsc"}:
            raise ValueError("Choose alphazero or rgsc")
        counts = (
            self.simulations, self.actors, self.games_per_actor, self.inference_batch,
            self.replay, self.warmup, self.reuse, self.checkpoint_every,
        )
        if min(counts) < 1 or self.seed < 0 or self.stop_after_updates < 0:
            raise ValueError("Training counts must be positive and seed and stop limit must be nonnegative")
        if not 2 <= self.max_batch <= self.replay or self.warmup > self.replay:
            raise ValueError("Batch cap must be at least two, and batch cap and warm-up must fit in replay")
        if self.learning_rate is not None and (not np.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError("Learning rate must be positive and finite")
        if self.regret.warmup_rounds:
            raise ValueError("Asynchronous RGSC uses immediate self-play with no warm-up rounds")

    @property
    def rgsc(self):
        return self.algorithm == "rgsc"


class _ActorStopped(Exception):
    pass


def _send(queue, item, stop):
    while not stop.is_set():
        try:
            queue.put(item, timeout=0.25)
            return
        except Full:
            continue
    raise _ActorStopped


def _prefix(state):
    actions = []
    while state.previous is not None:
        actions.append(state.last_action)
        state = state.previous
    return tuple(reversed(actions))


@dataclass
class _Episode:
    state: Position
    opening: tuple[int, ...] | None = None
    examples: list = field(default_factory=list)
    chosen_q: list = field(default_factory=list)
    candidate: tuple | None = None


def _begin(game, pool, rng):
    if pool is not None and pool.entries and rng.random() < pool.config.restart_probability:
        opening, state = pool.sample(rng)
        return _Episode(state, opening)
    return _Episode(game.initial_state())


def _choose(policy, ply, rng):
    if ply >= 14:
        return int(rng.choice(np.flatnonzero(policy == policy.max())))
    return int(rng.choice(len(policy), p=policy.astype(np.float64) / policy.sum(dtype=np.float64)))


def _observe(episode, search, action, candidates):
    episode.chosen_q.append(search.action_values[action])
    if episode.opening is not None:
        return
    for state in search.records:
        if state.ply and state in candidates:
            rank, regret = candidates[state]
            if episode.candidate is None or rank > episode.candidate[0]:
                episode.candidate = rank, regret, state


def _finish_episode(episode, pool):
    positions, policies = zip(*episode.examples)
    boards = np.asarray([state.board * state.player for state in positions], dtype=np.int8)
    policy = np.asarray(policies, dtype=np.float16)
    values = np.asarray([episode.state.value_for(state.player) for state in positions], dtype=np.int8)
    regrets = np.zeros(len(values), dtype=np.float16)
    if pool is not None:
        targets = suffix_regrets(episode.chosen_q, values)
        regrets = targets.astype(np.float16)
        if episode.opening is not None:
            pool.update(episode.opening, float(targets[0]))
        elif episode.candidate is not None:
            _, estimate, state = episode.candidate
            prefix = _prefix(state)
            on_main = state.ply < len(targets) and _prefix(episode.state)[:state.ply] == prefix
            pool.offer(prefix, state, float(targets[state.ply]) if on_main else estimate)

    # Keep the pass probability fixed under the eight board symmetries.
    boards_out = []
    policies_out = []
    policy_board = policy[:, :64].reshape(-1, 8, 8)
    for rotation in range(4):
        board = np.rot90(boards, rotation, axes=(1, 2))
        placement = np.rot90(policy_board, rotation, axes=(1, 2))
        boards_out.extend((board, board[:, :, ::-1]))
        policies_out.extend((placement, placement[:, :, ::-1]))
    policy_out = np.concatenate((np.concatenate(policies_out).reshape(-1, 64), np.tile(policy[:, 64:], (8, 1))), axis=1)
    arrays = np.concatenate(boards_out), policy_out, np.tile(values, 8), np.tile(regrets, 8)
    return arrays, episode.opening is not None


def _actor(config, index, start_update, requests, response, samples, archives, errors, stop, saved):
    for queue in (requests, samples, archives):
        queue.cancel_join_thread()
    try:
        game = BatchedOthello()
        search_seed, episode_seed = np.random.SeedSequence([config.seed, index, start_update]).spawn(2)
        rng = np.random.default_rng(episode_seed)
        pool = RegretPool(config.regret) if config.rgsc else None
        if pool is not None:
            for prefix, priority in saved:
                state = game.initial_state()
                for action in prefix:
                    state = game.step(state, action)
                pool.offer(tuple(prefix), state, priority)
        candidates = {}
        collect = False

        def predict(states, legal):
            boards = np.stack([state.board * state.player for state in states])
            _send(requests, (index, boards, legal), stop)
            while not stop.is_set():
                try:
                    policy, value, *aux = response.get(timeout=0.25)
                    if collect:
                        regret, ranking = aux
                        candidates.update(zip(states, zip(ranking, regret, strict=True), strict=True))
                    return policy, value
                except Empty:
                    continue
            raise _ActorStopped

        search = BatchedMCTS(
            game, predict, config.simulations, np.random.default_rng(search_seed),
            batch_size=min(96, config.inference_batch),
        )
        active = [_begin(game, pool, rng) for _ in range(config.games_per_actor)]
        completed = 0
        while not stop.is_set():
            states = [episode.state for episode in active]
            candidates.clear()
            collect = pool is not None and any(episode.opening is None for episode in active)
            results = search.search_batch(states, add_noise=True, collect_records=collect)
            actions = [_choose(result.policy, state.ply, rng) for result, state in zip(results, states, strict=True)]
            following = game.step_batch(states, actions, validate=False)
            for slot, (episode, result, action, state) in enumerate(zip(active, results, actions, following, strict=True)):
                if pool is not None:
                    _observe(episode, result, action, candidates)
                episode.examples.append((episode.state, result.policy))
                episode.state = state
                if state.winner is not None:
                    _send(samples, _finish_episode(episode, pool), stop)
                    active[slot] = _begin(game, pool, rng)
                    completed += 1
                    if pool is not None and completed % 8 == 0:
                        _send(archives, (index, pool.snapshot()), stop)
    except _ActorStopped:
        return
    except Exception:
        errors.put(traceback.format_exc())
        raise


class _Inference:
    def __init__(self, config, model, requests, responses, stop):
        self.config = config
        self.model = model
        self.requests = requests
        self.responses = responses
        self.stop = stop
        self.lock = threading.Lock()
        self.error = None
        self.samples = self.batches = 0

    @torch.inference_mode()
    def run(self):
        try:
            self._loop()
        except _ActorStopped:
            return
        except Exception:
            self.error = traceback.format_exc()

    def _loop(self):
        stream = torch.cuda.Stream()
        pending = None
        while not self.stop.is_set():
            try:
                first = pending if pending is not None else self.requests.get(timeout=0.2)
            except Empty:
                continue
            pending = None
            requests = [first]
            count = len(first[1])
            deadline = time.monotonic() + 0.0015
            while count < self.config.inference_batch and (remaining := deadline - time.monotonic()) > 0:
                try:
                    request = self.requests.get(timeout=remaining)
                except Empty:
                    break
                if count + len(request[1]) > self.config.inference_batch:
                    pending = request
                    break
                requests.append(request)
                count += len(request[1])
            boards = np.concatenate([request[1] for request in requests])
            legal = np.concatenate([request[2] for request in requests])
            with self.lock, torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16):
                inputs = torch.from_numpy(boards).to("cuda", torch.bfloat16)
                mask = torch.from_numpy(legal).to("cuda")
                log_policy, values, *aux = self.model(inputs, return_regret=self.config.rgsc)
                policies = torch.softmax(log_policy.float().masked_fill(~mask, -torch.inf), dim=1)
                results = [policies.cpu().numpy(), values.float().flatten().cpu().numpy()]
                results.extend(value.float().cpu().numpy() for value in aux)
            offset = 0
            for index, batch, _ in requests:
                end = offset + len(batch)
                _send(self.responses[index], tuple(value[offset:end] for value in results), self.stop)
                offset = end
            self.samples += count
            self.batches += 1

    @torch.no_grad()
    def refresh(self, source):
        torch.cuda.synchronize()
        with self.lock:
            self.model.load_state_dict(source.state_dict())
            torch.cuda.current_stream().synchronize()


class Replay:
    def __init__(self, capacity, device="cuda"):
        self.capacity = capacity
        self.length = self.cursor = 0
        self.data = (
            torch.empty((capacity, 8, 8), device=device, dtype=torch.int8),
            torch.empty((capacity, 65), device=device, dtype=torch.float16),
            torch.empty(capacity, device=device, dtype=torch.int8),
            torch.empty(capacity, device=device, dtype=torch.float16),
        )

    def append(self, arrays):
        for start in range(0, len(arrays[0]), self.capacity):
            parts = [array[start:start + self.capacity] for array in arrays]
            count = len(parts[0])
            first = min(count, self.capacity - self.cursor)
            for dest, part in zip(self.data, parts, strict=True):
                part = torch.from_numpy(part)
                dest[self.cursor:self.cursor + first].copy_(part[:first])
                dest[:count - first].copy_(part[first:])
            self.cursor = (self.cursor + count) % self.capacity
            self.length = min(self.length + count, self.capacity)

    def sample(self, batch):
        ids = torch.randint(self.length, (batch,), device=self.data[0].device)
        return tuple(array[ids] for array in self.data)

    def state(self):
        return [array[:self.length].cpu() for array in self.data]

    def restore(self, arrays, cursor):
        length = len(arrays[0])
        if length > self.capacity:
            raise ValueError(f"Replay capacity {self.capacity} is smaller than the checkpoint's {length} samples")
        if not 0 <= cursor <= length:
            raise ValueError("Invalid checkpoint replay cursor")
        if length < self.capacity and cursor < length:
            # The saved ring was full. Preserve its order when expanding it.
            arrays = [torch.cat((array[cursor:], array[:cursor])) for array in arrays]
            cursor = length
        for dest, source in zip(self.data, arrays, strict=True):
            dest[:length].copy_(source)
        self.length = length
        self.cursor = cursor % self.capacity


def _network(game, rgsc):
    model = OthelloNNet(game, network_args, regret=rgsc).to("cuda", memory_format=torch.channels_last)
    # The OASIS linear input expects its convolution features in NCHW order.
    model.bn4.register_forward_hook(lambda _layer, _inputs, result: result.contiguous())
    return model


def _losses(model, example, rgsc):
    boards, target_policy, target_value, target_regret = example
    with torch.autocast("cuda", dtype=torch.bfloat16):
        log_policy, value, *aux = model(boards.to(torch.bfloat16), return_regret=rgsc)
    losses = (
        -(target_policy.float() * log_policy.float()).sum(1).mean(),
        F.mse_loss(value.float().flatten(), target_value.float()),
    )
    if rgsc:
        regret, ranking = (result.float() for result in aux)
        target_regret = target_regret.float()
        losses += (
            F.mse_loss(regret, target_regret),
            torch.logsumexp(ranking, dim=0) - torch.logsumexp(ranking + target_regret, dim=0),
        )
    return losses


def _probe_batch(config, model, optimizer, log):
    initial = {key: value.clone() for key, value in model.state_dict().items()}

    def probe(batch):
        zeros = torch.zeros(batch, device="cuda")
        example = (
            torch.zeros((batch, 8, 8), device="cuda", dtype=torch.bfloat16),
            torch.full((batch, 65), 1 / 65, device="cuda"), zeros, zeros,
        )
        sum(_losses(model, example, config.rgsc)).backward()

    # Account for Adam's allocations without taking a real optimization step.
    probe(min(64, config.max_batch))
    optimizer.step()
    with torch.no_grad():
        for state in optimizer.state.values():
            for value in state.values():
                if torch.is_tensor(value):
                    value.zero_()
    model.load_state_dict(initial)
    del initial
    buffers = [(buffer, buffer.clone()) for buffer in model.buffers()]
    options = (32768, 30720, 28672, 26624, 24576, 22528, 20480, 18432, 16384,
               14336, 12288, 10240, 8192, 6144, 4096, 2048, 1024, 512, 256, 128, 64, 2)
    batches = [config.max_batch, *(batch for batch in options if batch < config.max_batch)]
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        try:
            probe(batch)
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            if free >= 1.7 * 1024**3:
                log("batch_probe", batch=batch, memory_used_mib=(total - free) // 1024**2)
                return batch
        except torch.OutOfMemoryError:
            continue
        finally:
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for target, original in buffers:
                    target.copy_(original)
    raise RuntimeError("No training batch left enough GPU memory for inference")


def _atomic_save(data, path):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False) as file:
            temporary = Path(file.name)
            torch.save(data, file)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Checkpoints:
    def __init__(self, output, work_dir, interval):
        self.output = output.resolve()
        self.work_dir = work_dir.resolve()
        self.interval = interval
        self.milestones = self.output / "milestones"
        self.milestones.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state = self.work_dir / "state.pt"
        self.durable = self.output / "state.pt"
        self.latest = self.output / "latest.pth.tar"

    def load(self):
        paths = dict.fromkeys((self.state, self.durable))
        snapshots = [torch.load(path, map_location="cpu", mmap=True, weights_only=True) for path in paths if path.is_file()]
        return max(snapshots, key=lambda snapshot: snapshot["updates"], default=None)

    def milestone(self, updates):
        return self.milestones / f"step-{updates:09d}.pth.tar"

    def due(self, updates):
        return updates > 0 and updates % self.interval == 0 and not self.milestone(updates).exists()

    def save(self, state, *, durable=False):
        updates = state["updates"]
        target = self.milestone(updates) if self.due(updates) else None
        _atomic_save(state, self.state)
        if self.state != self.durable and (durable or target or not self.durable.exists()):
            _atomic_save(state, self.durable)
        weights = dict(state_dict=state["model"], game="othello", size=(8, 8), regret=state["rgsc"], updates=updates)
        if target:
            _atomic_save(weights, target)
        _atomic_save(weights, self.latest)
        return target


@dataclass
class _Progress:
    updates: int = 0
    games: int = 0
    generated: int = 0
    used: int = 0
    restarts: int = 0


@contextmanager
def _exclusive_run(output, work_dir):
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted({directory.resolve() / ".train.lock" for directory in (output, work_dir)})
    with ExitStack() as stack:
        for path in paths:
            handle = stack.enter_context(path.open("ab"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Another training process is using this output or work directory") from exc
        yield


@contextmanager
def _interrupts():
    interrupted = threading.Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    old_handlers = [signal.signal(sig, lambda *_: interrupted.set()) for sig in signals]
    try:
        yield interrupted
    finally:
        for sig, handler in zip(signals, old_handlers, strict=True):
            signal.signal(sig, handler)


def train(config):
    """Train until a pause marker, termination signal, or optional update limit."""
    if not torch.cuda.is_available():
        raise ValueError("Asynchronous Othello training requires a visible CUDA device")
    with _exclusive_run(config.output, config.work_dir), _interrupts() as interrupted:
        with (config.output / "train.jsonl").open("a", encoding="utf-8", buffering=1) as stream:
            def log(event, **fields):
                line = json.dumps({"event": event, **fields})
                print(line, file=stream)
                print(line, flush=True)

            _train(config, interrupted, log)


def _train(config, interrupted, log):
    pause = config.output / "pause.request"
    if pause.exists():
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(config.seed)
    checkpoints = Checkpoints(config.output, config.work_dir, config.checkpoint_every)
    state = checkpoints.load()
    if state is not None and state["rgsc"] != config.rgsc:
        raise ValueError("Checkpoint belongs to a different algorithm")

    game = OthelloGame(8)
    model = _network(game, config.rgsc)
    inference_model = _network(game, config.rgsc).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate or network_args.lr, fused=True)
    replay = Replay(config.replay)
    batch = _probe_batch(config, model, optimizer, log)
    progress = _Progress()
    actor_archives = {}
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if config.learning_rate is not None:
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate
        replay.restore(state["replay"], state["cursor"])
        actor_archives.update(state.get("archives", {}))
        progress = _Progress(**{key: state.get(key, 0) for key in vars(progress)})
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    inference_model.load_state_dict(model.state_dict())
    torch.cuda.reset_peak_memory_stats()
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    requests = ctx.Queue(config.actors * 2)
    samples = ctx.Queue(config.actors * 24)
    archives = ctx.Queue(config.actors * 4)
    errors = ctx.Queue()
    responses = [ctx.Queue(1) for _ in range(config.actors)]
    workers = [
        ctx.Process(
            target=_actor, daemon=True,
            args=(config, index, progress.updates, requests, responses[index], samples,
                  archives, errors, stop, actor_archives.get(index, ())),
        )
        for index in range(config.actors)
    ]
    service = _Inference(config, inference_model, requests, responses, stop)
    thread = threading.Thread(target=service.run, daemon=True)
    log("start", algorithm=config.algorithm, board_size=[8, 8], updates=progress.updates, batch_size=batch,
        simulations=config.simulations, actors=config.actors, games_per_actor=config.games_per_actor,
        seed=config.seed, reuse_cap=config.reuse, learning_rate=optimizer.param_groups[0]["lr"],
        checkpoint_every=config.checkpoint_every, parameters=sum(parameter.numel() for parameter in model.parameters()))
    last_loss = None

    def loss_metrics():
        if last_loss is None:
            return {}
        names = ("policy_loss", "value_loss", "regret_loss", "ranking_loss")
        values = torch.stack(last_loss).cpu().tolist()
        if not np.isfinite(values).all():
            raise RuntimeError("Non-finite training loss")
        return dict(zip(names, values), total_loss=sum(values))

    def stats(event, **fields):
        free, total = torch.cuda.mem_get_info()
        log(event, updates=progress.updates, games=progress.games, positions=progress.generated,
            restarts=progress.restarts, replay=replay.length, batch_size=batch,
            inference_samples=service.samples, inference_batches=service.batches,
            gpu_used_mib=(total - free) // 1024**2,
            peak_gpu_alloc_mib=torch.cuda.max_memory_allocated() // 1024**2,
            **loss_metrics(), **fields)

    def save(*, durable=False):
        loss_metrics()
        payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), replay=replay.state(),
                       cursor=replay.cursor, rgsc=config.rgsc, archives=actor_archives,
                       cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), **asdict(progress))
        milestone = checkpoints.save(payload, durable=durable)
        if milestone is not None:
            stats("milestone", checkpoint=milestone.name)
        stats("saved")

    def done():
        return interrupted.is_set() or pause.exists() or bool(
            config.stop_after_updates and progress.updates >= config.stop_after_updates
        )

    last_log = last_save = time.monotonic()
    last_refresh = last_saved = progress.updates
    try:
        if checkpoints.due(progress.updates):
            save(durable=True)
        if done():
            return
        for worker in workers:
            worker.start()
        thread.start()
        while not done():
            if service.error:
                raise RuntimeError(service.error)
            if any(worker.exitcode is not None for worker in workers):
                try:
                    failure = errors.get(timeout=1)
                except Empty:
                    failure = "Self-play worker exited"
                raise RuntimeError(failure)
            for _ in range(128):
                try:
                    examples, restarted = samples.get_nowait()
                except Empty:
                    break
                replay.append(examples)
                progress.generated += len(examples[0])
                progress.games += 1
                progress.restarts += int(restarted)
            for _ in range(64):
                try:
                    index, archive = archives.get_nowait()
                except Empty:
                    break
                actor_archives[index] = archive

            for _ in range(4):
                if (done() or replay.length < max(batch, config.warmup)
                        or progress.used + batch > progress.generated * config.reuse):
                    break
                optimizer.zero_grad(set_to_none=True)
                losses = _losses(model, replay.sample(batch), config.rgsc)
                sum(losses).backward()
                optimizer.step()
                last_loss = tuple(loss.detach() for loss in losses)
                progress.updates += 1
                progress.used += batch
                if checkpoints.due(progress.updates):
                    save(durable=True)
                    last_save, last_saved = time.monotonic(), progress.updates
            if progress.updates - last_refresh >= 24:
                loss_metrics()
                service.refresh(model)
                last_refresh = progress.updates
            now = time.monotonic()
            if now - last_log >= 15:
                stats("metrics")
                last_log = now
            if progress.updates > last_saved and (last_saved == 0 or now - last_save >= 120):
                save()
                last_save, last_saved = now, progress.updates
            if replay.length < max(batch, config.warmup) or progress.used + batch > progress.generated * config.reuse:
                stop.wait(0.01)
        if replay.length:
            save(durable=True)
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=3)
        for worker in workers:
            if worker.pid is not None:
                worker.join(timeout=0.2)
                if worker.is_alive():
                    worker.terminate()
        for worker in workers:
            if worker.pid is not None:
                worker.join(timeout=1)
