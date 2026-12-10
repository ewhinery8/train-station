"""PyTorch twin of the `dqn` example: Double DQN on the find-and-deliver world.

A delivery robot must pick up a load and bring it to the depot across open ground, mud and walls.
The program learns the moves from the delivery reward alone with a deep Q network (Mnih et al.,
2015) in its stable modern form: a Double DQN target (van Hasselt et al., 2016), a Huber loss, a
replay buffer, a slowly averaged target network and a decaying epsilon. It ends by checking, on
128 held-out episodes, that the policy reaches a share of the exact optimum's return.

Rust program: crates/train-station-examples/src/bin/reinforcement_learning/dqn.rs
Guide:        docs/tutorials/reinforcement_learning/dqn.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/reinforcement_learning/dqn.py \
                [--preset tiny|small|volume] [--seed N] [--threads N] [--output DIR]
              (output default: <temp>/train-station-examples/dqn/pytorch)

Same settings as the Rust program: 30,000 iterations of 4 steps from 32 lanes, 4 updates per
iteration on batches of 128 from a replay of 100,000 rows (2,048 random warm-up rows first), a
[12, 128, 128, 5] ReLU network, AdamW at 3e-4 with no weight decay, Huber loss, global gradient
norm clipped to 10, Polyak tau 0.005 after every update, epsilon 1.0 to 0.05 over the first 20% of
the iterations, discount from the preset (0.97 on `tiny`). The world, the held-out episodes, the
optimum and the curve are the Rust kit's, bit for bit, from `world.py` (the one allowed import).

Random numbers: the world and the evaluation use `world.Stream` (identical to Train Station's),
the learner uses torch's generator, `torch.manual_seed(SEED)` with SEED = 1 (`--seed` changes it
and the environment stream, as editing `SEED` does in the Rust program). Initial weights, the
exploration draws and the replay indices therefore differ from the Rust run; the curve is
comparable, not identical.

Threads: `torch.set_num_threads(THREADS)`, THREADS = 1. One collect-and-update iteration took
6.4 ms at 1 thread, 6.2 ms at 4, 8.3 ms at 8 and was wrecked by oversubscription at 24 (measured
on a busy shared host): these networks are too small for threads to help, so one is used. Train
Station uses its own thread pool over all cores by default.

Train Station vs PyTorch in this example:
  * The Q network is an `nn.Sequential`; Train Station keeps its weights in a `Parameters` store
    next to a stateless `Feedforward`, and builds the frozen target with `frozen_copy`. Here the
    target is a `deepcopy` with `requires_grad_(False)`, and Polyak averaging is in-place
    `torch._foreach_*` under `no_grad`.
  * Train Station Tensors are values and deferred: a replay push rewrites a whole table, so the
    Rust buffer pushes one chunk per iteration and every step ends in `eval()`. torch is eager
    and writes rows in place, so the ring buffer below is a few lines of slice assignment.
  * `loss.backward()`, `clip_grad_norm_` and `AdamW.step()` replace `clip_global_norm` and the
    explicit `optimizer.step(parameters, gradients)`; `zero_grad` replaces `zero_gradients`.
  * `gather`, `argmax`, `where_cond` are `gather`, `argmax`, `torch.where`; the Huber loss is
    `F.huber_loss` (Train Station has its own `huber_loss`).
"""

import argparse
import copy
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from world import (
    CURVE_HEADER,
    PRESETS,
    RANDOM_POLICY_SEED,
    WORLD_SEED,
    ActionMode,
    Environment,
    EpisodeLog,
    Report,
    Stream,
    Target,
    curve_row,
    ensure_near_optimum,
    evaluate_against,
    host_line,
    make_world,
    random_actions,
)

SEED = 1  # the run seed; every random stream is `SEED * 8 + role`
ROLE_ENVIRONMENT = 5
THREADS = 1  # measured at 1, 4, 8, 24 threads: more threads do not help

ITERATIONS = 30_000
LOG_POINTS = 10
LANES = 32
COLLECT_STEPS = 4
UPDATES_PER_ITERATION = 4
BATCH = 128
REPLAY_CAPACITY = 100_000
WARMUP_ROWS = 2_048
HIDDEN = 128
LEARNING_RATE = 3e-4
TARGET_TAU = 0.005  # each update moves the target this fraction of the way to the online network
MAX_GRADIENT_NORM = 10.0
EPSILON_END = 0.05
DECAY_FRACTION = 0.2  # epsilon falls linearly over this fraction of the iterations

# The run passes at this share of the exact optimum's return on the held-out episodes (and beats
# the random and untrained policies by the standard margin). Rust: three seeds 0.955 to 0.971.
FLOOR = 0.85


class Transitions(NamedTuple):
    """Rows of `(observation, action, reward, final observation, terminated)`, all detached."""

    observations: Tensor  # [rows, O] float32
    actions: Tensor  # [rows, 1] int64
    rewards: Tensor  # [rows, 1] float32
    final_observations: Tensor  # [rows, O] float32: after the transition, before any reset
    terminated: Tensor  # [rows, 1] bool: the lane delivered (a time limit is not terminal)


class ReplayBuffer:
    """A ring of `capacity` rows per field (`rl/replay.rs`): rows `0..len` are always valid."""

    def __init__(self, capacity: int, observation_size: int) -> None:
        self.capacity, self.cursor, self.len = capacity, 0, 0
        self.tables = Transitions(
            torch.zeros(capacity, observation_size),
            torch.zeros(capacity, 1, dtype=torch.int64),
            torch.zeros(capacity, 1),
            torch.zeros(capacity, observation_size),
            torch.zeros(capacity, 1, dtype=torch.bool),
        )

    def push(self, chunk: Transitions) -> None:
        """Writes the chunk at the cursor, wrapping past the last row."""
        rows = chunk.observations.shape[0]
        first = min(rows, self.capacity - self.cursor)
        for table, field in zip(self.tables, chunk):
            table[self.cursor : self.cursor + first] = field[:first]
            table[: rows - first] = field[first:]  # the part that wrapped, if any

        self.cursor = (self.cursor + rows) % self.capacity
        self.len = min(self.len + rows, self.capacity)

    def sample(self, batch: int) -> Transitions:
        """`batch` rows drawn uniformly with replacement from the valid rows (a copy)."""
        indices = torch.randint(0, self.len, (batch,))
        return Transitions(*(table[indices] for table in self.tables))


def q_network(widths: list[int]) -> nn.Sequential:
    """ReLU MLP with normal weights of standard deviation `gain / sqrt(fan_in)` (hidden gain
    sqrt(2), output gain 1) and zero biases, the scale of `rl/network.rs::mlp`."""
    layers: list[nn.Module] = []
    for index, (fan_in, fan_out) in enumerate(zip(widths, widths[1:])):
        last = index == len(widths) - 2
        layer = nn.Linear(fan_in, fan_out)
        gain = 1.0 if last else 2.0**0.5
        nn.init.normal_(layer.weight, 0.0, gain / fan_in**0.5)
        nn.init.zeros_(layer.bias)
        layers += [layer] if last else [layer, nn.ReLU()]
    return nn.Sequential(*layers)


@torch.no_grad()
def greedy(network: nn.Module, observation: Tensor) -> Tensor:
    """The best action under the network: `[batch, 1]` int64, the first one wins a tie."""
    return network(observation).argmax(1, keepdim=True)


@torch.no_grad()
def epsilon_greedy(network: nn.Module, observation: Tensor, epsilon: float) -> Tensor:
    """Each lane takes a uniformly random action with probability `epsilon`, else the greedy one."""
    scores = network(observation)
    explore = torch.rand(observation.shape[0], 1) < epsilon
    random = torch.randint(0, scores.shape[1], (observation.shape[0], 1))
    return torch.where(explore, random, scores.argmax(1, keepdim=True))


@torch.no_grad()
def collect(environment: Environment, log: EpisodeLog, epsilon: float, network: nn.Module):
    """Steps the environment `COLLECT_STEPS` times and returns one chunk of `steps * lanes` rows
    (`rl/replay.rs::collect`). Every step also goes into `log`."""
    observation = environment.observation()
    steps = []
    for _ in range(COLLECT_STEPS):
        action = epsilon_greedy(network, observation, epsilon)
        step = environment.step(action)
        log.record(step)
        steps.append(
            Transitions(observation, action, step.reward, step.final_observation, step.terminated)
        )
        observation = step.next_observation
    return Transitions(*(torch.cat(rows) for rows in zip(*steps)))


def dqn_loss(
    network: nn.Module, target: nn.Module, batch: Transitions, discount: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The Huber loss of the value of the action each row took against its Double DQN target,
    the mean best online value and the mean target. `gather` picks the taken action's output, so
    only that output of each row receives gradient; the target is a constant."""
    scores = network(batch.observations)
    taken = scores.gather(1, batch.actions)
    best = scores.detach().max(1, keepdim=True).values

    # The online network picks the next action, the frozen one values it.
    with torch.no_grad():
        chosen = network(batch.final_observations).argmax(1, keepdim=True)
        next_value = target(batch.final_observations).gather(1, chosen)
        continuing = 1.0 - batch.terminated.to(torch.float32)  # only a delivery ends the bootstrap
        goal = batch.rewards + discount * continuing * next_value

    return F.huber_loss(taken, goal, delta=1.0), best.mean(), goal.mean()


def main() -> None:
    started = time.perf_counter()
    default = Path(tempfile.gettempdir()) / "train-station-examples" / "dqn" / "pytorch"
    parser = argparse.ArgumentParser(description="Double DQN on the find-and-deliver world")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--output", type=Path, default=default, help="directory for summary.txt")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    torch.manual_seed(arguments.seed)
    report = Report()

    # step 1: the task. DQN picks one of a few commands, so the actions are discrete. The
    # optimum is the best any policy can score on the same held-out episodes.
    config = replace(PRESETS[arguments.preset], actions=ActionMode.DISCRETE)
    world = make_world(config, WORLD_SEED)
    target_score = Target(world)
    features, commands = config.observation_size, config.action_count
    report.say(f"step 1: the task, preset {arguments.preset}")
    report.say(f"{features} observation features, {commands} commands")
    report.say(str(target_score))

    dice = Stream(RANDOM_POLICY_SEED)
    random = evaluate_against(
        world, target_score, lambda observation: random_actions(config, dice, len(observation))
    )

    # step 2: one network scores every command in a state. The target is a frozen copy of it.
    widths = [features, HIDDEN, HIDDEN, commands]
    online = q_network(widths)
    target = copy.deepcopy(online).requires_grad_(False)
    optimizer = torch.optim.AdamW(online.parameters(), lr=LEARNING_RATE, weight_decay=0.0)

    def policy(observation: Tensor) -> Tensor:
        return greedy(online, observation)

    untrained = evaluate_against(world, target_score, policy)
    parameter_count = sum(parameter.numel() for parameter in online.parameters())
    report.say(f"step 2: Q network {widths}, {parameter_count} parameters")

    # step 3: fill the replay with random experience (epsilon 1), one chunk per iteration.
    environment = Environment(world, LANES, arguments.seed * 8 + ROLE_ENVIRONMENT)
    log = EpisodeLog(LANES)
    replay = ReplayBuffer(REPLAY_CAPACITY, features)
    while replay.len < WARMUP_ROWS:
        replay.push(collect(environment, log, 1.0, online))
    report.say(f"step 3: {replay.len} transitions in the replay")

    # step 4: the Double DQN target and the loss on one sampled batch.
    loss, max_q, goal = dqn_loss(online, target, replay.sample(BATCH), config.discount)
    report.say("step 4: y = r + gamma (1 - terminated) Q_target(s', argmax Q_online(s'))")
    report.say(
        f"Huber loss {loss.item():.5f}, mean max Q {max_q.item():.4f}, "
        f"mean target {goal.item():.4f}"
    )

    # step 5: collect, update, nudge the target, and compare with the optimum at each log point.
    report.say(f"step 5: training, {ITERATIONS} iterations\n{CURVE_HEADER}")
    decay_iterations = DECAY_FRACTION * ITERATIONS
    every = ITERATIONS // LOG_POINTS
    health = torch.zeros(2)

    for iteration in range(1, ITERATIONS + 1):
        epsilon = 1.0 + (EPSILON_END - 1.0) * min(iteration / decay_iterations, 1.0)
        replay.push(collect(environment, log, epsilon, online))

        for _ in range(UPDATES_PER_ITERATION):
            loss, max_q, _ = dqn_loss(online, target, replay.sample(BATCH), config.discount)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), MAX_GRADIENT_NORM)
            optimizer.step()

            with torch.no_grad():  # target <- (1 - tau) target + tau online
                torch._foreach_mul_(list(target.parameters()), 1.0 - TARGET_TAU)
                torch._foreach_add_(
                    list(target.parameters()), list(online.parameters()), alpha=TARGET_TAU
                )
                health += torch.stack([loss.detach(), max_q])

        if iteration % every == 0:
            mean_loss, mean_max_q = (health / (every * UPDATES_PER_ITERATION)).tolist()
            health.zero_()
            held_out = evaluate_against(world, target_score, policy)
            report.say(
                f"{curve_row(iteration, held_out)} | epsilon {epsilon:.2f} "
                f"loss {mean_loss:.4f} max Q {mean_max_q:.3f}"
            )
            report.record_comparison(iteration, held_out)

    # step 6: the same held-out episodes for every policy, and the check that it learned.
    trained = evaluate_against(world, target_score, policy)
    report.say("step 6: held-out comparison with the optimum")
    for name, result in [("random", random), ("untrained", untrained), ("trained", trained)]:
        report.say(f"{name:9} {result}")
    ensure_near_optimum(trained, (random, untrained), FLOOR)

    report.say(f"learned: {trained.ratio:.3f} of the optimal return")
    report.say(host_line(started))
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
