"""PyTorch twin of the `td3` example: a delivery drone learns continuous thrust commands from the
delivery reward alone with TD3 (Fujimoto, van Hoof and Meger, 2018,
https://arxiv.org/abs/1802.09477): an actor, twin critics with the minimum of their target values,
target-policy smoothing, a delayed actor and Polyak targets, on a replay buffer. Every score is
also set against the best the world allows, and the run ends by checking that the trained actor
came near the optimum on held-out episodes.

Rust program: crates/train-station-examples/src/bin/reinforcement_learning/td3.rs
Guide:        docs/tutorials/reinforcement_learning/td3.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/reinforcement_learning/td3.py \
                [--preset tiny|small|volume] [--seed N] [--threads N] [--output DIR]
              (output default: <temp>/train-station-examples/td3/pytorch)

Same settings as the Rust program: 2x256 ReLU actor (tanh output, output layer 0.1x smaller),
two 2x256 ReLU critics, Adam 3e-4 (no weight decay, no clipping), tau 0.005, batch 256, discount
from the world, target noise 0.2 clipped at 0.5, policy delay 2, exploration noise 0.1, 16 lanes x
8 steps with 128 updates per iteration, 600 iterations, 5,120 uniform-random warm-up rows (the
first multiple of one 128-row chunk that reaches 5,000), replay capacity 200,000. Weights start
normal with standard deviation 1/sqrt(fan_in) (output layer of the actor 0.1/sqrt(fan_in)), zero
biases, as in `Linear::new` and `actor_network`.

Random numbers: the world, the held-out episodes, the optimum, the random baseline and the
warm-up commands come from `world.Stream`, so with `--seed 1` they equal the Rust program's. The
learner uses torch's generator, `torch.manual_seed(seed)`: initial weights, replay sampling,
exploration noise and target smoothing differ from the Rust program, so the numbers are close but
not equal. Threads: `torch.set_num_threads(THREADS)`, one thread, picked by timing the update
step (4.4 to 5.9, 146, 864 and 1768 ms at 1, 4, 8 and 24 threads on a host at load 45 to 50:
small matrices lose to oversubscription); Train Station uses its own pool over all cores by default.

Train Station vs PyTorch in this example:
  * Train Station keeps parameters in an explicit `Parameters` store, with a "frozen copy" for a
    target and a "frozen view" so the actor loss does not reach the critic; here the networks are
    `nn.Module`s, the target is `copy.deepcopy` with `requires_grad_(False)`, and
    `torch.autograd.grad(loss, actor.parameters())` computes only the actor's gradients.
  * Polyak averaging builds a new store (`blended`); here `torch._foreach_mul_/add_` update the
    targets in place under `no_grad`.
  * Tensors are deferred in Train Station (`eval()` after each update to bound the history);
    torch is eager and needs no `eval()`.
  * The replay buffer is a set of preallocated tables written by `set_index_` (which copies the
    table, so Train Station pushes a chunk per iteration); torch writes rows in place.
  * Train Station runs one AdamW per critic; Adam is per parameter, so one `torch.optim.Adam` over
    both critics' parameters is the same update.
"""

import argparse
import copy
import math
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from world import (
    CURVE_HEADER,
    EVALUATION_LANES,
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
    ensure,
    ensure_near_optimum,
    evaluate_against,
    host_line,
    make_world,
    random_actions,
)

HIDDEN, LANES, COLLECT_STEPS = 256, 16, 8
UPDATES_PER_ITERATION = LANES * COLLECT_STEPS
ITERATIONS, LOG_EVERY = 600, 60
BATCH, CAPACITY, WARMUP_ROWS = 256, 200_000, 5_000
LEARNING_RATE, TAU = 3e-4, 0.005
# The Rust floor is 0.8 (its three seeds reached 0.853, 0.870 and 0.873).
FLOOR = 0.8
EXPLORATION_NOISE, TARGET_NOISE, NOISE_CLIP = 0.1, 0.2, 0.5
POLICY_DELAY = 2  # the actor and the targets move once per this many critic updates
OUTPUT_SCALE = 0.1  # factor on the actor's output layer, so tanh starts in its linear range
THREADS = 1  # chosen from the update-step timing in the docstring


def mlp(widths: list[int], output_scale: float = 1.0) -> nn.Sequential:
    """ReLU network over `widths`: normal weights with standard deviation `gain / sqrt(fan_in)`
    (`output_scale` on the last layer), zero biases."""
    layers: list[nn.Module] = []
    for index, (fan_in, fan_out) in enumerate(zip(widths, widths[1:])):
        last = index == len(widths) - 2
        layer = nn.Linear(fan_in, fan_out)
        nn.init.normal_(layer.weight, 0.0, (output_scale if last else 1.0) / math.sqrt(fan_in))
        nn.init.zeros_(layer.bias)
        layers += [layer] if last else [layer, nn.ReLU()]
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """The command: the network output squashed into [-1, 1] on every axis."""

    def __init__(self, widths: list[int]) -> None:
        super().__init__()
        self.net = mlp(widths, OUTPUT_SCALE)

    def forward(self, observation: Tensor) -> Tensor:
        return torch.tanh(self.net(observation))


class TwinCritic(nn.Module):
    """Two independently initialized critics Q1, Q2 reading `cat([observation, action])`."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.q = nn.ModuleList([mlp([width, HIDDEN, HIDDEN, 1]) for _ in range(2)])

    def forward(self, observation: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        joined = torch.cat([observation, action], 1)
        return self.q[0](joined), self.q[1](joined)


class Transitions(NamedTuple):
    """Rows of (observation, action, reward, final observation, terminated)."""

    observations: Tensor
    actions: Tensor
    rewards: Tensor
    final_observations: Tensor
    terminated: Tensor


class Replay:
    """A finite replay buffer of preallocated tables, written in arrival order with wrap-around."""

    def __init__(self, capacity: int, observation_size: int, action_width: int) -> None:
        zeros = lambda width, dtype=torch.float32: torch.zeros(capacity, width, dtype=dtype)  # noqa: E731
        self.tables = Transitions(
            zeros(observation_size), zeros(action_width), zeros(1), zeros(observation_size),
            zeros(1, torch.bool),
        )  # fmt: skip
        self.capacity, self.cursor, self.len = capacity, 0, 0

    def push(self, chunk: Transitions) -> None:
        rows = chunk.rewards.shape[0]
        indices = (self.cursor + torch.arange(rows)) % self.capacity
        for table, field in zip(self.tables, chunk):
            table[indices] = field
        self.cursor, self.len = (
            (self.cursor + rows) % self.capacity,
            min(self.len + rows, self.capacity),
        )

    def sample(self, batch: int) -> Transitions:
        """`batch` rows drawn uniformly with replacement from the valid rows."""
        indices = torch.randint(0, self.len, (batch,))
        return Transitions(*(table[indices] for table in self.tables))


@torch.no_grad()
def collect(
    environment: Environment, log: EpisodeLog, steps: int, act: Callable[[Tensor], Tensor]
) -> Transitions:
    """Steps the environment `steps` times and returns one chunk of `steps * lanes` rows."""
    observation, rows = environment.observation(), []
    for _ in range(steps):
        action = act(observation)
        step = environment.step(action)
        log.record(step)
        rows.append((observation, action, step.reward, step.final_observation, step.terminated))
        observation = step.next_observation
    return Transitions(*(torch.cat(field) for field in zip(*rows)))


@torch.no_grad()
def noisy_command(actor: Actor, observation: Tensor) -> Tensor:
    """The command used while collecting: the actor's plus Gaussian noise, kept in bounds."""
    thrust = actor(observation)
    return (thrust + EXPLORATION_NOISE * torch.randn_like(thrust)).clamp(-1.0, 1.0)


@torch.no_grad()
def critic_target(
    actor_target: Actor, critic_target_: TwinCritic, batch: Transitions, discount: float
) -> Tensor:
    """The critics' goal `y = r + gamma (1 - terminated) min(Q1', Q2')(s', a')`, a constant, with
    `a'` the target actor's command plus clipped noise (target-policy smoothing)."""
    following = actor_target(batch.final_observations)
    noise = (TARGET_NOISE * torch.randn_like(following)).clamp(-NOISE_CLIP, NOISE_CLIP)
    smoothed = (following + noise).clamp(-1.0, 1.0)
    next_value = torch.minimum(*critic_target_(batch.final_observations, smoothed))
    continuing = 1.0 - batch.terminated.float()
    return batch.rewards + discount * continuing * next_value


def actor_gradients(
    actor: Actor, critic: TwinCritic, observations: Tensor
) -> tuple[Tensor, tuple[Tensor | None, ...]]:
    """The actor loss `-mean Q1(s, actor(s))` and its gradients for the actor's parameters only:
    the loss flows through the critic's layers, and no critic parameter gets a gradient."""
    loss = -critic(observations, actor(observations))[0].mean()
    return loss.detach(), torch.autograd.grad(loss, list(actor.parameters()), allow_unused=True)


@torch.no_grad()
def polyak(pairs: list[tuple[nn.Module, nn.Module]], tau: float) -> None:
    """`target <- tau online + (1 - tau) target` for every (target, online) pair."""
    target = [p for t, _ in pairs for p in t.parameters()]
    online = [p for _, o in pairs for p in o.parameters()]
    torch._foreach_mul_(target, 1.0 - tau)
    torch._foreach_add_(target, online, alpha=tau)


def main() -> None:
    started = time.perf_counter()
    default = Path(tempfile.gettempdir()) / "train-station-examples" / "td3" / "pytorch"
    parser = argparse.ArgumentParser(description="TD3 on the find-and-deliver world, in PyTorch")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small")
    parser.add_argument("--seed", type=int, default=1, help="run seed (the Rust program uses 1)")
    parser.add_argument("--threads", type=int, default=THREADS, help="torch CPU threads")
    parser.add_argument("--output", type=Path, default=default, help="directory for the report")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    torch.manual_seed(arguments.seed)
    report, stream = Report(), lambda role: arguments.seed * 8 + role

    # step 1: the task. TD3 outputs one real number per axis, so the actions are continuous.
    config = replace(PRESETS[arguments.preset], actions=ActionMode.CONTINUOUS)
    world = make_world(config, WORLD_SEED)
    optimum = Target(world)
    features, axes = config.observation_size, config.grid.dimensions
    report.say(f"step 1: the task, preset {arguments.preset}")
    report.say(f"{features} features, {axes} thrust axes, {EVALUATION_LANES} held-out episodes")
    report.say(str(optimum))

    dice = Stream(RANDOM_POLICY_SEED)
    random = evaluate_against(world, optimum, lambda obs: random_actions(config, dice, len(obs)))
    report.say(f"random policy: {random}")

    # step 2: an actor, two critics, and a slow-moving target copy of each of the three.
    widths = [features, HIDDEN, HIDDEN, axes]
    actor, critic = Actor(widths), TwinCritic(features + axes)
    actor_target, critic_targets = copy.deepcopy(actor), copy.deepcopy(critic)
    for target in (actor_target, critic_targets):
        target.requires_grad_(False)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE)

    untrained = evaluate_against(world, optimum, actor)
    count = lambda module: sum(p.numel() for p in module.parameters())  # noqa: E731
    report.say(f"step 2: actor {widths}, {count(actor)} parameters")
    report.say(f"two critics, {count(critic.q[0])} parameters each")
    report.say(f"untrained actor: {untrained}")

    # step 3: fill the replay with uniformly random commands, one chunk per iteration. Then the
    # actor takes over, with noise added so it keeps trying commands it would not choose.
    environment, log = Environment(world, LANES, stream(5)), EpisodeLog(LANES)
    replay, noise = Replay(CAPACITY, features, axes), Stream(stream(3))
    while replay.len < WARMUP_ROWS:
        random_command = lambda obs: random_actions(config, noise, len(obs))  # noqa: E731
        replay.push(collect(environment, log, COLLECT_STEPS, random_command))
    episodes, delivery, mean_return = log.drain()
    report.say(f"step 3: {replay.len} random rows in the replay")
    report.say(
        f"random collection: EpisodeSummary {{ episodes: {episodes:.3f}, delivery_rate: "
        f"{delivery:.3f}, mean_return: {mean_return:.3f} }}"
    )

    # step 4: the critics' goal and its two guards: target-policy smoothing (noise on the target
    # actor's command) and clipped double-Q (the smaller of two target critics).
    batch, discount = replay.sample(BATCH), config.discount
    goal = critic_target(actor_target, critic_targets, batch, discount)
    with torch.no_grad():
        first, second = critic(batch.observations, batch.actions)
        loss = F.mse_loss(first, goal) + F.mse_loss(second, goal)
    report.say("step 4: y = r + gamma min Q'(s', a')")
    report.say(f"mean Q1 {first.mean():.4f}, Q2 {second.mean():.4f}, y {goal.mean():.4f}")
    report.say(f"critic loss {loss:.5f}")

    # step 5: the actor climbs the critic's value, but only every second critic update (a critic
    # that is still moving gives a poor slope), and the targets then follow by Polyak averaging.
    loss, gradients = actor_gradients(actor, critic, batch.observations)
    ensure(all(g is not None for g in gradients), "the actor loss reaches every actor parameter")
    ensure(all(p.grad is None for p in critic.parameters()), "no critic parameter gets a gradient")
    report.say(f"step 5: actor loss -mean Q1(s, pi(s)) {loss:.4f}")
    report.say(f"{len(gradients)} actor tensors get gradients, no critic")

    # step 6: collect, update the critics, and every POLICY_DELAY updates the actor and targets.
    report.say(f"step 6: training, {ITERATIONS} iterations")
    report.say(CURVE_HEADER)
    updates, critic_sum, actor_sum = 0, torch.zeros(()), torch.zeros(())
    for iteration in range(1, ITERATIONS + 1):
        replay.push(collect(environment, log, COLLECT_STEPS, lambda obs: noisy_command(actor, obs)))

        for _ in range(UPDATES_PER_ITERATION):
            batch = replay.sample(BATCH)
            goal = critic_target(actor_target, critic_targets, batch, discount)
            first, second = critic(batch.observations, batch.actions)
            loss = F.mse_loss(first, goal) + F.mse_loss(second, goal)
            critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            critic_optimizer.step()
            critic_sum += loss.detach()
            updates += 1

            if updates % POLICY_DELAY == 0:
                loss, gradients = actor_gradients(actor, critic, batch.observations)
                for parameter, gradient in zip(actor.parameters(), gradients):
                    parameter.grad = gradient
                actor_optimizer.step()
                polyak([(actor_target, actor), (critic_targets, critic)], TAU)
                actor_sum += loss

        if iteration % LOG_EVERY == 0:
            total = LOG_EVERY * UPDATES_PER_ITERATION
            q_loss, pi_loss = critic_sum.item() / total, actor_sum.item() / (total / POLICY_DELAY)
            critic_sum, actor_sum = torch.zeros(()), torch.zeros(())
            held_out = evaluate_against(world, optimum, actor)
            probe = replay.sample(BATCH)
            with torch.no_grad():
                mean_q = critic(probe.observations, probe.actions)[0].mean().item()
            report.say(curve_row(updates, held_out))
            report.say(
                f"         critic loss {q_loss:.4f}, mean Q {mean_q:.3f}, actor loss {pi_loss:.3f}"
            )
            report.record_comparison(updates, held_out)
            for series, value in (
                ("critic_loss", q_loss),
                ("mean_q", mean_q),
                ("actor_loss", pi_loss),
            ):
                report.metric(series, updates, value)

    # step 7: the same held-out episodes for every policy, each against the optimum.
    trained = evaluate_against(world, optimum, actor)
    report.say("step 7: held-out evaluation against the optimum")
    report.say(f"random    {random}")
    report.say(f"untrained {untrained}")
    report.say(f"trained   {trained}")
    report.say(f"{host_line(started)}, {arguments.threads} threads")
    report.say("artifacts: summary.txt, metrics.csv")
    report.finish(arguments.output)
    ensure_near_optimum(trained, (random, untrained), FLOOR)


if __name__ == "__main__":
    main()
