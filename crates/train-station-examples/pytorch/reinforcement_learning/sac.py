"""PyTorch twin of the `sac` example: a drone learns continuous thrusts with Soft Actor-Critic.

The drone picks up a load and brings it to the depot across open ground, wind and walls, steering
with a continuous thrust on each axis through a noisy sensor. Soft Actor-Critic (Haarnoja et al.,
2018, https://arxiv.org/abs/1812.05905) learns the thrusts from the delivery reward alone: a
tanh-squashed Gaussian policy that stays as random as the task allows, two critics that score its
commands, and a temperature that is learned, not tuned, to hold that randomness at a target. The
run ends by checking the trained policy against the environment's optimum on held-out episodes.

Rust program: crates/train-station-examples/src/bin/reinforcement_learning/sac.rs
Guide:        docs/tutorials/reinforcement_learning/sac.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/reinforcement_learning/sac.py \
                [--preset small|volume|tiny] [--seed N] [--threads N] [--output DIR]
              (output default: <temp>/train-station-examples/sac/pytorch)

Same settings as the Rust program: actor [features, 256, 256, 2 * axes] and two critics
[features + axes, 256, 256, 1] (ReLU, normal weights of std gain / sqrt(fan_in), zero biases, the
actor's output layer 0.1 times smaller), Adam at 3e-4 without weight decay, tau 0.005, batch 256,
one update per collected row (32 lanes x 4 steps = 128 updates per iteration), 600 iterations,
5,120 warm-up rows of uniform thrusts, initial alpha 0.2, target entropy -dim(action), log std
`-5 + 3.5 (tanh(raw) + 1)`, no bootstrap (entropy included) through a delivery, and the update
order critics, actor, temperature, Polyak averaging. No gradient clipping.

Random numbers: the world, the held-out episodes, the lanes' starts and the warm-up thrusts come
from `world.Stream`, which is bit-exact with the Rust generator. The learner (initial weights,
replay sampling, the actor's draws) uses `torch.manual_seed(seed)`, default 1, so its numbers
differ from the Rust run in the digits while every deterministic value (shapes, parameter counts,
the budget, the held-out episodes, the optimum) is identical. Threads: `torch.set_num_threads`
is fixed at THREADS (chosen from a measurement of the update step at 1, 4, 8 and 24 threads on
this host); Train Station uses its own thread pool over all cores by default.

Train Station vs PyTorch in this example:
  * Networks are `nn.Module`s that own their parameters; Train Station keeps explicit
    `Parameters` stores and passes them to `forward`, and freezes the critics for the actor's
    update with `frozen_view`. Here the actor's gradients come from `torch.autograd.grad(loss,
    actor.parameters())`, which leaves the critics' `.grad` untouched.
  * Both critics share one `Adam` (it is per-element, so this equals one optimizer per critic);
    `loss.backward()` + `optimizer.step()` replaces `backward` + `critic.step`.
  * Target critics are `copy.deepcopy`s with `requires_grad_(False)`, and Polyak averaging is two
    `torch._foreach_*` calls under `no_grad` (Train Station builds a new blended store).
  * Execution is eager: Train Station calls `eval()` after each update to cut its deferred
    history, torch needs nothing.
  * The squashed-Gaussian log-probability is written out (as in `src/rl/heads.rs`), in the stable
    form `2 (ln 2 - u - softplus(-2u))`; one assert checks it against `torch.distributions`.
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
    PRESETS,
    RANDOM_POLICY_SEED,
    WORLD_SEED,
    ActionMode,
    Comparison,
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

# The run seed: every random stream is `seed * 8 + role` (roles as in sac.rs).
ROLE_EXPLORATION, ROLE_ENVIRONMENT = 3, 5
THREADS = 8

ITERATIONS = 600
LOG_POINTS = 10
LANES = 32
COLLECT_STEPS = 4
UPDATES_PER_ITERATION = LANES * COLLECT_STEPS
BATCH = 256
REPLAY_CAPACITY = 100_000
WARMUP_ROWS = 5_000  # rows of uniformly random thrusts before the first update
HIDDEN = 256
LEARNING_RATE = 3e-4
TAU = 0.005  # each update moves a target critic this fraction of the way to its online critic
INITIAL_ALPHA = 0.2
OUTPUT_SCALE = 0.1  # the actor's output layer starts this much smaller (src/rl/critic.rs)
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
HALF_LOG_TWO_PI = 0.5 * math.log(2 * math.pi)
# The Rust floor (sac.rs) is 0.75 of the optimum's bound; three seeds reached 0.859 to 0.864.
FLOOR = 0.75


def mlp(widths: list[int], output_gain: float = 1.0) -> nn.Sequential:
    """ReLU network; each weight is normal with std gain / sqrt(fan_in), biases are zero."""
    layers: list[nn.Module] = []
    for index, (fan_in, fan_out) in enumerate(zip(widths, widths[1:])):
        linear = nn.Linear(fan_in, fan_out)
        gain = output_gain if index == len(widths) - 2 else 1.0
        nn.init.normal_(linear.weight, std=gain / math.sqrt(fan_in))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def squashed_log_prob(pre_tanh: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    """Log density `[B, 1]` of `a = tanh(u)` for `u ~ N(mean, exp(log_std)^2)`: the Gaussian
    density of `u` minus `sum_d ln(1 - tanh(u_d)^2)`, in a form finite for any |u|."""
    z = (pre_tanh - mean) / log_std.exp()
    density = (-0.5 * z.square() - log_std - HALF_LOG_TWO_PI).sum(1, keepdim=True)
    softplus = torch.logaddexp(-2.0 * pre_tanh, torch.zeros_like(pre_tanh))
    slope = 2.0 * (math.log(2.0) - pre_tanh - softplus)
    return density - slope.sum(1, keepdim=True)


class SoftActor(nn.Module):
    """Outputs the mean and a smoothly bounded log std of a Gaussian per axis; acts with tanh."""

    def __init__(self, features: int, hidden: int, axes: int) -> None:
        super().__init__()
        self.network = mlp([features, hidden, hidden, 2 * axes], OUTPUT_SCALE)

    def distribution(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        mean, raw = self.network(observations).chunk(2, dim=1)
        return mean, LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (torch.tanh(raw) + 1.0)

    def sample(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """A reparameterized `(action, log_prob)`; gradients reach the actor through both."""
        mean, log_std = self.distribution(observations)
        pre_tanh = mean + log_std.exp() * torch.randn_like(mean)
        return torch.tanh(pre_tanh), squashed_log_prob(pre_tanh, mean, log_std)

    @torch.no_grad()
    def act(self, observations: Tensor) -> Tensor:
        return self.sample(observations)[0]

    @torch.no_grad()
    def mode(self, observations: Tensor) -> Tensor:
        """The deterministic evaluation action `tanh(mean)`."""
        return torch.tanh(self.distribution(observations)[0])


class TwinCritic(nn.Module):
    """Two critics Q1, Q2 of `concatenate([observation, action])` and their target copies."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.online = nn.ModuleList([mlp([width, hidden, hidden, 1]) for _ in range(2)])
        self.target = copy.deepcopy(self.online).requires_grad_(False)

    def values(self, observations: Tensor, actions: Tensor) -> list[Tensor]:
        joined = torch.cat([observations, actions], 1)
        return [critic(joined) for critic in self.online]

    @torch.no_grad()
    def target_minimum(self, observations: Tensor, actions: Tensor) -> Tensor:
        joined = torch.cat([observations, actions], 1)
        return torch.minimum(self.target[0](joined), self.target[1](joined))

    def loss(self, observations: Tensor, actions: Tensor, goal: Tensor) -> Tensor:
        return sum(F.mse_loss(q, goal) for q in self.values(observations, actions))

    @torch.no_grad()
    def soft_update(self, tau: float) -> None:
        """Polyak averaging: `target <- tau * online + (1 - tau) * target`."""
        target, online = list(self.target.parameters()), list(self.online.parameters())
        torch._foreach_mul_(target, 1.0 - tau)
        torch._foreach_add_(target, online, alpha=tau)


class Temperature:
    """`alpha = exp(log_alpha)`, trained so the policy's entropy settles at `-axes`."""

    def __init__(self, initial: float, axes: int, learning_rate: float) -> None:
        self.log_alpha = torch.full((1,), math.log(initial), requires_grad=True)
        self.optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        self.target_entropy = -float(axes)

    def alpha(self) -> Tensor:
        """`alpha` as a constant `[1]` tensor for every other loss."""
        return self.log_alpha.detach().exp()

    def step(self, log_prob: Tensor) -> None:
        """Descent on `-mean(log_alpha * (log_prob + target))`: entropy above the target lowers
        alpha, entropy below it raises alpha."""
        loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class Transitions(NamedTuple):
    """Rows of `(observation, action, reward, final observation, terminated)`."""

    observations: Tensor
    actions: Tensor
    rewards: Tensor
    final_observations: Tensor
    terminated: Tensor


class ReplayBuffer:
    """Finite replay held in tensors; rows `0..len` are valid, writes wrap at the capacity."""

    def __init__(self, capacity: int, chunk: Transitions) -> None:
        self.capacity, self.cursor, self.len = capacity, 0, 0
        self.tables = Transitions(
            *(torch.zeros(capacity, *f.shape[1:], dtype=f.dtype) for f in chunk)
        )

    def push(self, chunk: Transitions) -> None:
        rows = (self.cursor + torch.arange(chunk.observations.shape[0])) % self.capacity
        for table, field in zip(self.tables, chunk):
            table[rows] = field
        self.cursor = (self.cursor + len(rows)) % self.capacity
        self.len = min(self.len + len(rows), self.capacity)

    def sample(self, batch: int) -> Transitions:
        """`batch` rows drawn uniformly with replacement from the valid rows."""
        indices = torch.randint(0, self.len, (batch,))
        return Transitions(*(table[indices] for table in self.tables))


@torch.no_grad()
def collect(
    environment: Environment,
    log: EpisodeLog,
    steps: int,
    act: Callable[[Tensor], Tensor],
) -> Transitions:
    """Steps the environment `steps` times and returns one chunk of `steps * lanes` rows."""
    observation, rows = environment.observation(), []
    for _ in range(steps):
        action = act(observation)
        step = environment.step(action)
        log.record(step)
        rows.append(
            Transitions(observation, action, step.reward, step.final_observation, step.terminated)
        )
        observation = step.next_observation
    return Transitions(*(torch.cat(fields) for fields in zip(*rows)))


@torch.no_grad()
def soft_target(
    actor: SoftActor, critic: TwinCritic, batch: Transitions, alpha: Tensor, discount: float
) -> Tensor:
    """`y = r + gamma (1 - terminated) (min Q'(s', a') - alpha log pi(a'|s'))`, a constant, with
    `a'` drawn from the current actor. A delivery bootstraps nothing, entropy included."""
    next_action, log_prob = actor.sample(batch.final_observations)
    value = critic.target_minimum(batch.final_observations, next_action)
    soft_value = value - alpha * log_prob
    return batch.rewards + discount * (1.0 - batch.terminated.float()) * soft_value


def actor_update(
    actor: SoftActor, critic: TwinCritic, observations: Tensor, alpha: Tensor
) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
    """`(loss, log_prob, gradients)` of `mean(alpha log pi(a|s) - min(Q1, Q2)(s, a))` for a fresh
    draw: the loss flows through the critics' layers to the action and from it to the actor, and
    only the actor's parameters get gradients. `alpha` is a constant."""
    action, log_prob = actor.sample(observations)
    q1, q2 = critic.values(observations, action)
    loss = (alpha * log_prob - torch.minimum(q1, q2)).mean()
    gradients = torch.autograd.grad(loss, list(actor.parameters()))
    return loss.detach(), log_prob.detach(), gradients


def check_log_prob() -> None:
    """One-time check of the explicit log-probability against `torch.distributions`."""
    mean, log_std = torch.randn(64, 3), torch.rand(64, 3) * 2.0 - 1.5
    pre_tanh = mean + log_std.exp() * torch.randn(64, 3)
    normal = torch.distributions.Normal(mean, log_std.exp())
    squashed = torch.distributions.TransformedDistribution(
        normal, [torch.distributions.TanhTransform(cache_size=1)]
    )
    action = torch.tanh(pre_tanh)
    expected = squashed.log_prob(action).sum(1, keepdim=True)
    ensure(
        bool(torch.allclose(squashed_log_prob(pre_tanh, mean, log_std), expected, atol=1e-3)),
        "the squashed log-probability matches torch.distributions",
    )


def main() -> None:
    started = time.perf_counter()
    default = Path(tempfile.gettempdir()) / "train-station-examples" / "sac" / "pytorch"
    parser = argparse.ArgumentParser(
        description="Soft Actor-Critic on the delivery world, in PyTorch"
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="small")
    parser.add_argument("--seed", type=int, default=1, help="learner and run seed")
    parser.add_argument("--threads", type=int, default=THREADS, help="torch intra-op threads")
    parser.add_argument("--output", type=Path, default=default, help="directory for summary.txt")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    torch.manual_seed(arguments.seed)
    check_log_prob()
    report = Report()
    say = report.say

    # step 1: the task. SAC outputs one real number per axis, so the actions are continuous.
    config = replace(PRESETS[arguments.preset], actions=ActionMode.CONTINUOUS)
    world = make_world(config, WORLD_SEED)
    features, axes = config.observation_size, config.action_width
    say(f"step 1: the task, preset {arguments.preset}")
    say(f"{features} observation features, {axes} thrust axes")

    target = Target(world)
    say(str(target))
    dice = Stream(RANDOM_POLICY_SEED)

    def random_policy(observation: Tensor) -> Tensor:
        return random_actions(config, dice, observation.shape[0])

    random = evaluate_against(world, target, random_policy)
    say(f"random policy:  {random}")

    # step 2: a policy that outputs a Gaussian per axis (squashed by tanh into the thrust
    # range), two critics with slow target copies, and the temperature alpha = exp(log_alpha).
    actor, critic = SoftActor(features, HIDDEN, axes), TwinCritic(features + axes, HIDDEN)
    temperature = Temperature(INITIAL_ALPHA, axes, LEARNING_RATE)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE)
    critic_optimizer = torch.optim.Adam(critic.online.parameters(), lr=LEARNING_RATE)

    def mode() -> Comparison:
        return evaluate_against(world, target, actor.mode)

    untrained = mode()

    def count(module: nn.Module) -> int:
        return sum(parameter.numel() for parameter in module.parameters())

    say(f"step 2: actor [{features}, {HIDDEN}, {HIDDEN}, {2 * axes}]")
    say(
        f"{count(actor)} actor parameters, two critics of {count(critic.online[0])} parameters each"
    )
    say(f"alpha {INITIAL_ALPHA:g}, target entropy {temperature.target_entropy:g}")
    say(f"untrained actor: {untrained}")

    # step 3: fill the replay with random thrusts, one chunk per iteration. Then the actor takes
    # over and acts with draws from its own distribution, which is where its exploration comes from.
    seed = arguments.seed
    environment = Environment(world, LANES, seed * 8 + ROLE_ENVIRONMENT)
    log, exploration = EpisodeLog(LANES), Stream(seed * 8 + ROLE_EXPLORATION)

    def uniform(observation: Tensor) -> Tensor:
        return random_actions(config, exploration, observation.shape[0])

    chunk = collect(environment, log, COLLECT_STEPS, uniform)
    replay = ReplayBuffer(REPLAY_CAPACITY, chunk)
    replay.push(chunk)
    while replay.len < WARMUP_ROWS:
        replay.push(collect(environment, log, COLLECT_STEPS, uniform))
    say(f"step 3: {replay.len} random rows in the replay")

    # step 4: the soft Bellman target. The next thrust is a draw from the current policy, and the
    # critics' value of it is lowered by alpha times its log probability, a bonus for randomness.
    # The minimum of the two target critics counters over-estimation. A delivery bootstraps nothing.
    batch, alpha = replay.sample(BATCH), temperature.alpha()
    goal = soft_target(actor, critic, batch, alpha, config.discount)
    with torch.no_grad():
        loss = critic.loss(batch.observations, batch.actions, goal).item()
        q1 = critic.values(batch.observations, batch.actions)[0].mean().item()
    say("step 4: y = r + gamma (1 - terminated) (min Q'(s', a') - alpha log pi(a'|s'))")
    say(f"mean Q1 {q1:.4f}, y {goal.mean().item():.4f}, critic loss {loss:.5f}")

    # step 5: the actor climbs `min Q - alpha log pi` through the frozen critics by the
    # reparameterization trick, and alpha moves toward whatever holds the entropy at its target.
    actor_loss, log_prob, gradients = actor_update(actor, critic, batch.observations, alpha)
    ensure(len(gradients) > 0, "the actor loss reaches every actor parameter")
    say(f"step 5: actor loss {actor_loss.item():.4f}")
    say(
        f"{len(gradients)} actor tensors get gradients, no critic; entropy "
        f"{-log_prob.mean().item():.3f} against target {temperature.target_entropy:g}"
    )

    # step 6: collect, then one update per collected row: critics, actor, temperature, targets.
    say(f"step 6: training, {ITERATIONS} iterations")
    say(CURVE_HEADER)
    health = torch.zeros(2)
    for iteration in range(1, ITERATIONS + 1):
        replay.push(collect(environment, log, COLLECT_STEPS, actor.act))

        for _ in range(UPDATES_PER_ITERATION):
            batch, alpha = replay.sample(BATCH), temperature.alpha()
            goal = soft_target(actor, critic, batch, alpha, config.discount)
            loss = critic.loss(batch.observations, batch.actions, goal)
            critic_optimizer.zero_grad()
            loss.backward()
            critic_optimizer.step()

            _, log_prob, gradients = actor_update(actor, critic, batch.observations, alpha)
            for parameter, gradient in zip(actor.parameters(), gradients):
                parameter.grad = gradient
            actor_optimizer.step()
            temperature.step(log_prob)
            critic.soft_update(TAU)

            health += torch.stack([loss.detach(), -log_prob.mean()])

        if iteration % (ITERATIONS // LOG_POINTS) == 0:
            updates = (ITERATIONS // LOG_POINTS) * UPDATES_PER_ITERATION
            mean_loss, entropy = (health / updates).tolist()
            health = torch.zeros(2)
            probe = replay.sample(BATCH)
            with torch.no_grad():
                mean_q = critic.values(probe.observations, probe.actions)[0].mean().item()
            alpha_now, held_out = temperature.alpha().item(), mode()

            step = iteration * UPDATES_PER_ITERATION
            say(curve_row(step, held_out))
            say(
                f"         critic loss {mean_loss:.4f}, mean Q {mean_q:.3f}, alpha {alpha_now:.4f}, "
                f"entropy {entropy:.3f}, training delivery {log.drain()[1]:.3f}"
            )
            report.record_comparison(step, held_out)
            for series, value in [
                ("critic_loss", mean_loss),
                ("mean_q", mean_q),
                ("alpha", alpha_now),
                ("entropy", entropy),
            ]:
                report.metric(series, step, value)

    # step 7: the same held-out episodes for every policy, and the check against the optimum.
    trained = mode()
    say("step 7: held-out evaluation")
    say(f"random    {random}")
    say(f"untrained {untrained}")
    say(f"trained   {trained}")
    say(f"{host_line(started)}, {arguments.threads} threads")
    say("artifacts: summary.txt, metrics.csv")
    report.finish(arguments.output)
    ensure_near_optimum(trained, (random, untrained), FLOOR)


if __name__ == "__main__":
    main()
