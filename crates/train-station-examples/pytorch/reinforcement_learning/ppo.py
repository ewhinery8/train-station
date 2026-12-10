"""PyTorch twin of the `ppo` example: proximal policy optimization with GAE on the delivery task.

A delivery agent learns from its own recent experience and needs no replay memory. PPO (Schulman
et al., 2017) collects a rollout from 128 lanes, scores every action with generalized advantage
estimation (GAE, Schulman et al., 2016) and improves the policy with several clipped passes over
the rollout before throwing it away. `--actions discrete|continuous` picks a categorical or a
Gaussian policy; `--lambda` sets GAE's smoothing. The run ends in a check that the trained policy
reaches a share of the optimum.

Rust program: crates/train-station-examples/src/bin/reinforcement_learning/ppo.rs
Guide:        docs/tutorials/reinforcement_learning/ppo.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/reinforcement_learning/ppo.py \
                [--actions discrete|continuous] [--preset tiny|small|volume] [--lambda 0.95] \
                [--seed 1] [--output DIR]
              (output default: <temp>/train-station-examples/ppo/pytorch)

Settings equal the Rust program's: 128 lanes x 128 steps, 8 epochs of 2048-row minibatches, Adam
(lr 3e-4 annealed linearly to 0, eps 1e-5), clip 0.2, value weight 0.5, entropy bonus 0.01
(discrete) or 0 (continuous), one global gradient-norm clip of 0.5 over both networks, early stop
at KL 0.02, per-minibatch advantage normalization, 150 / 300 updates, two 128-unit tanh MLPs,
init gains sqrt(2) / 0.01 (policy head) / 1 (value head). The world and the 128 held-out episodes
are bit-exact with Rust (`world.py`); the learner's random numbers (weights, actions, shuffles)
come from `torch.manual_seed(--seed)`, so curves differ from the Rust run in the digits.
Compute is CPU with `torch.set_num_threads(THREADS)`; Train Station uses its own pool of all cores.

Train Station vs PyTorch in this example:
  * Networks are `nn.Sequential` modules that own their parameters; Train Station keeps explicit
    `Parameters` stores and a `Feedforward` that reads them. Scaled-normal init is `nn.init.normal_`.
  * `torch.distributions.Categorical` / `Normal` replace `heads::*`: same maths (log-softmax
    gather, Gaussian log density summed over axes, the same entropies). The Rust Gumbel-max draw
    is `Categorical.sample`.
  * `loss.backward()` + `clip_grad_norm_` + `Adam.step()` + `zero_grad` replace `step_networks`;
    changing the learning rate is writing `param_group["lr"]`, which keeps Adam's moments.
  * GAE is the same explicit reverse loop (a plain function of the rollout under `no_grad`).
  * No `eval()` calls: torch is eager, so a rollout never builds a deferred history.
"""

import argparse
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Normal
from world import (
    CURVE_HEADER,
    PRESETS,
    RANDOM_POLICY_SEED,
    WORLD_SEED,
    ActionMode,
    Config,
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

HIDDEN = 128
LANES = 128  # 128 lanes of 128 steps make 16384 samples, trained in 8 minibatches per epoch
STEPS = 128
EPOCHS = 8
MINIBATCH = 2048
LEARNING_RATE = 3e-4
CLIP = 0.2
VALUE_WEIGHT = 0.5
MAX_GRADIENT_NORM = 0.5
TARGET_KL = (
    0.02  # a safety stop: the epochs of an update end early once the policy drifted this far
)
LOG_STD_RANGE = (-2.0, 0.5)
ADVANTAGE_EPSILON = 1e-8
THREADS = 4  # chosen by timing the update step at 1, 4, 8 and 24 threads (see the report)


def mlp(widths: list[int], gains: tuple[float, float]) -> nn.Sequential:
    """tanh MLP with normal weights of std `gain / sqrt(fan_in)` (hidden gain, then output gain)
    and zero biases: the scale an orthogonal init with those gains has (`network::mlp`)."""
    layers: list[nn.Module] = []
    for index, (fan_in, fan_out) in enumerate(zip(widths, widths[1:])):
        linear = nn.Linear(fan_in, fan_out)
        gain = gains[1] if index == len(widths) - 2 else gains[0]
        nn.init.normal_(linear.weight, std=gain / fan_in**0.5)
        nn.init.zeros_(linear.bias)
        layers += [linear] if index == len(widths) - 2 else [linear, nn.Tanh()]
    return nn.Sequential(*layers)


class Agent:
    """An actor, a critic and one Adam each. The actor's output is the logits of the discrete
    commands, or the mean of the continuous command, whose log standard deviation is one trainable
    number per axis, clamped to `LOG_STD_RANGE`."""

    def __init__(self, config: Config) -> None:
        width, discrete = config.observation_size, config.actions is ActionMode.DISCRETE
        outputs = config.action_count if discrete else config.action_width
        self.actor = mlp([width, HIDDEN, HIDDEN, outputs], (2**0.5, 0.01))
        self.critic = mlp([width, HIDDEN, HIDDEN, 1], (2**0.5, 1.0))
        self.log_std = None if discrete else nn.Parameter(torch.zeros(outputs))
        actor_parameters = list(self.actor.parameters()) + ([] if discrete else [self.log_std])
        self.optimizers = [
            torch.optim.Adam(params, lr=LEARNING_RATE, eps=1e-5)
            for params in (actor_parameters, list(self.critic.parameters()))
        ]
        self.parameters = actor_parameters + list(self.critic.parameters())
        self.entropy_weight = 0.01 if discrete else 0.0  # a categorical policy keeps exploring

    def value(self, observations: Tensor) -> Tensor:
        return self.critic(observations)

    def policy(self, observations: Tensor) -> Categorical | Normal:
        """The action distribution: Categorical over logits, or a diagonal Gaussian."""
        output = self.actor(observations)
        if self.log_std is None:
            return Categorical(logits=output)
        return Normal(output, self.log_std.clamp(*LOG_STD_RANGE).exp())

    def act(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """`(action, log_prob)`. A continuous sample stays unclamped: the environment clamps it
        and the stored density stays that of the draw."""
        distribution = self.policy(observations)
        action = distribution.sample()
        if isinstance(distribution, Categorical):
            action = action.reshape(-1, 1)
        return action, log_prob(distribution, action)

    def judge(self, observations: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        """`(log_prob [B, 1], entropy)` of `actions` under the current policy."""
        distribution = self.policy(observations)
        entropy = distribution.entropy()
        entropy = entropy.mean() if isinstance(distribution, Categorical) else entropy.sum()
        return log_prob(distribution, actions), entropy

    @torch.no_grad()
    def greedy(self, observations: Tensor) -> Tensor:
        """The held-out evaluation's action: the most likely command, or the mean."""
        output = self.actor(observations)
        return output.argmax(1, keepdim=True) if self.log_std is None else output


def log_prob(distribution: Categorical | Normal, action: Tensor) -> Tensor:
    """`[B, 1]` log probability: the index's, or the Gaussian's summed over the action axes."""
    if isinstance(distribution, Categorical):
        return distribution.log_prob(action.reshape(-1)).reshape(-1, 1)
    return distribution.log_prob(action).sum(1, keepdim=True)


@torch.no_grad()
def collect(agent: Agent, environment: Environment, log: EpisodeLog) -> dict[str, Tensor]:
    """Steps `environment` for `STEPS` steps under `no_grad`. Every tensor is `[STEPS * LANES, k]`,
    step-major: row `t * LANES + e` is lane `e` at step `t`."""
    columns: dict[str, list[Tensor]] = {
        name: []
        for name in "observations actions rewards log_probs values finals terminated truncated".split()
    }
    observation = environment.observation()
    for _ in range(STEPS):
        action, logp = agent.act(observation)
        step = environment.step(action)
        log.record(step)
        kept = (observation, action, step.reward, logp, agent.value(observation))
        for name, tensor in zip(columns, kept + (step.final_observation,), strict=False):
            columns[name].append(tensor)
        columns["terminated"].append(step.terminated)
        columns["truncated"].append(step.truncated)
        observation = step.next_observation
    rollout = {name: torch.cat(column) for name, column in columns.items()}
    rollout["final_values"] = agent.value(rollout.pop("finals"))
    return rollout


@torch.no_grad()
def generalized_advantage(
    rollout: dict[str, Tensor], discount: float, smoothing: float
) -> tuple[Tensor, Tensor]:
    """GAE in a reverse loop over the steps. With `ended = terminated or truncated`:

    `delta_t = r_t + discount (1 - terminated_t) V(final_t) - V_t` and
    `A_t = delta_t + discount smoothing (1 - ended_t) A_{t+1}`; returns are `A + V`.

    A delivery bootstraps nothing; a time limit bootstraps the value of the final pre-reset
    observation; both boundaries stop the recursion, so no advantage reads the next episode."""
    carried, collected = torch.zeros(LANES, 1), []
    for step in reversed(range(STEPS)):
        at = lambda name: rollout[name][step * LANES : (step + 1) * LANES]  # noqa: E731
        terminated, truncated = at("terminated"), at("truncated")
        ended = (terminated | truncated).float()
        bootstrap = at("final_values") * (1.0 - terminated.float()) * discount
        delta = at("rewards") + bootstrap - at("values")
        carried = delta + carried * (1.0 - ended) * (discount * smoothing)
        collected.append(carried)
    advantages = torch.cat(collected[::-1])
    return advantages, advantages + rollout["values"]


def normalize(advantages: Tensor) -> Tensor:
    """`(a - mean(a)) / (std(a) + eps)` with the population standard deviation."""
    centered = advantages - advantages.mean()
    return centered / (centered.square().mean().sqrt() + ADVANTAGE_EPSILON)


def update(agent: Agent, rollout: dict[str, Tensor], found: tuple[Tensor, Tensor]) -> str:
    """One PPO update: up to `EPOCHS` passes over shuffled minibatches of `rollout`, scored by
    the GAE `found`; returns the health statistics averaged over the passes."""
    advantages, returns = found
    totals, passes = torch.zeros(5), 0
    residual = (returns - rollout["values"]).var()
    explained = 1.0 - residual / (returns.var() + ADVANTAGE_EPSILON)

    for _ in range(EPOCHS):
        epoch = torch.zeros(5)
        for chosen in torch.randperm(STEPS * LANES).split(MINIBATCH)[: STEPS * LANES // MINIBATCH]:
            pick = lambda name: rollout[name][chosen]  # noqa: E731
            observations, advantage = pick("observations"), normalize(advantages[chosen])

            # The clipped surrogate: no reward for pushing a ratio past 1 +- CLIP.
            new_log_prob, entropy = agent.judge(observations, pick("actions"))
            ratio = (new_log_prob - pick("log_probs")).exp()
            clipped = ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * advantage
            policy_loss = -torch.minimum(ratio * advantage, clipped).mean()
            value_loss = (agent.value(observations) - returns[chosen]).square().mean()
            loss = policy_loss + VALUE_WEIGHT * value_loss - agent.entropy_weight * entropy

            for optimizer in agent.optimizers:
                optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters, MAX_GRADIENT_NORM)
            for optimizer in agent.optimizers:
                optimizer.step()

            with torch.no_grad():  # health: KL = mean(-log ratio), the share of ratios clipped
                kl = -ratio.log().mean()
                outside = ((ratio - 1.0).abs() > CLIP).float().mean()
                epoch += torch.stack([policy_loss, value_loss, entropy, kl, outside]).detach()

        means = epoch / (STEPS * LANES // MINIBATCH)
        totals, passes = totals + means, passes + 1
        if means[3].item() > TARGET_KL:
            break
    policy, value, entropy, kl, clip = (totals / passes).tolist()
    return (
        f"policy {policy:.4f} value {value:.4f} entropy {entropy:.3f} KL {kl:.4f} "
        f"clip {clip:.3f} EV {explained.item():.3f}"
    )


def main() -> None:
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description="PPO on the delivery task, in PyTorch")
    parser.add_argument("--actions", choices=["discrete", "continuous"])
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--lambda", dest="smoothing", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--seed", type=int, default=1, help="seed of the learner's numbers")
    parser.add_argument("--threads", type=int, default=THREADS)
    default = Path(tempfile.gettempdir()) / "train-station-examples" / "ppo" / "pytorch"
    parser.add_argument("--output", type=Path, default=default, help="directory for summary.txt")
    arguments = parser.parse_args()
    if not 0.0 <= arguments.smoothing <= 1.0:
        parser.error("--lambda needs a number in [0, 1]")
    torch.set_num_threads(arguments.threads)
    torch.manual_seed(arguments.seed)

    preset = arguments.preset or ("small" if arguments.actions == "continuous" else "tiny")
    config = PRESETS[preset]
    if arguments.actions:
        config = replace(config, actions=ActionMode[arguments.actions.upper()])
    discount, lam = config.discount, arguments.smoothing
    world, report = make_world(config, WORLD_SEED), Report()
    # Update budget and optimality-ratio floor by mode; counts depend on the task, not the host.
    updates, floor = (150, 0.9) if config.actions is ActionMode.DISCRETE else (300, 0.8)

    report.say(f"step 1: the task, {config.actions.value} actions on {preset}")
    target = Target(world)
    report.say(str(target))
    dice = Stream(RANDOM_POLICY_SEED)
    random = evaluate_against(world, target, lambda obs: random_actions(config, dice, obs.shape[0]))

    report.say("step 2: an actor and a critic")
    agent = Agent(config)
    untrained = evaluate_against(world, target, agent.greedy)

    report.say(f"step 3: collect {STEPS} steps from {LANES} lanes")
    environment = Environment(world, LANES, arguments.seed * 8 + 5)
    log = EpisodeLog(LANES)
    rollout = collect(agent, environment, log)
    report.say(f"observations {list(rollout['observations'].shape)}")

    report.say(f"step 4: GAE, lambda {lam:g}")
    found = generalized_advantage(rollout, discount, lam)
    report.say(
        f"gamma {discount:g}, advantages {found[0].min().item():.3f} to {found[0].max().item():.3f}"
    )

    report.say("step 5: the first clipped update")
    report.say(update(agent, rollout, found))

    report.say(f"step 6: {updates} updates, rate annealed to 0")
    report.say(CURVE_HEADER)
    for step in range(2, updates + 1):
        rate = LEARNING_RATE * (1.0 - (step - 1) / updates)
        for optimizer in agent.optimizers:
            optimizer.param_groups[0]["lr"] = rate
        rollout = collect(agent, environment, log)
        found = generalized_advantage(rollout, discount, lam)
        health = update(agent, rollout, found)
        if step % (updates // 10) == 0:
            held_out = evaluate_against(world, target, agent.greedy)
            report.say(f"{curve_row(step, held_out)} | {health}")
            report.record_comparison(step, held_out)

    report.say("step 7: held-out evaluation against the optimum")
    trained = evaluate_against(world, target, agent.greedy)
    report.say(f"random    {random}\nuntrained {untrained}\ntrained   {trained}")
    report.say(host_line(started))
    ensure_near_optimum(trained, (random, untrained), floor)
    report.say(f"learned: ratio {trained.ratio:.3f} of the optimum")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
