"""PyTorch twin of the `environments` example: the world every RL twin plays in.

Draws the map (open ground, rough mud, walls, smooth wind), drives it with a scripted controller,
compares sparse and dense rewards, shows terminated vs truncated and auto-reset, checks that a seed
fixes everything, and prints the random and scripted baselines next to the best possible score (an
exact optimum for `tiny`, a certified bound plus a reference policy for `small` and `volume`).

Rust program: crates/train-station-examples/src/bin/reinforcement_learning/environments.rs
Guide:        docs/tutorials/reinforcement_learning/environments.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/reinforcement_learning/environments.py \
                [--preset tiny|small|volume] [--output DIR]
              (output default: <temp>/train-station-examples/environments/pytorch)

The environment itself is in `world.py` next to this file (the one place where twins import each
other: the same ~1,300 lines would otherwise be copied into five files). `world.py` ports Train
Station's counter-based random generator bit for bit, so the world layout, the starts, the slips,
gusts and sensor noise equal the Rust program's. The printed numbers match the Rust program's
(the exact optimum to all printed digits on `tiny`); last-bit float32 differences between torch and
Rust `sin`/`tanh` can move a rare `floor` at a cell edge, so glide baselines can differ in the
last digit or two.

Train Station vs PyTorch in this example:
  * The world is a plain function of a seed; Train Station draws every random Tensor from an
    explicit key (`Stream`), torch would use a stateful `torch.Generator`. `world.Stream` is the
    port of the former, so the two programs share their random numbers.
  * `where_cond(mask, other)` is `torch.where`, `index_select` is tensor indexing, `div_floor` is
    `torch.div(..., rounding_mode="floor")`; the environment needs no `eval()` calls because torch
    is eager.
  * Train Station reads a Tensor to the host with `to_vec`/`item`; torch uses `tolist`/`item`.
  * `Environment.step` runs under `torch.no_grad()` where Train Station uses a `no_grad()` guard.
"""

import argparse
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor
from world import (
    PRESETS,
    RANDOM_POLICY_SEED,
    WORLD_SEED,
    ActionMode,
    Config,
    Environment,
    EpisodeLog,
    Report,
    RewardMode,
    Stream,
    Target,
    World,
    command_table,
    ensure,
    evaluate,
    host_line,
    make_world,
    random_actions,
    run_held_out,
)

ENVIRONMENT_SEED = 1  # seed of the lanes' start and pickup draws in this program
Mark = tuple[list[float], str]  # a glyph drawn over the terrain at a continuous position


def scripted(config: Config, observation: Tensor) -> Tensor:
    """Steps toward the target along the axis direction with the most progress that is not
    blocked (the observation's neighbor flags). The action is that direction's index, or its unit
    vector for continuous control."""
    layout, axes = config.layout(), config.grid.dimensions
    to_target = observation[:, layout.target.start : layout.target.start + axes]
    blocked = observation[:, layout.blocked.start : layout.blocked.start + 2 * axes]

    # Progress of the moves +x, -x, +y, -y, ..., with blocked moves pushed far below.
    progress = torch.stack([to_target, -to_target], 2).reshape(-1, 2 * axes)
    best = (progress - blocked * 10.0).argmax(1, keepdim=True)
    if config.actions is ActionMode.DISCRETE:
        return best
    return command_table(axes)[best.reshape(-1)]


def mark(position: Tensor, glyph: str) -> Mark:
    """A mark at the host values of `position` (a `[D]` or `[1, D]` tensor); a plane has z = 0."""
    values = position.reshape(-1).tolist()
    return values + [0.0] * (3 - len(values)), glyph


def run_episode(world: World) -> dict:
    """One episode of the scripted controller on a single lane."""
    config = world.config
    environment = Environment(world, 1, ENVIRONMENT_SEED)
    start_potential = environment.potential().item()
    episode = {"trail": [], "delivered": False, "return": 0.0, "shaping": 0.0, "gap": 0.0}
    weight = 1.0

    for _ in range(config.episode_limit):
        episode["trail"].append(mark(environment.position, "*"))
        step = environment.step(scripted(config, environment.observation()))
        episode["return"] += weight * step.reward.item()
        episode["shaping"] += weight * step.shaping.item()
        weight *= config.discount

        episode["delivered"] = bool(step.delivered.item())
        if episode["delivered"] or bool(step.truncated.item()):
            episode["gap"] = weight * step.potential.item() - start_potential
            break
    return episode


def render_map(world: World, layer: int, marks: list[Mark]) -> str:
    """The terrain on the left and the wind on the right, one layer of the grid, rows top-down so
    up is +y (`render_map` of render.rs). `.` open, `,` rough, `#` wall; arrows show the wind."""
    grid = world.config.grid
    width, height = grid.extents[0], grid.extents[1]
    terrain = [
        [".,#"[int(world.classes[x + width * (y + height * layer)])] for x in range(width)]
        for y in range(height)
    ]
    wind = [["·"] * width for _ in range(height)]
    if world.config.wind_strength > 0:
        for y in range(height):
            for x in range(width):
                east, north = world.table[x + width * (y + height * layer), :2].tolist()
                if max(abs(east), abs(north)) >= 0.25:  # below this the wind prints as calm
                    horizontal = abs(east) >= abs(north)
                    wind[y][x] = (
                        ("→" if east > 0 else "←") if horizontal else ("↑" if north > 0 else "↓")
                    )

    for position, glyph in marks:  # later marks win
        x, y, z = (int(coordinate // 1) for coordinate in position)
        if z == layer and 0 <= x < width and 0 <= y < height:
            terrain[y][x] = glyph

    text = f"{'terrain':<{2 * width - 1}}   wind\n"
    for y in reversed(range(height)):
        text += f"{' '.join(terrain[y])}   {' '.join(wind[y])}\n"
    return text


def show(report: Report, world: World, trail: list[Mark]) -> None:
    """Prints every layer of the map: the terrain, then `trail`, then the pickup, depot and start
    of lane 0, which later marks overwrite."""
    environment = Environment(world, 1, ENVIRONMENT_SEED)
    marks = trail + [
        mark(environment.pickup, "P"),
        mark(world.depot, "G"),
        mark(environment.position, "A"),
    ]
    for layer in range(world.config.grid.extents[2]):
        report.say(f"layer {layer}:\n{render_map(world, layer, marks)}")


def short(value: float) -> str:
    """The shortest decimal that reads back as the same float32 (like Rust's `{:?}` of an f32)."""
    exact = torch.tensor(value, dtype=torch.float32).item()
    for digits in range(1, 10):
        text = f"{exact:.{digits}g}"
        if torch.tensor(float(text), dtype=torch.float32).item() == exact:
            return text
    return repr(exact)


def step_1_configuration(report: Report, config: Config) -> None:
    report.say(f"step 1: the configuration\n{config}")
    report.say(f"{config.observation_size} observation features: {config.layout()}")
    commands, axes = config.action_count, config.grid.dimensions
    if config.actions is ActionMode.DISCRETE:
        report.say(f"actions: one of {commands} discrete commands")
    else:
        report.say(f"actions: {axes} continuous commands in [-1, 1]")
    # The disturbances are Config fields; the optimum below is computed with all of them.
    report.say(
        f"disturbances: slip {config.slip:g}, gust {config.gust:g}, "
        f"sensor noise {config.sensor:g} cells"
    )


def step_2_world(report: Report, world: World) -> None:
    report.say(f"step 2: the world from seed {WORLD_SEED}")
    report.say("P pickup, G depot, A start; . open , rough # wall")
    show(report, world, [])


def step_3_scripted(report: Report, world: World) -> None:
    report.say("step 3: a scripted controller on lane 0")
    episode = run_episode(world)
    show(report, world, episode["trail"])
    report.say(f"delivered: {str(episode['delivered']).lower()}, steps: {len(episode['trail'])}")


def step_4_rewards(report: Report, config: Config) -> None:
    report.say("step 4: sparse versus dense reward")
    for reward in (RewardMode.SPARSE, RewardMode.DENSE):
        episode = run_episode(make_world(replace(config, reward=reward), WORLD_SEED))
        report.say(f"{reward.value} reward: return {episode['return']:.3f}")

        # The progress term telescopes, so it adds no preference between policies.
        if reward is RewardMode.DENSE:
            total, gap = episode["shaping"], episode["gap"]
            report.say(f"summed shaping {total:.5f}, Phi change {gap:.5f}")
            ensure(abs(total - gap) < 1e-4, "shaping telescopes")


def step_5_episode_ends(report: Report, world: World) -> None:
    report.say("step 5: terminated, truncated, auto-reset")

    # The lane and step counts belong to the experiment, not to this machine's cores or speed.
    config, position = world.config, world.config.layout().position
    environment = Environment(world, 64, ENVIRONMENT_SEED)
    stream, log = Stream(RANDOM_POLICY_SEED), EpisodeLog(64)
    shown = False

    for number in range(1, 201):
        step = environment.step(random_actions(config, stream, 64))
        log.record(step)

        # A lane that ended shows its old state in `final_observation` and its new one next.
        before, after = step.final_observation[0].tolist(), step.next_observation[0].tolist()
        if not shown and before != after:
            old = ", ".join(short(before[i]) for i in position)
            new = ", ".join(short(after[i]) for i in position)
            report.say(f"lane 0 ended at step {number}: [{old}] -> [{new}]")
            shown = True

    episodes, delivery_rate, _ = log.drain()
    delivered = round(delivery_rate * episodes)
    report.say(f"{int(episodes)} episodes ended: {delivered} terminated")
    report.say(f"and {int(episodes) - delivered} truncated at {config.episode_limit} steps")


def step_6_determinism(report: Report, world: World) -> None:
    report.say("step 6: a seed fixes everything")

    def run(seed: int) -> Tensor:
        """20 steps of the same random actions; the result is the last observation."""
        environment, stream = Environment(world, 8, seed), Stream(RANDOM_POLICY_SEED)
        for _ in range(20):
            environment.step(random_actions(world.config, stream, 8))
        return environment.observation()

    first, second, other = run(ENVIRONMENT_SEED), run(ENVIRONMENT_SEED), run(2)
    same, different = torch.equal(first, second), not torch.equal(first, other)
    report.say(
        f"same seed identical: {str(same).lower()}, other seed differs: {str(different).lower()}"
    )
    ensure(same and different, "a seed fixes the run")


def step_7_baselines(report: Report, world: World) -> None:
    report.say("step 7: reference numbers on 128 held-out episodes")
    config, stream = world.config, Stream(RANDOM_POLICY_SEED)
    random = evaluate(world, lambda observation: random_actions(config, stream, len(observation)))
    steered = evaluate(world, lambda observation: scripted(config, observation))
    for name, result in (("random", random), ("scripted", steered)):
        report.say(f"{name:8} {result}")


def step_8_best_score(report: Report, world: World) -> None:
    report.say("step 8: the best possible score on the same episodes")

    # Exact for cell motion; for glide a bound nobody can beat and a policy that is run for real.
    config, stream = world.config, Stream(RANDOM_POLICY_SEED)
    target = Target(world)
    report.say(str(target))
    random = run_held_out(
        world, lambda observation: random_actions(config, stream, len(observation))
    )
    steered = run_held_out(world, lambda observation: scripted(config, observation))
    comparisons = {}
    for name, episodes in (("random", random), ("scripted", steered)):
        comparisons[name] = target.compare(episodes)
        report.say(f"{name:8} {comparisons[name]}")

    # A mean policy return cannot beat the optimum, and the reference policy is achievable.
    for name, comparison in comparisons.items():
        slack = 3 * comparison.return_error
        ensure(
            comparison.policy_return <= comparison.optimal_return + slack,
            f"{name} within the optimum",
        )
        ensure(comparison.ratio <= 1.0 + 3 * comparison.ratio_error, f"{name} ratio at most 1")
    ensure(comparisons["scripted"].ratio > comparisons["random"].ratio, "scripted beats random")
    reference = comparisons["scripted"].reference_return
    ensure(
        reference is None or reference <= comparisons["scripted"].optimal_return,
        "reference below bound",
    )


def check_primitives(world: World) -> None:
    """Checks of the port itself: the generator reproduces the core's first words, and a lane
    commanded off the grid keeps its place (the wall test of rl_dynamics.rs)."""
    ensure(Stream(0)._words(2).tolist() == [0, 0xE220A8397B1DCDAF - (1 << 64)], "generator words")

    environment = Environment(world, 1, ENVIRONMENT_SEED)
    corner = torch.full_like(environment.position, 0.5)  # cell (0, 0): a free cell by design
    environment.position, environment.velocity = corner, torch.zeros_like(corner)
    if world.config.actions is ActionMode.DISCRETE:
        command = torch.tensor([[1]])  # -x
    else:
        command = -torch.ones_like(corner)
    environment.step(command)
    ensure(bool((environment.position >= 0).all()), "a lane never leaves the grid")


def main() -> None:
    started = time.perf_counter()
    default = Path(tempfile.gettempdir()) / "train-station-examples" / "environments" / "pytorch"
    parser = argparse.ArgumentParser(description="the find-and-deliver world, in PyTorch")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    parser.add_argument("--output", type=Path, default=default, help="directory for summary.txt")
    arguments = parser.parse_args()

    report = Report()
    config = PRESETS[arguments.preset]
    world = make_world(config, WORLD_SEED)
    report.say(f"preset: {arguments.preset}")

    step_1_configuration(report, config)
    step_2_world(report, world)
    step_3_scripted(report, world)
    step_4_rewards(report, config)
    step_5_episode_ends(report, world)
    step_6_determinism(report, world)
    step_7_baselines(report, world)
    step_8_best_score(report, world)
    check_primitives(world)

    report.say(host_line(started))
    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
