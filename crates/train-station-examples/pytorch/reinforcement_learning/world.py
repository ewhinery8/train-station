"""The find-and-deliver world of the reinforcement-learning twins, in PyTorch (CPU tensors only).

This one file replaces the Rust kit `src/rl/{config,world,geometry,env,evaluation,optimum,route,
proof}.rs` (about 2,300 lines of Rust), so it is longer than the usual 300-line twin. It is the
ONE exception to the "no imports between twins" rule: `environments.py`, `dqn.py`, `ppo.py`,
`td3.py` and `sac.py` sit next to it and `from world import ...`, because the world must not be
copied five times. A reader of an algorithm twin opens that twin; this file is the same kit that
the Rust programs import from `train_station_examples::rl`.

What is here, in order: `Config` and the three presets; `Stream` (the random numbers); `World`
and `make_world` (walls, rough bands, wind); the batched `Environment` (lanes stepped together,
terminated vs truncated, auto-reset, sparse or dense reward with potential-based shaping, tanh
speed limit, per-axis wall sliding, wind, grip and mud, quadratic drag, slip, gusts, sensor
noise); `evaluate` and `evaluate_against` on the 128 fixed held-out episodes; the optimum
(`Target`: an exact backward dynamic program for the cell model, a bound plus an achievable
reference policy for glide); and the proof helpers (`curve_row`, `ensure_near_optimum`).

Bit-exact with the Rust program: `Stream` ports Train Station's counter-based generator
(`splitmix-substreams-v1`: word `r` of sample `i` is `mix(mix(seed) + (counter + i) * GOLDEN +
r * SUBSTREAM)`) in int64 tensor arithmetic. Uniform, normal (Box-Muller in float64) and bounded
integers (with the exact rejection rule) give the same values for the same seed, shape and
counter, so the world layout, every start, pickup, slip, gust and sensor draw equal the Rust
program's. The one difference is last-bit float32 arithmetic (torch vs Rust `sin`, `tanh`), which
can flip a rare `floor` at a cell boundary; the dynamic program and the baselines agree to the
printed digits on `tiny`. Tests of the numbers: `environments.py` ends with `ensure` checks.

Train Station vs PyTorch in this file: Train Station's random Tensors take an explicit key and
consume no state (`Stream` advances the key), torch has a stateful `torch.Generator`; the
environment is built from deferred Tensor ops that `eval()` each step, torch is eager; `where_cond`
is `torch.where`; the lookups are `index_select` in both.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

import torch
from torch import Tensor

# ----------------------------------------------------------------------------------------------
# Configuration (src/rl/config.rs)
# ----------------------------------------------------------------------------------------------

WORLD_SEED = 7  # the one world every run trains in
EVALUATION_SEED = 1_000_003  # the held-out episodes; training seeds never reach it
RANDOM_POLICY_SEED = 5  # stream of the shared random reference policy
EVALUATION_LANES = 128  # held-out episodes: one first episode per lane
GUST_CLIP = 2.0  # gusts are clipped at this many standard deviations
MAXIMUM_QUADRATIC_DRAG = 0.4
MAXIMUM_CELLS = 1 << 20

THRUST = 0.25  # velocity change per step at full command and grip
SPEED_LIMIT = 1.0  # glide speed saturates smoothly at this many cells per step
CAPTURE_RADIUS = 0.75  # below the 1.0 between cell centers, so Cell motion is cell equality
DELIVERY_REWARD = 1.0
STEP_COST = 0.01  # dense mode only
# Material of each terrain class as (drag, grip, effort): open, rough, wall.
MATERIALS = [0.15, 1.0, 0.0, 0.50, 0.5, 0.03, 0.15, 1.0, 0.0]

F32 = torch.float32
PI32 = torch.tensor(math.pi, dtype=F32).item()
TAU32 = torch.tensor(2 * math.pi, dtype=F32).item()


class Motion(Enum):
    CELL = "Cell"  # integer cell moves, no inertia
    GLIDE = "Glide"  # continuous position and velocity, with inertia


class ActionMode(Enum):
    DISCRETE = "Discrete"  # one int64 index into the 2D + 1 commands: +x, -x, +y, -y, ..., stay
    CONTINUOUS = "Continuous"  # one float32 command per axis, clamped to [-1, 1]


class RewardMode(Enum):
    SPARSE = "Sparse"  # the delivery bonus only
    DENSE = "Dense"  # bonus, potential-based progress, step cost and terrain effort


@dataclass(frozen=True)
class Grid:
    """Extents of a plane or a volume (`Grid` in config.rs); flat cell = `x + X * (y + Y * z)`."""

    extents: tuple[int, int, int]
    dimensions: int

    @staticmethod
    def plane(width: int, height: int) -> Grid:
        return Grid((width, height, 1), 2)

    @staticmethod
    def volume(width: int, height: int, depth: int) -> Grid:
        return Grid((width, height, depth), 3)

    @property
    def cells(self) -> int:
        return self.extents[0] * self.extents[1] * self.extents[2]

    @property
    def max_extent(self) -> int:
        return max(self.extents)

    def stride(self, axis: int) -> int:
        return (1, self.extents[0], self.extents[0] * self.extents[1])[axis]

    def __str__(self) -> str:
        return f"Grid {{ extents: {list(self.extents)}, dimensions: {self.dimensions} }}"


@dataclass(frozen=True)
class ObservationLayout:
    """Where each part of an observation row sits (`ObservationLayout` in config.rs)."""

    position: range
    velocity: range | None
    target: range
    carrying: int
    wind: range
    grip: int
    blocked: range

    def __str__(self) -> str:
        def span(r: range) -> str:
            return f"{r.start}..{r.stop}"

        velocity = "None" if self.velocity is None else f"Some({span(self.velocity)})"
        return (
            f"ObservationLayout {{ position: {span(self.position)}, velocity: {velocity}, "
            f"target: {span(self.target)}, carrying: {self.carrying}, wind: {span(self.wind)}, "
            f"grip: {self.grip}, blocked: {span(self.blocked)} }}"
        )


@dataclass(frozen=True)
class Config:
    """Everything that defines a world and its episodes (`Config` in config.rs)."""

    grid: Grid
    motion: Motion
    actions: ActionMode
    reward: RewardMode
    wall_probability: float  # chance that a pillar-lattice cell is a wall
    rough_fraction: float  # about this fraction of the map is rough
    wind_strength: float  # force scale in cells per step squared
    episode_limit: int
    discount: float  # the one gamma: the learners and the shaping term both read it
    slip: float  # chance per step that the command is replaced by a random one
    gust: float  # glide: standard deviation of a clipped gust added to the wind force
    sensor: float  # standard deviation, in cells, of noise on the observed position
    quadratic_drag: float  # glide: coefficient q of the extra drag -q v |v|

    @property
    def observation_size(self) -> int:
        """5D+2 features for Cell motion and 6D+2 for Glide."""
        return (5 if self.motion is Motion.CELL else 6) * self.grid.dimensions + 2

    @property
    def action_count(self) -> int:
        """Discrete commands: two per axis and one that stays put."""
        return 2 * self.grid.dimensions + 1

    @property
    def action_width(self) -> int:
        """Columns of one action: 1 for an index, D for a command vector."""
        return 1 if self.actions is ActionMode.DISCRETE else self.grid.dimensions

    def calm(self) -> Config:
        """The same world with every disturbance off."""
        return replace(self, slip=0.0, gust=0.0, sensor=0.0, quadratic_drag=0.0)

    def layout(self) -> ObservationLayout:
        d = self.grid.dimensions
        glide = self.motion is Motion.GLIDE
        target = 2 * d if glide else d
        carrying, wind = target + d, target + d + 1
        grip = wind + d
        return ObservationLayout(
            range(0, d),
            range(d, 2 * d) if glide else None,
            range(target, carrying),
            carrying,
            range(wind, grip),
            grip,
            range(grip + 1, grip + 1 + 2 * d),
        )

    def validate(self) -> None:
        """Raises ValueError for a configuration no world can be generated from."""

        def unit(value: float) -> bool:
            return 0.0 <= value <= 1.0

        checks = [
            (self.grid.cells < 2, "the grid needs at least 2 cells"),
            (self.grid.cells > MAXIMUM_CELLS, "the grid has more than 2^20 cells"),
            (not unit(self.wall_probability), "wall_probability is outside [0, 1]"),
            (not unit(self.rough_fraction), "rough_fraction is outside [0, 1]"),
            (self.wind_strength < 0.0, "wind_strength must not be negative"),
            (self.episode_limit == 0, "episode_limit must be at least 1"),
            (not unit(self.slip), "slip is outside [0, 1]"),
            (self.gust < 0.0, "gust must not be negative"),
            (self.sensor < 0.0, "sensor must not be negative"),
            (not 0.0 <= self.quadratic_drag <= MAXIMUM_QUADRATIC_DRAG, "quadratic_drag > 0.4"),
            (not 0.0 < self.discount <= 1.0, "discount must lie in (0, 1]"),
        ]
        for failed, reason in checks:
            if failed:
                raise ValueError(f"invalid world: {reason}")

    def __str__(self) -> str:
        return (
            f"Config {{ grid: {self.grid}, motion: {self.motion.value}, "
            f"actions: {self.actions.value}, reward: {self.reward.value}, "
            f"wall_probability: {self.wall_probability}, rough_fraction: {self.rough_fraction}, "
            f"wind_strength: {self.wind_strength}, episode_limit: {self.episode_limit}, "
            f"discount: {self.discount}, slip: {self.slip}, gust: {self.gust}, "
            f"sensor: {self.sensor}, quadratic_drag: {self.quadratic_drag} }}"
        )


PRESETS: dict[str, Config] = {
    "tiny": Config(
        Grid.plane(5, 5),
        Motion.CELL,
        ActionMode.DISCRETE,
        RewardMode.SPARSE,
        0.5,
        0.4,
        0.0,
        30,
        0.97,
        0.3,
        0.0,
        0.7,
        0.0,
    ),
    "small": Config(
        Grid.plane(10, 10),
        Motion.GLIDE,
        ActionMode.CONTINUOUS,
        RewardMode.DENSE,
        0.6,
        0.0,
        0.06,
        100,
        0.99,
        0.1,
        0.04,
        0.3,
        0.3,
    ),
    "volume": Config(
        Grid.volume(6, 6, 4),
        Motion.GLIDE,
        ActionMode.CONTINUOUS,
        RewardMode.DENSE,
        0.5,
        0.25,
        0.05,
        150,
        0.99,
        0.1,
        0.03,
        0.2,
        0.4,
    ),
}


# ----------------------------------------------------------------------------------------------
# Random numbers (`data::Stream` and the core's `splitmix-substreams-v1` generator)
# ----------------------------------------------------------------------------------------------


def _signed(word: int) -> int:
    """The int64 with the same 64 bits as the unsigned `word`."""
    return word - (1 << 64) if word >= 1 << 63 else word


_MIX_1, _MIX_2 = _signed(0xBF58476D1CE4E5B9), _signed(0x94D049BB133111EB)
_GOLDEN, _SUBSTREAM = _signed(0x9E3779B97F4A7C15), _signed(0xD1342543DE82EF95)


def _shift(x: Tensor, bits: int) -> Tensor:
    """Logical right shift of int64 words (torch's `>>` is arithmetic)."""
    return (x >> bits) & ((1 << (64 - bits)) - 1)


def _mix(x: Tensor) -> Tensor:
    """SplitMix64 finalizer; int64 multiplication wraps modulo 2^64 like Rust's wrapping_mul."""
    x = (x ^ _shift(x, 30)) * _MIX_1
    x = (x ^ _shift(x, 27)) * _MIX_2
    return x ^ _shift(x, 31)


class Stream:
    """A counter-based stream: a draw of `numel` samples reserves that many counters."""

    def __init__(self, seed: int) -> None:
        self.mixed_seed = int(_mix(torch.tensor(_signed(seed), dtype=torch.int64)))
        self.counter = 0

    def _words(self, count: int, retry: int = 0) -> Tensor:
        """Word `retry` of the next `count` samples: `mix(mix(seed) + (counter + i) G + r S)`."""
        index = torch.arange(self.counter, self.counter + count, dtype=torch.int64)
        return _mix(index * _GOLDEN + (self.mixed_seed + retry * _SUBSTREAM))

    def uniform(self, shape: tuple[int, ...]) -> Tensor:
        """Float32 samples in [0, 1): the high 24 bits of word 0 over 2^24."""
        count = math.prod(shape)
        unit = _shift(self._words(count), 40).to(F32) * (1.0 / 16777216.0)
        self.counter += count
        return unit.reshape(shape)

    def normal(self, shape: tuple[int, ...], scale: float) -> Tensor:
        """Float32 normal samples, standard deviation `scale` (Box-Muller in float64)."""
        count = math.prod(shape)
        first = (_shift(self._words(count), 11) + 1).double() * (1.0 / 9007199254740992.0)
        angle = _shift(self._words(count, 1), 11).double() * (math.tau / 9007199254740992.0)
        deviate = torch.sqrt(-2.0 * torch.log(first)) * torch.cos(angle)
        self.counter += count
        return (float(torch.tensor(scale, dtype=F32)) * deviate).to(F32).reshape(shape)

    def integers(self, shape: tuple[int, ...], low: int, high: int) -> Tensor:
        """Int64 samples in [low, high): unbiased by rejecting the incomplete residue block."""
        count, width = math.prod(shape), high - low
        threshold = ((1 << 64) - width) % width
        value = self._words(count)
        rejected = (value >= 0) & (value < threshold)  # unsigned word below the threshold
        for retry in range(1, 128):
            if not rejected.any():
                break
            value = torch.where(rejected, self._words(count, retry), value)
            rejected = rejected & (value >= 0) & (value < threshold)
        assert not rejected.any(), "random sampling retry budget exhausted"
        # value mod width for an unsigned 64-bit word, from its two 32-bit halves (width < 2^30)
        half = ((1 << 32) % width) * (_shift(value, 32) % width) + (value & 0xFFFFFFFF) % width
        self.counter += count
        return (low + half % width).reshape(shape)


# ----------------------------------------------------------------------------------------------
# The world (src/rl/world.rs)
# ----------------------------------------------------------------------------------------------


@dataclass
class World:
    """A generated world: a pure function of its configuration and seed."""

    config: Config
    table: Tensor  # [cells, D + 3]: wind field (D, in [-1, 1]), drag, grip, effort
    walls: Tensor  # [cells, 1] float32, 1.0 on a wall
    classes: Tensor  # [cells] float32: 0 open, 1 rough, 2 wall
    free_centers: Tensor  # [free, D] centers of the cells that are not walls
    depot: Tensor  # [1, D] center of the delivery cell
    depot_index: int  # position of the depot inside free_centers

    @property
    def free_cells(self) -> int:
        return self.free_centers.shape[0]


def axis_rows(grid: Grid) -> tuple[Tensor, Tensor]:
    """`[1, D]` cells per axis and flat-index step per axis."""
    axes = range(grid.dimensions)
    extents = torch.tensor([[float(grid.extents[a]) for a in axes]])
    strides = torch.tensor([[float(grid.stride(a)) for a in axes]])
    return extents, strides


def command_table(dimensions: int) -> Tensor:
    """`[2D + 1, D]` command of each discrete action: row 2k is +e_k, 2k+1 is -e_k, last is 0."""
    commands = torch.zeros(2 * dimensions + 1, dimensions)
    for axis in range(dimensions):
        commands[2 * axis, axis], commands[2 * axis + 1, axis] = 1.0, -1.0
    return commands


@torch.no_grad()
def make_world(config: Config, seed: int = WORLD_SEED) -> World:
    """`World::generate`: walls on a pillar lattice (so the free cells are connected), rough
    bands and wind from one sine field, and a fixed depot. Draw order matches the Rust."""
    config.validate()
    stream, grid = Stream(seed), config.grid
    cells, d = grid.cells, grid.dimensions
    extents, strides = axis_rows(grid)

    flat = torch.arange(cells, dtype=F32).reshape(cells, 1)
    coordinate = torch.div(flat, strides, rounding_mode="floor") % extents
    pillar = (coordinate % 2).sum(1, keepdim=True) == d  # every coordinate odd
    wall = pillar & (stream.uniform((cells, 1)) < torch.tensor(config.wall_probability, dtype=F32))

    frequencies = stream.integers((d, d + 1), 0, 3).to(F32)
    phases = stream.uniform((1, d + 1)) * TAU32
    sine = torch.sin(((coordinate + 0.5) / extents) @ frequencies * TAU32 + phases)

    # sin > cos(pi f) covers about the fraction f of the map for a single period of the field
    threshold = torch.cos(
        torch.tensor(PI32, dtype=F32) * torch.tensor(config.rough_fraction, dtype=F32)
    )
    rough = sine[:, d : d + 1] > threshold
    terrain = torch.where(wall, 2.0, torch.where(rough, 1.0, 0.0)).to(F32)
    materials = torch.tensor(MATERIALS).reshape(3, 3)[terrain.reshape(cells).long()]
    table = torch.cat([sine[:, :d], materials], 1)

    walls = wall.to(F32)
    free = torch.arange(cells)[walls.reshape(cells) == 0]
    free_centers = (coordinate + 0.5)[free]
    pick = stream.integers((1,), 0, free_centers.shape[0])
    return World(
        config,
        table,
        walls,
        terrain.reshape(cells),
        free_centers,
        free_centers[pick],
        int(pick.item()),
    )


# ----------------------------------------------------------------------------------------------
# Geometry (src/rl/geometry.rs): cell lookups, the wall test and per-axis sliding
# ----------------------------------------------------------------------------------------------


@dataclass
class Geometry:
    """Rows and tensors built once per environment, not per step."""

    extents: Tensor  # [1, D] cells per axis
    last_cell: Tensor
    position_scale: Tensor  # [1, D] factor of position -> 2 position / extent
    strides: Tensor  # [D, 1] flat-index steps
    commands: Tensor  # [2D + 1, D]
    neighbors: Tensor  # [1, 2D, D] offsets to the axis neighbors of a cell
    axes: Tensor  # [1, D, D] identity: row k selects axis k
    table: Tensor
    walls: Tensor

    @staticmethod
    def of(world: World) -> Geometry:
        grid, d = world.config.grid, world.config.grid.dimensions
        extents, strides = axis_rows(grid)
        commands = command_table(d)
        return Geometry(
            extents,
            extents - 1,
            2.0 / extents,
            strides.reshape(d, 1),
            commands,
            commands[: 2 * d].reshape(1, 2 * d, d),
            torch.eye(d).reshape(1, d, d),
            world.table,
            world.walls,
        )

    def flat_index(self, cells: Tensor) -> Tensor:
        """Int64 `[M]` flat index of integer cells `[M, D]` (exact: cells are below 2^20)."""
        return (cells @ self.strides).reshape(-1).long()

    def cell_row(self, position: Tensor) -> Tensor:
        """`[N, D + 3]` wind, drag, grip and effort of the cell each position lies in."""
        return self.table[self.flat_index(torch.floor(position))]

    def blocked(self, cells: Tensor) -> Tensor:
        """`[M, 1]` bool: the integer cell is off the grid or a wall."""
        outside = ((cells < 0) | (cells >= self.extents)).any(1, keepdim=True)
        clamped = cells.clamp(min=0).minimum(self.last_cell)
        return outside | (self.walls[self.flat_index(clamped)] > 0)

    def slide(
        self, position: Tensor, velocity: Tensor, displacement: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Moves `position` by `displacement` and resolves walls one axis at a time, so a lane
        pushed into a wall slides along it. An axis whose cell is blocked is cancelled (and, in
        Glide, loses its velocity); surviving axes that meet at a wall corner stop the lane."""
        lanes, d = position.shape
        alone = position.reshape(lanes, 1, d) + displacement.reshape(lanes, d, 1) * self.axes
        bumped = self.blocked(torch.floor(alone.reshape(lanes * d, d))).reshape(lanes, d)
        slid = position + torch.where(bumped, 0.0, displacement)
        cornered = self.blocked(torch.floor(slid))
        return (
            torch.where(cornered, position, slid),
            torch.where(bumped | cornered, 0.0, velocity),
        )


def forces(config: Config, row: Tensor, command: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Wind scaled by the world's strength, drag, and `command` scaled by grip. The environment's
    move and the optimum's transition table both read them from here."""
    d = config.grid.dimensions
    return row[:, :d] * config.wind_strength, row[:, d : d + 1], command * row[:, d + 1 : d + 2]


def distance(source: Tensor, target: Tensor) -> Tensor:
    """`[N, 1]` Euclidean distance between rows of `source` and `target` (either may broadcast)."""
    return (source - target).square().sum(1, keepdim=True).sqrt()


# ----------------------------------------------------------------------------------------------
# The environment (src/rl/env.rs)
# ----------------------------------------------------------------------------------------------


@dataclass
class StepResult:
    """Everything one `Environment.step` returns, all detached."""

    final_observation: Tensor  # [N, O] after the transition and before any reset
    reward: Tensor  # [N, 1] float32
    terminated: Tensor  # [N, 1] bool: the lane delivered
    truncated: Tensor  # [N, 1] bool: the lane reached the time limit
    delivered: Tensor  # [N, 1] bool: the same mask as terminated, named for statistics
    next_observation: Tensor  # [N, O] what the next step starts from (reset lanes: new episode)
    shaping: Tensor  # [N, 1] progress term gamma Phi(s') - Phi(s); zero in Sparse
    potential: Tensor  # [N, 1] Phi(s') of the final state, zero on a delivery; zero in Sparse


def draw_episodes(stream: Stream, world: World, lanes: int) -> tuple[Tensor, Tensor]:
    """Start positions and pickup points `[N, D]`; the pickup index skips the depot's index."""
    free = world.free_cells
    start = stream.integers((lanes,), 0, free)
    raw = stream.integers((lanes,), 0, free - 1)
    pickup = raw + (raw >= world.depot_index).long()
    return world.free_centers[start], world.free_centers[pickup]


def sensor_noise(stream: Stream, config: Config, lanes: int) -> Tensor:
    """`[N, D]` Gaussian sensor noise of one step; zeros, and no draw, for a perfect sensor."""
    shape = (lanes, config.grid.dimensions)
    return stream.normal(shape, config.sensor) if config.sensor > 0 else torch.zeros(shape)


class Environment:
    """Batched state of `lanes` episodes in one world: position, velocity and pickup `[N, D]`,
    carrying flag and age `[N, 1]`. One step: command, move with per-axis wall sliding, events,
    boundaries, reward, observation, reset. Glide motion:

        raw = v (1 - drag) - q v |v| + THRUST command grip + wind_strength wind + gust
        v'  = SPEED_LIMIT tanh(raw / SPEED_LIMIT)        p' = p + v'

    Cell motion moves by `floor(command grip + wind_strength wind + u)`, `u` uniform in [0, 1).
    """

    def __init__(self, world: World, lanes: int, seed: int) -> None:
        self.world, self.lanes, self.config = world, lanes, world.config
        self.geometry, self.stream = Geometry.of(world), Stream(seed)
        d = self.config.grid.dimensions
        self.position, self.pickup = draw_episodes(self.stream, world, lanes)
        self.noise = sensor_noise(self.stream, self.config, lanes)
        self.velocity, self.carrying, self.age = (
            torch.zeros(lanes, d),
            torch.zeros(lanes, 1),
            torch.zeros(lanes, 1),
        )

    def state(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Position, pickup, carrying flag and age, for rendering and tests."""
        return self.position, self.pickup, self.carrying, self.age

    def observation(self) -> Tensor:
        """`[N, O]` observation of the current state."""
        return self._observe(self.position, self.velocity, self.carrying)

    def potential(self) -> Tensor:
        """`[N, 1]` progress potential Phi: minus the remaining distance (to the pickup and on
        to the depot, or to the depot once carrying) over the longest axis."""
        return self._potential_of(self.position, self.carrying)

    @torch.no_grad()
    def step(self, action: Tensor) -> StepResult:
        """Advances every lane one step with `action` and resets the lanes that ended. Discrete
        actions are int64 `[N, 1]`; continuous ones are float32 `[N, D]`, clamped to [-1, 1]."""
        self._check_action(action)
        self.noise = sensor_noise(self.stream, self.config, self.lanes)
        command = self._command(action)
        row = self.geometry.cell_row(self.position)
        position, velocity = self._move(command, row)
        carrying, delivered = self._events(position)
        age = self.age + 1.0
        truncated = age >= float(self.config.episode_limit)
        reward, shaping, potential = self._reward(position, carrying, delivered, row)
        final_observation = self._observe(position, velocity, carrying)

        self._reset_ended(delivered | truncated, position, velocity, carrying, age)
        return StepResult(
            final_observation,
            reward,
            delivered,
            truncated,
            delivered,
            self.observation(),
            shaping,
            potential,
        )

    def _check_action(self, action: Tensor) -> None:
        discrete = self.config.actions is ActionMode.DISCRETE
        dtype = torch.int64 if discrete else F32
        if action.dtype != dtype or tuple(action.shape) != (self.lanes, self.config.action_width):
            raise ValueError(
                f"actions are {dtype} [{self.lanes}, {self.config.action_width}], "
                f"got {action.dtype} {list(action.shape)}"
            )

    def _command(self, action: Tensor) -> Tensor:
        """`[N, D]` command of each lane, after slipping."""
        if self.config.actions is ActionMode.DISCRETE:
            intended = self.geometry.commands[action.reshape(self.lanes)]
        else:
            intended = action.clamp(-1.0, 1.0)
        if self.config.slip == 0.0:
            return intended
        slipped = self.stream.uniform((self.lanes, 1)) < torch.tensor(self.config.slip, dtype=F32)
        random = self.stream.integers((self.lanes,), 0, self.config.action_count)
        return torch.where(slipped, self.geometry.commands[random], intended)

    def _move(self, command: Tensor, row: Tensor) -> tuple[Tensor, Tensor]:
        """New position and velocity after terrain, wind, inertia and wall sliding."""
        config = self.config
        wind, drag, pushed = forces(config, row, command)
        if config.motion is Motion.GLIDE:
            coasting = self.velocity * (1.0 - drag)
            if config.quadratic_drag > 0:
                coasting = coasting - config.quadratic_drag * self.velocity * self.velocity.abs()
            if config.gust > 0:
                limit = GUST_CLIP * config.gust
                wind = wind + self.stream.normal(tuple(wind.shape), config.gust).clamp(
                    -limit, limit
                )
            raw = coasting + pushed * THRUST + wind
            velocity = torch.tanh(raw / SPEED_LIMIT) * SPEED_LIMIT
            displacement = velocity
        else:
            noise = self.stream.uniform((self.lanes, config.grid.dimensions))
            displacement, velocity = torch.floor(pushed + wind + noise), self.velocity
        return self.geometry.slide(self.position, velocity, displacement)

    def _events(self, position: Tensor) -> tuple[Tensor, Tensor]:
        """The carry flag after this step and the bool delivery mask. Pickup uses the new
        position and delivery the old flag, so a pickup and a delivery never share a step."""
        was_carrying = self.carrying > 0
        near_pickup = distance(position, self.pickup) < CAPTURE_RADIUS
        carrying = torch.maximum(self.carrying, (~was_carrying & near_pickup).to(F32))
        near_depot = distance(position, self.world.depot) < CAPTURE_RADIUS
        return carrying, was_carrying & near_depot

    def _potential_of(self, position: Tensor, carrying: Tensor) -> Tensor:
        depot = self.world.depot
        searching = (1.0 - carrying) * (
            distance(position, self.pickup) + distance(self.pickup, depot)
        )
        remaining = carrying * distance(position, depot) + searching
        return -remaining / float(self.config.grid.max_extent)

    def _reward(self, position: Tensor, carrying: Tensor, delivered: Tensor, row: Tensor):
        """Reward, shaping term and final potential. The shaping is gamma Phi(s') - Phi(s) with
        Phi of a delivered state defined as zero, so it changes no optimal policy when the
        learner's discount equals gamma. Step cost and terrain effort are not shaping."""
        config = self.config
        bonus = delivered.to(F32) * DELIVERY_REWARD
        if config.reward is RewardMode.SPARSE:
            return bonus, torch.zeros_like(bonus), torch.zeros_like(bonus)
        potential = self._potential_of(position, carrying) * (~delivered).to(F32)
        shaping = potential * config.discount - self._potential_of(self.position, self.carrying)
        effort = row[:, config.grid.dimensions + 2 : config.grid.dimensions + 3]
        return bonus + shaping - STEP_COST - effort, shaping, potential

    def _observe(self, position: Tensor, velocity: Tensor, carrying: Tensor) -> Tensor:
        """`[N, O]` features of a state, in the order of `Config.layout`: position, velocity
        (Glide), vector to the target, carrying, wind, grip, and the four or six blocked flags."""
        config, g = self.config, self.geometry
        d = config.grid.dimensions
        row = g.cell_row(position)
        seen = position + self.noise if config.sensor > 0 else position  # the sensor is noisy
        target = torch.where(carrying > 0.5, self.world.depot, self.pickup) - seen
        neighbors = torch.floor(position).reshape(self.lanes, 1, d) + g.neighbors
        blocked = g.blocked(neighbors.reshape(self.lanes * 2 * d, d)).to(F32)
        parts = [seen * g.position_scale - 1.0]
        if config.motion is Motion.GLIDE:
            parts.append(velocity / SPEED_LIMIT)
        parts += [
            target / float(config.grid.max_extent),
            carrying,
            row[:, :d],
            row[:, d + 1 : d + 2],
            blocked.reshape(self.lanes, 2 * d),
        ]
        return torch.cat(parts, 1)

    def _reset_ended(self, ended: Tensor, position, velocity, carrying, age) -> None:
        """Replaces the lanes in `ended` with fresh episodes and keeps the rest as given. Every
        lane draws fresh indices every step, so the stream advances equally for all lanes."""
        start, pickup = draw_episodes(self.stream, self.world, self.lanes)
        self.position = torch.where(ended, start, position)
        self.velocity = torch.where(ended, 0.0, velocity)
        self.pickup = torch.where(ended, pickup, self.pickup)
        self.carrying = torch.where(ended, 0.0, carrying)
        self.age = torch.where(ended, 0.0, age)


# ----------------------------------------------------------------------------------------------
# Evaluation (src/rl/evaluation.rs)
# ----------------------------------------------------------------------------------------------


def mean_and_error(values: list[float]) -> tuple[float, float]:
    """Mean and standard error of the mean (0 for fewer than two values)."""
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    spread = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(spread / len(values))


@dataclass(frozen=True)
class Evaluation:
    """Means over each lane's first episode."""

    mean_return: float  # undiscounted
    delivery_rate: float
    mean_steps: float  # step at which the first episode ended; the limit if it timed out

    def __str__(self) -> str:
        return (
            f"Evaluation {{ mean_return: {self.mean_return:.3f}, delivery_rate: "
            f"{self.delivery_rate:.3f}, mean_steps: {self.mean_steps:.3f} }}"
        )


@dataclass(frozen=True)
class Episodes:
    """What each held-out lane's first episode did, in lane order."""

    returns: list[float]  # sum of the rewards
    discounted_returns: list[float]  # sum of discount^t reward_t: what learners maximize
    steps: list[float]
    delivered: list[bool]

    def summary(self) -> Evaluation:
        flags = [float(flag) for flag in self.delivered]
        return Evaluation(
            mean_and_error(self.returns)[0], mean_and_error(flags)[0], mean_and_error(self.steps)[0]
        )


@torch.no_grad()
def run_held_out(world: World, policy) -> Episodes:
    """Runs `policy` (observation -> action) on `EVALUATION_LANES` fresh lanes for one episode
    limit. The held-out part is the start and pickup draws (and the noise stream, which does not
    depend on the policy); the world is the task. A lane counts only until its first episode ends."""
    config = world.config
    environment = Environment(world, EVALUATION_LANES, EVALUATION_SEED)
    observation = environment.observation()
    alive = torch.ones(EVALUATION_LANES, 1)
    returns, discounted, steps, deliveries = (torch.zeros(EVALUATION_LANES, 1) for _ in range(4))
    weight = 1.0
    for _ in range(config.episode_limit):
        step = environment.step(policy(observation))
        earned = step.reward * alive
        returns, discounted = returns + earned, discounted + earned * weight
        steps, deliveries = steps + alive, deliveries + step.delivered.to(F32) * alive
        weight *= config.discount
        alive = alive * (~(step.terminated | step.truncated)).to(F32)
        observation = step.next_observation
    host = torch.stack([returns, discounted, steps, deliveries]).reshape(4, -1).tolist()
    return Episodes(host[0], host[1], host[2], [count > 0.5 for count in host[3]])


def evaluate(world: World, policy) -> Evaluation:
    """`run_held_out`, reduced to means."""
    return run_held_out(world, policy).summary()


def random_actions(config: Config, stream: Stream, lanes: int) -> Tensor:
    """Uniform random actions: an index per lane when discrete, else a command in [-1, 1]."""
    if config.actions is ActionMode.DISCRETE:
        return stream.integers((lanes, 1), 0, config.action_count)
    return stream.uniform((lanes, config.grid.dimensions)) * 2.0 - 1.0


class EpisodeLog:
    """Running statistics of training episodes, kept in tensors; `drain` is the one host read."""

    def __init__(self, lanes: int) -> None:
        self.running_return, self.totals = torch.zeros(lanes, 1), torch.zeros(3)

    @torch.no_grad()
    def record(self, step: StepResult) -> None:
        ended = (step.terminated | step.truncated).to(F32)
        running = self.running_return + step.reward
        counts = torch.stack([ended.sum(), step.delivered.to(F32).sum(), (running * ended).sum()])
        self.totals, self.running_return = self.totals + counts, running * (1.0 - ended)

    def drain(self) -> tuple[float, float, float]:
        """`(episodes, delivery_rate, mean_return)` since the last drain, then a reset."""
        episodes, delivered, return_sum = self.totals.tolist()
        self.totals = torch.zeros(3)
        return (
            episodes,
            (delivered / episodes if episodes else 0.0),
            (return_sum / episodes if episodes else 0.0),
        )


# ----------------------------------------------------------------------------------------------
# The optimum (src/rl/optimum.rs and route.rs)
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class References:
    """The best score of every held-out episode, in lane order. `kind` is `exact` (the highest
    expected return of any policy), `reference` (achievable) or `bound` (cannot be beaten)."""

    kind: str
    optimal_return: list[float]  # discounted
    optimal_steps: list[float]  # expected steps until the episode ends
    delivery: list[float]  # probability of delivering: 0 or 1 for a bound


def held_out_starts(world: World) -> tuple[list[list[float]], list[list[float]]]:
    """Start and pickup of the first episode of every held-out lane."""
    environment = Environment(world, EVALUATION_LANES, EVALUATION_SEED)
    return environment.position.tolist(), environment.pickup.tolist()


def cell_index(geometry: Geometry, points: Tensor) -> Tensor:
    """Flat index of the cell containing each point."""
    return geometry.flat_index(torch.floor(points).clamp(min=0).minimum(geometry.last_cell))


def cell_model(world: World) -> tuple[Tensor, Tensor, Tensor, int, Tensor]:
    """The exact transition and reward function of cell motion, built by calling the
    environment's own terrain lookup, forces and wall sliding on every cell and command at once.
    Returns `(outcomes [C, A, C], centers [C, D], effort [C], depot cell, free)`; `outcomes` holds
    the probability of each next cell, slip included. The one random draw, `floor(push + u)`, is a
    step of `floor(push)` or one more with probability `frac(push)` on each axis."""
    config, g = world.config, Geometry.of(world)
    cells, d, actions = config.grid.cells, config.grid.dimensions, config.action_count
    _, strides = axis_rows(config.grid)
    flat = torch.arange(cells, dtype=F32).reshape(cells, 1)
    centers = torch.div(flat, strides, rounding_mode="floor") % g.extents + 0.5
    free = world.walls.reshape(cells) == 0

    positions = centers.repeat_interleave(actions, 0)  # row `cell * actions + action`
    row = g.cell_row(positions)
    wind, _, pushed = forces(config, row, g.commands.repeat(cells, 1))
    push = pushed + wind
    low = torch.floor(push)
    fraction = push - low
    rows = torch.arange(cells * actions)
    base = torch.zeros(cells * actions, cells, dtype=torch.float64)
    for code in range(1 << d):
        bits = torch.tensor([[float((code >> axis) & 1) for axis in range(d)]])
        nxt, _ = g.slide(positions, torch.zeros_like(positions), low + bits)
        chance = torch.where(bits > 0, fraction, 1.0 - fraction).prod(1).double()
        base.index_put_(
            (rows, cell_index(g, nxt)), chance * free.repeat_interleave(actions), accumulate=True
        )

    outcomes = base.reshape(cells, actions, cells)
    slip = config.slip  # with probability `slip` a uniformly random command is applied instead
    outcomes = (1.0 - slip) * outcomes + slip / actions * outcomes.sum(1, keepdim=True)
    effort = row[:, d + 2].reshape(cells, actions)[:, 0].double()
    depot = int(cell_index(g, world.depot)[0])
    return outcomes, centers.double(), effort, depot, free


def solve_cells(world: World, model, pickup: int) -> tuple[Tensor, Tensor, Tensor]:
    """Backward dynamic programming over the age for one pickup cell: expected return, delivery
    probability and steps at age 0 of every `[cell, carrying]` state, under the best policy."""
    outcomes, centers, effort, depot, _ = model
    config = world.config
    cells, gamma = outcomes.shape[0], config.discount
    longest = float(config.grid.max_extent)
    gap = torch.cdist(centers, centers)  # [C, C] distance between cell centers
    cell = torch.arange(cells)
    at_pickup = cell == pickup

    def potential(carry: Tensor) -> Tensor:  # Phi of each cell for a per-cell carry flag
        remaining = torch.where(carry, gap[:, depot], gap[:, pickup] + gap[pickup, depot])
        return -remaining / longest

    plan = []
    for carrying in (False, True):
        delivered = (cell == depot) if carrying else torch.zeros(cells, dtype=torch.bool)
        after_state = (at_pickup | carrying).long()  # carry flag after arriving in each cell
        reward = delivered.double() * DELIVERY_REWARD  # [T] the bonus on arriving at `t`
        reward = reward.reshape(1, cells).repeat(cells, 1)
        if config.reward is RewardMode.DENSE:
            after = torch.where(delivered, 0.0, potential(after_state.bool()))
            before = potential(torch.full((cells,), carrying)).reshape(cells, 1)
            reward = (
                reward
                + gamma * after.reshape(1, cells)
                - before
                - STEP_COST
                - effort.reshape(cells, 1)
            )
        plan.append((delivered, after_state, reward))

    value, delivery, steps = (torch.zeros(cells, 2, dtype=torch.float64) for _ in range(3))
    for _ in range(config.episode_limit):
        fresh = [torch.zeros(cells, 2, dtype=torch.float64) for _ in range(3)]
        for carrying, (delivered, after_state, reward) in enumerate(plan):
            later_value, later_delivery, later_steps = (
                x[cell, after_state] for x in (value, delivery, steps)
            )
            going = (~delivered).double()
            q_value = (
                outcomes * (reward.reshape(cells, 1, cells) + gamma * going * later_value)
            ).sum(2)
            q_delivery = (outcomes * torch.where(delivered, 1.0, later_delivery)).sum(2)
            q_steps = (outcomes * (1.0 + going * later_steps)).sum(2)
            best = q_value.argmax(1, keepdim=True)
            for target, q in zip(fresh, (q_value, q_delivery, q_steps)):
                target[:, carrying] = q.gather(1, best).reshape(cells)
        value, delivery, steps = fresh
    return value, delivery, steps


def cell_optimum(world: World, starts: tuple[list, list]) -> References:
    """The exact optimum of each episode for discrete cell motion (`Kind::Exact`); with
    continuous commands the same table of 2D + 1 commands is only a `reference`."""
    model = cell_model(world)
    g = Geometry.of(world)
    kind = "exact" if world.config.actions is ActionMode.DISCRETE else "reference"
    positions, pickups = (cell_index(g, torch.tensor(points)).tolist() for points in starts)
    solved: dict[int, tuple] = {}
    result = ([], [], [])
    for position, pickup in zip(positions, pickups):
        if pickup not in solved:
            solved[pickup] = solve_cells(world, model, pickup)
        for out, table in zip(result, solved[pickup]):
            out.append(float(table[position, 0]))
    returns, delivery, steps = result  # `solve_cells` returns value, delivery, steps
    return References(kind, returns, steps, delivery)


class Map:
    """The free cells and their moves, shared by the glide bound and the steering policy: for
    each cell, the cells one step can reach and the length of that move in cells. A move changes
    each axis by at most one cell, and every axis that changes must have a free cell alone, or
    the environment's per-axis wall test would cancel it. `pace` is the steps per cell of travel
    at the steady speed a cell's drag, grip and quadratic drag allow, without wind."""

    def __init__(self, world: World) -> None:
        self.grid, config = world.config.grid, world.config
        d = self.grid.dimensions
        self.free = [wall == 0.0 for wall in world.walls.reshape(-1).tolist()]
        self.adjacent = [self._moves(cell) for cell in range(self.grid.cells)]
        self.pace = []
        for row in world.table.tolist():
            drag, grip, speed = row[d], row[d + 1], 0.0
            for _ in range(64):
                raw = speed * (1.0 - drag) - config.quadratic_drag * speed * speed + THRUST * grip
                speed = SPEED_LIMIT * math.tanh(raw / SPEED_LIMIT)
            self.pace.append(1.0 / speed)

    def coordinates(self, cell: int) -> list[int]:
        return [(cell // self.grid.stride(a)) % self.grid.extents[a] for a in range(3)]

    def shifted(self, at: list[int], offsets: list[int]) -> int | None:
        """Flat index of the cell `at + offsets`, when it lies in the grid."""
        cell = 0
        for axis in range(3):
            coordinate = at[axis] + offsets[axis]
            if not 0 <= coordinate < self.grid.extents[axis]:
                return None
            cell += coordinate * self.grid.stride(axis)
        return cell

    def _moves(self, cell: int) -> list[tuple[int, float]]:
        if not self.free[cell]:
            return []
        d, at, moves = self.grid.dimensions, self.coordinates(cell), []
        for code in range(3**d):  # the base-3 digits of `code`, minus one, are the offsets
            offsets = [(code // 3**a) % 3 - 1 if a < d else 0 for a in range(3)]
            nxt = self.shifted(at, offsets)
            moved = sum(1 for offset in offsets if offset != 0)

            def alone_free(axis: int) -> bool:
                alone = [0, 0, 0]
                alone[axis] = offsets[axis]
                step = self.shifted(at, alone)
                return offsets[axis] == 0 or (step is not None and self.free[step])

            if (
                moved
                and nxt is not None
                and self.free[nxt]
                and all(alone_free(a) for a in range(d))
            ):
                moves.append((nxt, math.sqrt(moved)))
        return moves

    def center(self, cell: int) -> list[float]:
        return [coordinate + 0.5 for coordinate in self.coordinates(cell)]

    def cell_of(self, point: list[float]) -> int:
        """The flat index of the cell containing `point`, clamped to the grid."""
        return sum(
            min(max(math.floor(point[a]), 0), self.grid.extents[a] - 1) * self.grid.stride(a)
            for a in range(3)
        )

    def capture_cells(self, point: list[float]) -> list[int]:
        """Free cells that contain a point closer than the capture radius to `point`."""

        def near(cell: int) -> bool:
            center = self.center(cell)
            squares = sum(max(abs(center[a] - point[a]) - 0.5, 0.0) ** 2 for a in range(3))
            return math.sqrt(squares) < CAPTURE_RADIUS

        return [cell for cell in range(len(self.free)) if self.free[cell] and near(cell)]

    def distances(self, sources: list[int], hops: bool) -> list[float]:
        """Shortest distance from the nearest of `sources` to every cell, in moves when `hops`,
        else in steps at each cell's steady pace; infinite when unreachable."""
        best = [math.inf] * len(self.free)
        queue = []
        for source in sources:
            best[source] = 0.0
            heapq.heappush(queue, (0.0, source))
        while queue:
            cost, cell = heapq.heappop(queue)
            if cost > best[cell]:
                continue
            for nxt, length in self.adjacent[cell]:
                step = 1.0 if hops else length * 0.5 * (self.pace[cell] + self.pace[nxt])
                if cost + step < best[nxt]:
                    best[nxt] = cost + step
                    heapq.heappush(queue, (cost + step, nxt))
        return best


def glide_bound(world: World, starts: tuple[list, list]) -> References:
    """The certified upper bound for glide (`Kind::Bound`): the most favorable clipped gust, the
    best drag and grip of any cell, and the fewest steps the walls, the speed limit and the
    capture radius allow. It ignores mud, turning and re-acceleration, so it is loose."""
    config, grid = world.config, world.config.grid
    d, table, limit = grid.dimensions, world.table.tolist(), config.episode_limit
    drag = min([1.0] + [row[d] for row in table])
    grip = max([0.0] + [row[d + 1] for row in table])
    wind = max([0.0] + [abs(value) for row in table for value in row[:d]])
    force = THRUST * grip + config.wind_strength * wind + GUST_CLIP * config.gust

    # The speed update is increasing in the speed, so iterating it from rest bounds every
    # trajectory; a wall only stops one. `reach[t - 1]` is the farthest an axis moves in t steps.
    speed, covered, reach = 0.0, 0.0, []
    for _ in range(limit):
        raw = speed * (1.0 - drag) - config.quadratic_drag * speed * speed + force
        speed = SPEED_LIMIT * math.tanh(raw / SPEED_LIMIT)
        covered += speed
        reach.append(covered)

    def steps_to_cover(gap: float) -> float:
        return next((i + 1 for i, value in enumerate(reach) if value >= gap), len(reach) + 1)

    def longest(source: list[float], target: list[float]) -> float:
        return max(abs(a - b) for a, b in zip(source, target))

    def pad(point: list[float]) -> list[float]:
        return point + [0.0] * (3 - len(point))

    def euclid(source: list[float], target: list[float]) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(source, target)))

    def geometric(count: float) -> float:  # sum_{t < count} discount^t
        return (
            count
            if config.discount == 1.0
            else (1 - config.discount**count) / (1 - config.discount)
        )

    dense = config.reward is RewardMode.DENSE
    the_map, depot = Map(world), pad(world.depot[0].tolist())
    from_depot = the_map.distances(the_map.capture_cells(depot), True)
    result = References("bound", [], [], [])
    for position, pickup in zip(*(list(map(pad, points)) for points in starts)):
        from_start = the_map.distances([the_map.cell_of(position)], True)
        hops = min(
            max(from_start[cell], 1.0) + max(from_depot[cell], 1.0)
            for cell in the_map.capture_cells(pickup)
        )
        to_pickup = steps_to_cover(longest(position, pickup) - CAPTURE_RADIUS)
        carry = (longest(pickup, depot) - 2.0 * CAPTURE_RADIUS) / speed
        steps = max(hops, to_pickup + max(math.ceil(carry - 1e-4), 1.0))

        # The shaping telescopes to the initial remaining distance over the longest axis; the
        # step cost and the discount only lower the return as `steps` grows; effort is dropped.
        progress = (
            (euclid(position, pickup) + euclid(pickup, depot)) / grid.max_extent if dense else 0.0
        )
        undelivered = progress - STEP_COST * geometric(limit) if dense else 0.0
        bound = undelivered
        if steps <= limit:
            upkeep = STEP_COST * geometric(steps) if dense else 0.0
            bound = max(
                DELIVERY_REWARD * config.discount ** (steps - 1.0) + progress - upkeep, undelivered
            )
        result.optimal_return.append(bound)
        result.optimal_steps.append(steps if steps <= limit else float(limit))
        result.delivery.append(float(steps <= limit))
    return result


def reference_policy(world: World):
    """The shortest-path steering policy: it reads the observation (position, vector to the
    target, carry flag), finds the target's cell, and commands a full-thrust push toward the
    neighboring cell that minimizes the distance to it plus that cell's shortest-path distance to
    the target. It sees the same noisy sensor a learner does, so its return in the real
    environment is achievable (a lower bound on the optimum). Discrete: the strongest axis."""
    the_map, config = Map(world), world.config
    d, layout = config.grid.dimensions, config.layout()
    longest, fields = float(config.grid.max_extent), {}

    @torch.no_grad()
    def policy(observation: Tensor) -> Tensor:
        pushes = []
        for row in observation.tolist():
            position = [(row[a] + 1.0) * config.grid.extents[a] / 2.0 for a in range(d)] + [0.0] * (
                3 - d
            )
            target = [
                position[a] + (row[layout.target.start + a] * longest if a < d else 0.0)
                for a in range(3)
            ]
            goal = the_map.cell_of(target)
            if goal not in fields:
                fields[goal] = the_map.distances([goal], False)
            here, field = the_map.cell_of(position), fields[goal]
            pace = the_map.pace[here]

            def cost(cell: int) -> float:
                gap = math.dist(position, the_map.center(cell))
                return gap * pace + field[cell]

            options = [nxt for nxt, _ in the_map.adjacent[here]]
            aim = (
                the_map.center(min(options, key=cost))
                if options and here != goal
                else the_map.center(goal)
            )
            pushes.append([aim[a] - position[a] for a in range(d)])
        push = torch.tensor(pushes)
        if config.actions is ActionMode.CONTINUOUS:
            return push / push.abs().amax(1, keepdim=True).clamp(min=1e-6)
        axis = push.abs().argmax(1)
        negative = push.gather(1, axis.reshape(-1, 1)).reshape(-1) < 0
        return (2 * axis + negative.long()).reshape(-1, 1)

    return policy


@dataclass(frozen=True)
class Comparison:
    """A policy measured against the optimum on the same held-out episodes."""

    evaluation: Evaluation  # the policy's undiscounted means
    kind: str
    policy_return: float  # mean discounted return of the policy ...
    return_error: float  # ... and its standard error over episodes
    optimal_return: float
    regret: float  # optimal_return - policy_return: what the policy leaves on the table
    ratio: float  # mean over solvable episodes of policy return over optimal return
    ratio_error: float
    optimal_delivery: float  # share of episodes the optimum delivers
    optimal_steps: float
    reference_return: float | None  # glide: the reference policy's return (achievable)

    def __str__(self) -> str:
        text = (
            f"policy {self.policy_return:.3f} +- {self.return_error:.3f} | optimum "
            f"{self.optimal_return:.3f} ({self.kind}) | ratio {self.ratio:.3f} +- "
            f"{self.ratio_error:.3f} | delivery {self.evaluation.delivery_rate:.3f} vs "
            f"{self.optimal_delivery:.3f}"
        )
        return (
            text
            if self.reference_return is None
            else f"{text} | reference {self.reference_return:.3f}"
        )


@dataclass
class Target:
    """The best score of every held-out episode, computed once per world; for glide worlds also
    the reference policy's episodes in the real environment (achievable, while the bound is not).
    `Target(world)` takes about a second at most: build it once at startup."""

    references: References
    reference_run: Episodes | None

    def __init__(self, world: World) -> None:
        starts = held_out_starts(world)
        glide = world.config.motion is Motion.GLIDE
        self.references = glide_bound(world, starts) if glide else cell_optimum(world, starts)
        self.reference_run = run_held_out(world, reference_policy(world)) if glide else None

    @property
    def kind(self) -> str:
        return self.references.kind

    def compare(self, episodes: Episodes) -> Comparison:
        """Pairs `episodes` with the references episode by episode."""
        refs = self.references
        policy_return, return_error = mean_and_error(episodes.discounted_returns)
        optimal_return = sum(refs.optimal_return) / len(refs.optimal_return)
        ratios = [
            got / best
            for got, best, delivery in zip(
                episodes.discounted_returns, refs.optimal_return, refs.delivery
            )
            if delivery > 0 and best > 0
        ]
        ratio, ratio_error = mean_and_error(ratios)
        reference = self.reference_run
        return Comparison(
            episodes.summary(),
            refs.kind,
            policy_return,
            return_error,
            optimal_return,
            optimal_return - policy_return,
            ratio,
            ratio_error,
            sum(refs.delivery) / len(refs.delivery),
            sum(refs.optimal_steps) / len(refs.optimal_steps),
            None if reference is None else mean_and_error(reference.discounted_returns)[0],
        )

    def __str__(self) -> str:
        refs = self.references
        count = len(refs.optimal_return)
        text = (
            f"optimum {sum(refs.optimal_return) / count:.3f} ({refs.kind}) | delivery "
            f"{sum(refs.delivery) / count:.3f} | steps {sum(refs.optimal_steps) / count:.1f}"
        )
        if self.reference_run is None:
            return text
        reached, error = mean_and_error(self.reference_run.discounted_returns)
        summary = self.reference_run.summary()
        return (
            f"{text}\nreference policy {reached:.3f} +- {error:.3f} (reference) | delivery "
            f"{summary.delivery_rate:.3f} | steps {summary.mean_steps:.1f}"
        )


def evaluate_against(world: World, target: Target, policy) -> Comparison:
    """`run_held_out` and `Target.compare`: the policy against the optimum on the same episodes."""
    return target.compare(run_held_out(world, policy))


# ----------------------------------------------------------------------------------------------
# The proof and the report (src/rl/proof.rs, src/support/report.rs)
# ----------------------------------------------------------------------------------------------

RATIO_MARGIN = 0.3  # how far the trained ratio must exceed the random and untrained policy's
CURVE_HEADER = "    step   return  optimal  ratio delivery  steps"


def curve_row(step: int, comparison: Comparison) -> str:
    """One learning-curve row, the same in every algorithm program: the step, the mean
    discounted return, the optimal return, the optimality ratio, the delivery rate and the mean
    episode length, all on the held-out episodes."""
    return (
        f"{step:>8} {comparison.policy_return:>8.3f} {comparison.optimal_return:>8.3f} "
        f"{comparison.ratio:>6.3f} {comparison.evaluation.delivery_rate:>8.3f} "
        f"{comparison.evaluation.mean_steps:>6.1f}"
    )


def ensure(condition: bool, statement: str) -> None:
    """Raises SystemExit (exit code 1) unless `condition` holds (`ensure` of the Rust harness)."""
    if not condition:
        raise SystemExit(f"check failed: {statement}")


def ensure_near_optimum(
    trained: Comparison, references: tuple[Comparison, Comparison], floor: float
) -> None:
    """The standard final check: the trained policy reaches an optimality ratio of at least
    `floor` on the held-out episodes and beats both references (random and untrained, compared
    on the same episodes) by `RATIO_MARGIN` in ratio and by delivery rate."""
    beaten = all(
        trained.ratio >= other.ratio + RATIO_MARGIN
        and trained.evaluation.delivery_rate > other.evaluation.delivery_rate
        for other in references
    )
    ensure(
        trained.ratio >= floor and beaten,
        f"the trained policy did not learn: held-out optimality ratio {trained.ratio:.3f} must "
        f"reach {floor} and exceed random {references[0].ratio:.3f} and untrained "
        f"{references[1].ratio:.3f} by {RATIO_MARGIN}, with a higher delivery rate",
    )


def host_line(started: float) -> str:
    """`host: elapsed 3m12s, torch 2.14.0 on cpu`: both numbers depend on the machine and build.
    `started` is a `time.perf_counter()` value."""
    seconds = int(time.perf_counter() - started)
    return f"host: elapsed {seconds // 60}m{seconds % 60}s, torch {torch.__version__} on cpu"


@dataclass
class Report:
    """Prints each line once and keeps it for `summary.txt`; collects the metric series."""

    lines: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=lambda: ["series,step,value"])

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def metric(self, series: str, step: int, value: float) -> None:
        ensure(math.isfinite(value), f"metric {series} at step {step} is not finite")
        self.metrics.append(f"{series},{step},{value}")

    def record_comparison(self, step: int, comparison: Comparison) -> None:
        """Adds the held-out series of `comparison` at `step` (`record_comparison`)."""
        series = {
            "held_out_return": comparison.evaluation.mean_return,
            "held_out_delivery": comparison.evaluation.delivery_rate,
            "held_out_discounted_return": comparison.policy_return,
            "optimal_return": comparison.optimal_return,
            "optimality_ratio": comparison.ratio,
            "regret": comparison.regret,
        }
        for name, value in series.items():
            self.metric(name, step, value)

    def finish(self, directory: Path) -> None:
        """Writes `summary.txt`, and `metrics.csv` when at least one point was recorded."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text("\n".join(self.lines) + "\n")
        if len(self.metrics) > 1:
            (directory / "metrics.csv").write_text("\n".join(self.metrics) + "\n")
