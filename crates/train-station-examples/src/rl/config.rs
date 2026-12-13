//! What a find-and-deliver world is made of: its grid, motion, control mode, reward mode and
//! the three named presets the tutorial programs share.
use std::fmt;
use std::ops::Range;

use crate::ExampleError;

/// Seed of the one world every run of a program trains in.
pub const WORLD_SEED: u64 = 7;
/// Seed of the held-out evaluation episodes. Training seeds never reach it.
pub const EVALUATION_SEED: u64 = 1_000_003;

/// Gusts are clipped at this many standard deviations, so the disturbance is bounded and the
/// optimum can name its most favorable case.
pub const GUST_CLIP: f32 = 2.0;
/// The largest `quadratic_drag`: with the roughest terrain's drag of 0.5 it keeps the drag from
/// reversing the motion and keeps the speed update monotone in the speed.
pub const MAXIMUM_QUADRATIC_DRAG: f32 = 0.4;

/// Cell counts are exact in F32 below this bound, which keeps flat indices integral.
const MAXIMUM_CELLS: usize = 1 << 20;

/// A rectangular grid of two or three dimensions. A plane has depth 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grid {
    extents: [usize; 3],
    dimensions: usize,
}

impl Grid {
    #[inline]
    pub const fn plane(width: usize, height: usize) -> Self {
        Self {
            extents: [width, height, 1],
            dimensions: 2,
        }
    }

    #[inline]
    pub const fn volume(width: usize, height: usize, depth: usize) -> Self {
        Self {
            extents: [width, height, depth],
            dimensions: 3,
        }
    }

    #[inline]
    pub const fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Cells along `axis`, where axis 0 is x, 1 is y and 2 is z.
    #[inline]
    pub const fn extent(&self, axis: usize) -> usize {
        self.extents[axis]
    }

    #[inline]
    pub const fn cells(&self) -> usize {
        self.extents[0] * self.extents[1] * self.extents[2]
    }

    #[inline]
    pub const fn max_extent(&self) -> usize {
        let mut largest = self.extents[0];
        if self.extents[1] > largest {
            largest = self.extents[1];
        }
        if self.extents[2] > largest {
            largest = self.extents[2];
        }
        largest
    }

    /// Flat index step of `axis`: a cell is `x + X * (y + Y * z)`.
    #[inline]
    pub const fn stride(&self, axis: usize) -> usize {
        match axis {
            0 => 1,
            1 => self.extents[0],
            _ => self.extents[0] * self.extents[1],
        }
    }
}

/// How the agent moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Motion {
    /// Integer cell moves with no inertia.
    Cell,
    /// A continuous position and velocity inside the grid, with inertia.
    Glide,
}

/// How the policy commands the agent, independent of [`Motion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActionMode {
    /// One I64 index into the 2D+1 commands: +x, -x, +y, -y, ..., stay.
    Discrete,
    /// One F32 command per axis, clamped to `[-1, 1]`.
    Continuous,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RewardMode {
    /// Only the delivery bonus.
    Sparse,
    /// The bonus, a potential-based progress term, a step cost and a terrain effort cost.
    Dense,
}

/// Everything that defines a world and its episodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub grid: Grid,
    pub motion: Motion,
    pub actions: ActionMode,
    pub reward: RewardMode,
    /// Chance that a pillar-lattice cell is a wall.
    pub wall_probability: f32,
    /// About this fraction of the map is covered by rough bands, in `[0, 1]`.
    pub rough_fraction: f32,
    /// Force scale of the wind in cells per step squared; 0 means calm.
    pub wind_strength: f32,
    pub episode_limit: u32,
    /// The one gamma: the learners and the shaping term both read it.
    pub discount: f32,
    /// Chance per step that the commanded move is replaced by a random one of the `2D + 1`
    /// commands, like a slippery floor or a faulty actuator; 0 means exact control.
    pub slip: f32,
    /// Glide only: standard deviation, in cells per step squared, of a gust added to the wind
    /// force every step and clipped at [`GUST_CLIP`] deviations; 0 means no gusts.
    pub gust: f32,
    /// Standard deviation, in cells, of Gaussian noise on the observed position and on the vector
    /// to the target derived from it. The simulated state stays exact; 0 means a perfect sensor.
    pub sensor: f32,
    /// Glide only: coefficient `q` of the extra drag `-q v |v|` that grows with speed, on top of
    /// the terrain's linear drag; 0 means linear drag only.
    pub quadratic_drag: f32,
}

/// Where each part of an observation row sits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ObservationLayout {
    pub position: Range<usize>,
    /// Present for [`Motion::Glide`] only.
    pub velocity: Option<Range<usize>>,
    pub target: Range<usize>,
    pub carrying: usize,
    pub wind: Range<usize>,
    pub grip: usize,
    /// One flag per axis neighbor of the current cell: +x, -x, +y, -y, ...
    pub blocked: Range<usize>,
}

impl Config {
    /// 5D+2 features for [`Motion::Cell`] and 6D+2 for [`Motion::Glide`].
    #[inline]
    pub const fn observation_size(&self) -> usize {
        let dimensions = self.grid.dimensions();
        match self.motion {
            Motion::Cell => 5 * dimensions + 2,
            Motion::Glide => 6 * dimensions + 2,
        }
    }

    /// Discrete commands: two per axis and one that stays put.
    #[inline]
    pub const fn action_count(&self) -> usize {
        2 * self.grid.dimensions() + 1
    }

    /// Columns of one action: 1 for an index, D for a command vector.
    #[inline]
    pub const fn action_width(&self) -> usize {
        match self.actions {
            ActionMode::Discrete => 1,
            ActionMode::Continuous => self.grid.dimensions(),
        }
    }

    /// The same world with every disturbance off: no slip, gusts or sensor noise, and linear drag
    /// only. Its dynamics are the ones the environment started from, and cell motion in it is
    /// deterministic wherever the grip is 1.
    #[inline]
    pub const fn calm(self) -> Self {
        Self {
            slip: 0.0,
            gust: 0.0,
            sensor: 0.0,
            quadratic_drag: 0.0,
            ..self
        }
    }

    pub fn layout(&self) -> ObservationLayout {
        let dimensions = self.grid.dimensions();
        let (velocity, target_start) = match self.motion {
            Motion::Cell => (None, dimensions),
            Motion::Glide => (Some(dimensions..2 * dimensions), 2 * dimensions),
        };
        let carrying = target_start + dimensions;
        let wind_start = carrying + 1;
        let grip = wind_start + dimensions;

        ObservationLayout {
            position: 0..dimensions,
            velocity,
            target: target_start..carrying,
            carrying,
            wind: wind_start..grip,
            grip,
            blocked: grip + 1..grip + 1 + 2 * dimensions,
        }
    }

    /// Rejects a configuration no world can be generated from. At least two cells guarantee at
    /// least two free ones, because pillars need an odd coordinate on every axis and so never
    /// exceed a quarter of the cells.
    pub fn validate(&self) -> Result<(), ExampleError> {
        let fraction = |value: f32| (0.0..=1.0).contains(&value);
        let reasons = [
            (self.grid.cells() < 2, "the grid needs at least 2 cells"),
            (
                self.grid.cells() > MAXIMUM_CELLS,
                "the grid has more than 2^20 cells",
            ),
            (
                !fraction(self.wall_probability),
                "wall_probability is outside [0, 1]",
            ),
            (
                !fraction(self.rough_fraction),
                "rough_fraction is outside [0, 1]",
            ),
            (
                !(self.wind_strength.is_finite() && self.wind_strength >= 0.0),
                "wind_strength must be finite and not negative",
            ),
            (self.episode_limit == 0, "episode_limit must be at least 1"),
            (!fraction(self.slip), "slip is outside [0, 1]"),
            (
                !(self.gust.is_finite() && self.gust >= 0.0),
                "gust must be finite and not negative",
            ),
            (
                !(self.sensor.is_finite() && self.sensor >= 0.0),
                "sensor must be finite and not negative",
            ),
            (
                !(0.0..=MAXIMUM_QUADRATIC_DRAG).contains(&self.quadratic_drag),
                "quadratic_drag is outside [0, 0.4]",
            ),
            (
                !(self.discount > 0.0 && self.discount <= 1.0),
                "discount must lie in (0, 1]",
            ),
        ];

        match reasons.iter().find(|(failed, _)| *failed) {
            Some((_, reason)) => Err(ExampleError::Check(format!("invalid world: {reason}"))),
            None => Ok(()),
        }
    }
}

/// The three worlds the tutorials use, from a 5x5 plane to a 6x6x4 volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Preset {
    Tiny,
    Small,
    Volume,
}

impl Preset {
    pub const ALL: [Self; 3] = [Self::Tiny, Self::Small, Self::Volume];

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Small => "small",
            Self::Volume => "volume",
        }
    }

    pub fn parse(name: &str) -> Result<Self, ExampleError> {
        Self::ALL
            .into_iter()
            .find(|preset| preset.name() == name)
            .ok_or_else(|| {
                ExampleError::Argument(format!("`{name}` is not a preset (tiny, small, volume)"))
            })
    }

    /// The preset's default configuration; programs override `actions` as they need.
    pub const fn config(self) -> Config {
        match self {
            Self::Tiny => Config {
                grid: Grid::plane(5, 5),
                motion: Motion::Cell,
                actions: ActionMode::Discrete,
                reward: RewardMode::Sparse,
                wall_probability: 0.5,
                rough_fraction: 0.4,
                wind_strength: 0.0,
                episode_limit: 30,
                discount: 0.97,
                slip: 0.3,
                gust: 0.0,
                sensor: 0.7,
                quadratic_drag: 0.0,
            },
            Self::Small => Config {
                grid: Grid::plane(10, 10),
                motion: Motion::Glide,
                actions: ActionMode::Continuous,
                reward: RewardMode::Dense,
                wall_probability: 0.6,
                rough_fraction: 0.0,
                wind_strength: 0.06,
                episode_limit: 100,
                discount: 0.99,
                slip: 0.1,
                gust: 0.04,
                sensor: 0.3,
                quadratic_drag: 0.3,
            },
            Self::Volume => Config {
                grid: Grid::volume(6, 6, 4),
                motion: Motion::Glide,
                actions: ActionMode::Continuous,
                reward: RewardMode::Dense,
                wall_probability: 0.5,
                rough_fraction: 0.25,
                wind_strength: 0.05,
                episode_limit: 150,
                discount: 0.99,
                slip: 0.1,
                gust: 0.03,
                sensor: 0.2,
                quadratic_drag: 0.4,
            },
        }
    }
}

impl fmt::Display for Preset {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}
