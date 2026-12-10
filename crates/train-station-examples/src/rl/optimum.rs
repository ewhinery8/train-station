//! The best possible score of the find-and-deliver world, so a learner's score has a scale.
//!
//! The optimum is computed for an oracle that sees the true state (not the noisy sensor) on the
//! held-out start and pickup draws of [`held_out_starts`], under the environment's own dynamics,
//! reward, discount, episode limit and termination on delivery. What "optimal" means depends on
//! the motion, and every [`Reference`] says which it is with its [`Kind`]:
//!
//! * `Motion::Cell` with discrete actions is a finite chain: the state is the cell and the carry
//!   flag, and the transitions (terrain grip, wind, wall sliding and the `slip` of a random
//!   command) are enumerated exactly. Backward dynamic programming over the age gives the
//!   highest expected discounted return of any policy, [`Kind::Exact`], with the delivery
//!   probability and the expected episode length of that policy. Cell motion with continuous
//!   commands uses the same table of the `2D + 1` commands, so it is only a [`Kind::Reference`]:
//!   achievable, not certified.
//! * `Motion::Glide` has a continuous state, so no exact optimum is computed. [`Kind::Bound`] is
//!   an upper bound on the expected return of any policy, proved for every realization of the
//!   noise: it grants the most favorable disturbance (the strongest clipped gust, the best drag
//!   and grip of any cell), lets every step move as far as the speed update allows from rest, and counts the fewest steps that the walls, the speed and
//!   the capture radius permit. It ignores mud, turning and re-acceleration, so it is loose.
//!   [`reference_policy`] is an achievable policy (shortest-path steering) run in the real noisy
//!   environment; its measured return is a lower bound on the optimum. The truth lies between.
//!
//! An episode that cannot be delivered within the limit even optimally has delivery 0 and, in
//! Sparse mode, return 0. Every function is deterministic. [`optimum_for`] on the 128 held-out
//! episodes takes milliseconds for cell motion and about a second for glide, so a program builds
//! a [`crate::rl::evaluation::Target`] once at startup.
use std::collections::HashMap;
use std::fmt;

use train_station::{Tensor, TensorError, no_grad};

use crate::ExampleError;
use crate::rl::config::{ActionMode, Config, EVALUATION_SEED, GUST_CLIP, Grid, Motion, RewardMode};
use crate::rl::env::{
    CAPTURE_RADIUS, DELIVERY_REWARD, Environment, SPEED_LIMIT, STEP_COST, THRUST,
};
use crate::rl::evaluation::EVALUATION_LANES;
use crate::rl::geometry::{Constants, floor, forces};
pub use crate::rl::route::reference_policy;
use crate::rl::route::{Map, cell_of, distance, padded};
use crate::rl::world::{World, command_table};

/// How a [`Reference`] relates to the true optimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// The highest expected return of any policy.
    Exact,
    /// Achievable by a policy, so a lower bound on the optimum.
    Reference,
    /// Cannot be beaten, so an upper bound on the optimum.
    Bound,
}

impl fmt::Display for Kind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Exact => "exact",
            Self::Reference => "reference",
            Self::Bound => "bound",
        })
    }
}

/// What one episode draws at reset: the start position and the pickup point (cell centers).
/// The depot is fixed by the world. Unused axes are 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    pub position: [f32; 3],
    pub pickup: [f32; 3],
}

/// The best score of one episode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reference {
    pub kind: Kind,
    /// Discounted return: the optimum for [`Kind::Exact`], an upper bound for [`Kind::Bound`].
    pub optimal_return: f32,
    /// Expected steps until the episode ends; the episode limit when it cannot be delivered.
    pub optimal_steps: f32,
    /// Probability of delivering: 0 or 1 for a bound, the optimal policy's own for exact.
    pub delivery: f32,
}

/// The start and pickup draws of the first episode of every held-out lane, in lane order: the
/// episodes [`crate::rl::evaluation::run_held_out`] plays.
pub fn held_out_starts(world: &World) -> Result<Vec<Start>, TensorError> {
    let environment = Environment::new(world, EVALUATION_LANES, EVALUATION_SEED)?;
    let (position, pickup, _, _) = environment.state();
    let axes = world.config().grid.dimensions();
    let (position, pickup) = (position.to_vec::<f32>()?, pickup.to_vec::<f32>()?);
    Ok(position
        .chunks(axes)
        .zip(pickup.chunks(axes))
        .map(|(position, pickup)| Start {
            position: padded(position),
            pickup: padded(pickup),
        })
        .collect())
}

/// The best score of every episode in `starts`, from the exact dynamic program for cell motion
/// and the certified bound for glide.
pub fn optimum_for(world: &World, starts: &[Start]) -> Result<Vec<Reference>, ExampleError> {
    match world.config().motion {
        Motion::Cell => cell_optimum(world, starts),
        Motion::Glide => glide_bound(world, starts),
    }
}

/// Mean of the optimal returns.
pub fn mean_optimal_return(references: &[Reference]) -> f32 {
    mean(references, |reference| reference.optimal_return)
}

/// Mean of the expected episode lengths.
pub fn mean_optimal_steps(references: &[Reference]) -> f32 {
    mean(references, |reference| reference.optimal_steps)
}

/// Mean delivery probability: the share of episodes an optimal policy delivers.
pub fn solvable_fraction(references: &[Reference]) -> f32 {
    mean(references, |reference| reference.delivery)
}

fn mean(references: &[Reference], value: impl Fn(&Reference) -> f32) -> f32 {
    references.iter().map(value).sum::<f32>() / references.len().max(1) as f32
}

/// The exact transition and reward function of cell motion, built by calling the environment's
/// own terrain lookup, forces and wall sliding on every cell and command at once. The one
/// quantity the environment draws at random, `floor(push + u)`, is a step of `floor(push)` or one
/// more with probability `frac(push)` on each axis.
#[derive(Clone, Debug)]
pub struct CellModel {
    config: Config,
    centers: Vec<[f32; 3]>,
    grid: Grid,
    depot: usize,
    /// `[cell * actions + action]`: probability and next cell of every outcome, slip included.
    outcomes: Vec<Vec<(f32, usize)>>,
    /// Terrain effort charged by a step that starts in each cell.
    effort: Vec<f32>,
}

impl CellModel {
    pub fn new(world: &World) -> Result<Self, ExampleError> {
        let _guard = no_grad();
        let config = world.config();
        let (grid, map) = (config.grid, Map::new(world)?);
        let (axes, cells, actions) = (grid.dimensions(), grid.cells(), config.action_count());

        let table = command_table(&grid)?.to_vec::<f32>()?;
        let mut positions = Vec::new();
        let mut commands = Vec::new();
        for cell in 0..cells {
            for action in 0..actions {
                positions.extend_from_slice(&map.center(cell)[..axes]);
                commands.extend_from_slice(&table[action * axes..(action + 1) * axes]);
            }
        }
        let shape = [cells * actions, axes];
        let positions = Tensor::from_slice(&positions)?.reshape(&shape)?;
        let commands = Tensor::from_slice(&commands)?.reshape(&shape)?;

        let constants = Constants::new(world)?;
        let row = constants.cell_row(&positions)?;
        let (wind, _, pushed) = forces(&config, &row, &commands)?;
        let push = pushed.add(&wind)?;
        let low = floor(&push)?;
        let fraction = push.sub(&low)?.to_vec::<f32>()?;

        let mut base = vec![Vec::new(); cells * actions];
        let still = Tensor::zeros(&shape)?;
        for code in 0..1usize << axes {
            let bits: Vec<f32> = (0..axes).map(|axis| ((code >> axis) & 1) as f32).collect();
            let step = Tensor::from_slice(&bits)?.reshape(&[1, axes])?;
            let (next, _) = constants.slide((&positions, &still), &low.add(&step)?)?;
            for (index, next) in next.to_vec::<f32>()?.chunks(axes).enumerate() {
                let chance: f32 = (0..axes)
                    .map(|axis| fraction[index * axes + axis])
                    .zip(&bits)
                    .map(|(fraction, &bit)| if bit > 0.0 { fraction } else { 1.0 - fraction })
                    .product();
                if chance > 0.0 && map.free[index / actions] {
                    base[index].push((chance, map.cell_of(padded(next))));
                }
            }
        }

        let effort = row.narrow(1, axes as i64 + 2, 1)?.to_vec::<f32>()?;
        Ok(Self {
            config,
            centers: (0..cells).map(|cell| map.center(cell)).collect(),
            grid,
            depot: map.cell_of(padded(&world.depot().to_vec::<f32>()?)),
            outcomes: with_slip(&base, actions, config.slip),
            effort: effort.chunks(actions).map(|rows| rows[0]).collect(),
        })
    }

    /// Commands the model plans over: the `2D + 1` of the discrete table.
    pub const fn actions(&self) -> usize {
        self.config.action_count()
    }

    /// Probability and next cell of every outcome of `action` in `cell`.
    pub fn outcomes(&self, cell: usize, action: usize) -> &[(f32, usize)] {
        &self.outcomes[cell * self.actions() + action]
    }

    /// Flat index of the cell containing `point`.
    pub fn cell_of(&self, point: [f32; 3]) -> usize {
        cell_of(&self.grid, point)
    }

    /// The environment's reward for moving from `cell` to `target` with this episode's `pickup`
    /// cell, as `(pickup, cell, carrying)`: the delivery bonus and, in Dense mode, the progress term, the
    /// step cost and the effort of the cell the step started in.
    pub fn reward(&self, (pickup, cell, carrying): (usize, usize, bool), target: usize) -> f32 {
        let delivered = carrying && target == self.depot;
        let bonus = if delivered { DELIVERY_REWARD } else { 0.0 };
        if self.config.reward == RewardMode::Sparse {
            return bonus;
        }
        let after = if delivered {
            0.0
        } else {
            self.potential(pickup, (target, carrying || target == pickup))
        };
        let before = self.potential(pickup, (cell, carrying));
        bonus + self.config.discount * after - before - STEP_COST - self.effort[cell]
    }

    /// `Phi`: minus the remaining distance over the longest axis.
    fn potential(&self, pickup: usize, (cell, carrying): (usize, bool)) -> f32 {
        let gap = |from: usize, to: usize| distance(self.centers[from], self.centers[to]);
        let remaining = if carrying {
            gap(cell, self.depot)
        } else {
            gap(cell, pickup) + gap(pickup, self.depot)
        };
        -remaining / self.grid.max_extent() as f32
    }
}

/// Mixes each action's outcomes with the slip: with probability `slip` a uniformly random
/// command is applied instead.
fn with_slip(base: &[Vec<(f32, usize)>], actions: usize, slip: f32) -> Vec<Vec<(f32, usize)>> {
    base.chunks(actions)
        .flat_map(|cell| {
            (0..actions).map(|action| {
                let mut mixed: HashMap<usize, f32> = HashMap::new();
                for (other, outcomes) in cell.iter().enumerate() {
                    let weight =
                        if other == action { 1.0 - slip } else { 0.0 } + slip / actions as f32;
                    for &(chance, target) in outcomes {
                        *mixed.entry(target).or_default() += weight * chance;
                    }
                }
                let mut merged: Vec<(f32, usize)> = mixed
                    .into_iter()
                    .map(|(target, chance)| (chance, target))
                    .collect();
                merged.sort_by_key(|&(_, target)| target);
                merged
            })
        })
        .collect()
}

/// Values at one age for every `(cell, carrying)` state, at index `2 cell + carrying`.
#[derive(Clone)]
struct Solution {
    value: Vec<f32>,
    delivery: Vec<f32>,
    steps: Vec<f32>,
}

impl Solution {
    fn zero(states: usize) -> Self {
        Self {
            value: vec![0.0; states],
            delivery: vec![0.0; states],
            steps: vec![0.0; states],
        }
    }
}

/// One step of the backup: the expected `(return, delivery probability, steps)` of taking
/// `action` in `state` and then following `later`, the solution one age on.
fn backup(
    model: &CellModel,
    (pickup, later): (usize, &Solution),
    (cell, carrying, action): (usize, bool, usize),
) -> (f32, f32, f32) {
    let (mut value, mut delivery, mut steps) = (0.0, 0.0, 0.0);
    for &(chance, target) in model.outcomes(cell, action) {
        let delivered = carrying && target == model.depot;
        let going = if delivered { 0.0 } else { 1.0 };
        let after = 2 * target + usize::from(carrying || target == pickup);
        let reward = model.reward((pickup, cell, carrying), target);
        value += chance * (reward + model.config.discount * going * later.value[after]);
        delivery += chance
            * if delivered {
                1.0
            } else {
                later.delivery[after]
            };
        steps += chance * (1.0 + going * later.steps[after]);
    }
    (value, delivery, steps)
}

/// Backward dynamic programming over the age for one pickup cell: the solution at age 0.
fn solve(model: &CellModel, pickup: usize) -> Solution {
    let mut later = Solution::zero(2 * model.centers.len());
    for _ in 0..model.config.episode_limit {
        let mut now = later.clone();
        for cell in (0..model.centers.len()).filter(|&cell| !model.outcomes(cell, 0).is_empty()) {
            for carrying in [false, true] {
                let best = (0..model.actions())
                    .map(|action| backup(model, (pickup, &later), (cell, carrying, action)))
                    .reduce(|best, other| if other.0 > best.0 { other } else { best })
                    .unwrap_or_default();
                let at = 2 * cell + usize::from(carrying);
                (now.value[at], now.delivery[at], now.steps[at]) = best;
            }
        }
        later = now;
    }
    later
}

fn cell_optimum(world: &World, starts: &[Start]) -> Result<Vec<Reference>, ExampleError> {
    let model = CellModel::new(world)?;
    let kind = match world.config().actions {
        ActionMode::Discrete => Kind::Exact,
        ActionMode::Continuous => Kind::Reference,
    };
    let mut solved: HashMap<usize, Solution> = HashMap::new();
    Ok(starts
        .iter()
        .map(|start| {
            let pickup = model.cell_of(start.pickup);
            let solution = solved
                .entry(pickup)
                .or_insert_with(|| solve(&model, pickup));
            let at = 2 * model.cell_of(start.position);
            Reference {
                kind,
                optimal_return: solution.value[at],
                optimal_steps: solution.steps[at],
                delivery: solution.delivery[at],
            }
        })
        .collect())
}

/// The fastest motion any disturbance allows: the per-step speed and the distance covered from
/// rest, on every axis, with the most favorable drag, grip, wind and gust.
struct Speed {
    /// `reach[t - 1]` is the farthest an axis can move in `t` steps from rest.
    reach: Vec<f32>,
    /// No step moves an axis farther than this.
    top: f32,
}

impl Speed {
    fn new(world: &World) -> Result<Self, TensorError> {
        let config = world.config();
        let axes = config.grid.dimensions();
        let table = world.table().to_vec::<f32>()?;
        let rows = table.chunks(axes + 3);
        let drag = rows.clone().map(|row| row[axes]).fold(1.0, f32::min);
        let grip = rows.clone().map(|row| row[axes + 1]).fold(0.0, f32::max);
        let wind = rows
            .flat_map(|row| row[..axes].iter().map(|value| value.abs()))
            .fold(0.0, f32::max);
        let force = THRUST * grip + config.wind_strength * wind + GUST_CLIP * config.gust;

        // The speed update is increasing in the speed (`MAXIMUM_QUADRATIC_DRAG` guarantees it),
        // so iterating it from rest bounds every trajectory; a wall only stops one.
        let (mut speed, mut covered) = (0.0f32, 0.0f32);
        let mut reach = Vec::new();
        for _ in 0..config.episode_limit {
            let raw = speed * (1.0 - drag) - config.quadratic_drag * speed * speed + force;
            speed = SPEED_LIMIT * (raw / SPEED_LIMIT).tanh();
            covered += speed;
            reach.push(covered);
        }
        Ok(Self { reach, top: speed })
    }

    /// Fewest steps, at least one, that cover `gap` from rest; one past the limit if none do.
    fn steps_to_cover(&self, gap: f32) -> f32 {
        let enough = self.reach.iter().position(|&covered| covered >= gap);
        enough.map_or(self.reach.len() + 1, |index| index + 1) as f32
    }
}

/// Fewest steps to deliver: the larger of the hop count through the free cells and the time the
/// speed limit needs, with one step to pick up and one more to deliver at the least.
fn fewest_steps(
    map: &Map,
    (speed, from_depot): (&Speed, &[f32]),
    (start, depot): (&Start, [f32; 3]),
) -> f32 {
    let from_start = map.distances(&[map.cell_of(start.position)], true);
    let hops = map
        .capture_cells(start.pickup)
        .into_iter()
        .map(|cell| from_start[cell].max(1.0) + from_depot[cell].max(1.0))
        .fold(f32::INFINITY, f32::min);

    let longest = |from: [f32; 3], to: [f32; 3]| {
        (0..3)
            .map(|axis| (from[axis] - to[axis]).abs())
            .fold(0.0, f32::max)
    };
    let to_pickup = speed.steps_to_cover(longest(start.position, start.pickup) - CAPTURE_RADIUS);
    let carry = (longest(start.pickup, depot) - 2.0 * CAPTURE_RADIUS) / speed.top;
    let travel = to_pickup + (carry - 1e-4).ceil().max(1.0);
    hops.max(travel)
}

/// `sum_{t < count} discount^t`.
fn geometric(discount: f32, count: f32) -> f32 {
    if discount == 1.0 {
        count
    } else {
        (1.0 - discount.powf(count)) / (1.0 - discount)
    }
}

/// The largest return of an episode that delivers on step `steps`, or never. The shaping term
/// telescopes to the initial remaining distance `gap` over the longest axis; the step cost and
/// the discount only lower the return as `steps` grows, and the effort is dropped.
fn return_bound(config: &Config, (steps, gap): (f32, f32)) -> f32 {
    let dense = config.reward == RewardMode::Dense;
    let limit = config.episode_limit as f32;
    let upkeep = |count: f32| {
        if dense {
            STEP_COST * geometric(config.discount, count)
        } else {
            0.0
        }
    };
    let progress = if dense { gap } else { 0.0 };
    let undelivered = if dense { progress - upkeep(limit) } else { 0.0 };
    if steps > limit {
        return undelivered;
    }
    let delivered = DELIVERY_REWARD * config.discount.powf(steps - 1.0) + progress - upkeep(steps);
    delivered.max(undelivered)
}

fn glide_bound(world: &World, starts: &[Start]) -> Result<Vec<Reference>, ExampleError> {
    let config = world.config();
    let map = Map::new(world)?;
    let speed = Speed::new(world)?;
    let depot = padded(&world.depot().to_vec::<f32>()?);
    let from_depot = map.distances(&map.capture_cells(depot), true);
    let longest_axis = config.grid.max_extent() as f32;
    let limit = config.episode_limit as f32;

    Ok(starts
        .iter()
        .map(|start| {
            let steps = fewest_steps(&map, (&speed, &from_depot), (start, depot));
            let remaining = distance(start.position, start.pickup) + distance(start.pickup, depot);
            let solvable = steps <= limit;
            Reference {
                kind: Kind::Bound,
                optimal_return: return_bound(&config, (steps, remaining / longest_axis)),
                optimal_steps: if solvable { steps } else { limit },
                delivery: f32::from(u8::from(solvable)),
            }
        })
        .collect())
}
