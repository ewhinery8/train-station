//! A batch of independent lanes playing one world, written entirely in Tensor operations.
//!
//! Each lane finds a pickup point, carries the load to the depot and starts a new episode. One
//! step, in this order: command, move (with terrain and wind) with per-axis wall sliding,
//! events, boundaries, reward, observation and reset. Everything runs under `no_grad`, and each step
//! ends by evaluating the state and the outputs, so the deferred history never outgrows a step.
//!
//! Glide motion, with the terrain's drag and grip and the world's wind at the current cell, a
//! gust `g` (clipped normal noise) and the speed-squared drag `q`:
//!
//! ```text
//! raw = v (1 - drag) - q v |v| + THRUST command grip + wind_strength wind + g
//! v'  = SPEED_LIMIT tanh(raw / SPEED_LIMIT)        p' = p + v'
//! ```
//!
//! With `slip` the commanded move is first replaced, with that probability, by a random one of the
//! `2D + 1` commands. With `sensor` the observed position carries Gaussian noise; the state is
//! exact. Every random draw comes from the one counter-based stream and a draw happens only when
//! its element is on, so a seed fixes a run and a calm world draws nothing extra.
//!
//! Cell motion moves by `floor(command grip + wind_strength wind + u)` with `u` uniform in
//! `[0, 1)`, so the expected move is the unrounded value. Walls are resolved per axis: an axis
//! whose new cell is a wall or off the grid is cancelled (and, in Glide, loses its velocity)
//! while the other axes still move, so a lane slides along a wall. If the surviving axes meet at
//! a wall corner the whole move is cancelled and the lane stops. `terminated` is a delivery and
//! `truncated` is the time limit; both can be set on one step, and learners treat that as
//! terminated. A lane that ended is reset in the same call, and every lane draws fresh episode
//! indices every step, so the stream advances by the same count whether or not a lane ended.
use train_station::{F32_DTYPE, I64_DTYPE, IntegerRange, Tensor, TensorError, no_grad};

use crate::ExampleError;
use crate::data::Stream;
use crate::rl::config::{ActionMode, Config, GUST_CLIP, Motion, RewardMode};
use crate::rl::geometry::{Constants, distance, forces};
use crate::rl::world::World;

pub use crate::rl::geometry::floor;

/// Velocity change per step at full command and full grip, in cells per step.
pub const THRUST: f32 = 0.25;
/// Glide speed saturates smoothly at this many cells per step.
pub const SPEED_LIMIT: f32 = 1.0;
/// Distance at which a point counts as reached. It is below the 1.0 between adjacent cell
/// centers, so Cell motion behaves as cell equality, and above half of one full-speed step.
pub const CAPTURE_RADIUS: f32 = 0.75;
pub const DELIVERY_REWARD: f32 = 1.0;
/// Dense mode only: charged every step, so a slow delivery is worse than a fast one.
pub const STEP_COST: f32 = 0.01;

/// Everything one [`Environment::step`] returns, all detached.
#[derive(Clone, Debug)]
pub struct StepResult {
    /// `[N, O]` observation after the transition and before any reset.
    pub final_observation: Tensor,
    /// `[N, 1]` F32.
    pub reward: Tensor,
    /// `[N, 1]` Bool: the lane delivered.
    pub terminated: Tensor,
    /// `[N, 1]` Bool: the lane reached the time limit.
    pub truncated: Tensor,
    /// `[N, 1]` Bool: the same mask as `terminated`, named for statistics.
    pub delivered: Tensor,
    /// `[N, O]` observation the next step starts from; a lane that ended shows its new episode.
    pub next_observation: Tensor,
    /// `[N, 1]` F32 progress term `gamma Phi(s') - Phi(s)` of the Dense reward; zero in Sparse.
    pub shaping: Tensor,
    /// `[N, 1]` F32 `Phi(s')` of the final state, zero on a delivery; zero in Sparse.
    pub potential: Tensor,
}

/// Batched state of `lanes` episodes in one world.
#[derive(Debug)]
pub struct Environment {
    world: World,
    lanes: usize,
    /// `[N, D]` position and velocity, and the pickup point of the episode.
    position: Tensor,
    velocity: Tensor,
    pickup: Tensor,
    /// `[N, 1]` F32 flag, 1.0 once the load is picked up.
    carrying: Tensor,
    /// `[N, 1]` F32 steps since the lane's last reset.
    age: Tensor,
    /// `[N, D]` sensor noise of the current step, zero when `sensor` is 0.
    noise: Tensor,
    stream: Stream,
    constants: Constants,
}

impl Environment {
    /// `lanes` episodes, each starting from draws of the stream seeded `seed`.
    pub fn new(world: &World, lanes: usize, seed: u64) -> Result<Self, TensorError> {
        let _guard = no_grad();
        let dimensions = world.config().grid.dimensions();
        let constants = Constants::new(world)?;
        let mut stream = Stream::new(seed);
        let (position, pickup) = draw_episodes(&mut stream, world, lanes)?;
        let noise = sensor_noise(&mut stream, world.config(), lanes)?;

        let environment = Self {
            world: world.clone(),
            lanes,
            position,
            velocity: Tensor::zeros(&[lanes, dimensions])?,
            pickup,
            carrying: Tensor::zeros(&[lanes, 1])?,
            age: Tensor::zeros(&[lanes, 1])?,
            noise,
            stream,
            constants,
        };
        environment.realize(&[])?;
        Ok(environment)
    }

    #[inline]
    pub const fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline]
    pub const fn config(&self) -> Config {
        self.world.config()
    }

    #[inline]
    pub const fn world(&self) -> &World {
        &self.world
    }

    /// Position, pickup, carrying flag and age, for rendering and tests.
    #[inline]
    pub const fn state(&self) -> (&Tensor, &Tensor, &Tensor, &Tensor) {
        (&self.position, &self.pickup, &self.carrying, &self.age)
    }

    /// `[N, O]` observation of the current state.
    pub fn observation(&self) -> Result<Tensor, TensorError> {
        let _guard = no_grad();
        self.observe((&self.position, &self.velocity, &self.carrying))
    }

    /// `[N, 1]` progress potential `Phi` of the current state: minus the remaining distance
    /// (to the pickup and on to the depot, or to the depot once carrying) over the longest axis.
    pub fn potential(&self) -> Result<Tensor, TensorError> {
        let _guard = no_grad();
        self.potential_of(&self.position, &self.carrying)
    }

    /// Advances every lane one step with `action` and resets the lanes that ended. Discrete
    /// actions are I64 `[N, 1]`; continuous ones are F32 `[N, D]`, clamped to `[-1, 1]`.
    pub fn step(&mut self, action: &Tensor) -> Result<StepResult, ExampleError> {
        self.check_action(action)?;
        let _guard = no_grad();

        self.noise = sensor_noise(&mut self.stream, self.world.config(), self.lanes)?;
        let command = self.command(action)?;
        let row = self.constants.cell_row(&self.position)?;
        let (position, velocity) = self.move_lanes(&command, &row)?;
        let (carrying, delivered) = self.events(&position)?;
        let age = self.age.add_scalar(1.0f32)?;
        let truncated = age.ge(&self.constants.episode_limit)?;
        let (reward, shaping, potential) = self.reward((&position, &carrying, &delivered), &row)?;
        let final_observation = self.observe((&position, &velocity, &carrying))?;

        let ended = delivered.logical_or(&truncated)?;
        self.reset_ended(&ended, (position, velocity, carrying, age))?;
        let next_observation = self.observation()?;

        let result = StepResult {
            final_observation,
            reward,
            terminated: delivered.clone(),
            truncated,
            delivered,
            next_observation,
            shaping,
            potential,
        };
        self.realize(&[
            &result.final_observation,
            &result.reward,
            &result.terminated,
            &result.truncated,
            &result.next_observation,
            &result.shaping,
            &result.potential,
        ])?;
        Ok(result)
    }

    /// Evaluates the state and `outputs`, so no step carries deferred history into the next.
    fn realize(&self, outputs: &[&Tensor]) -> Result<(), TensorError> {
        let state = [
            &self.position,
            &self.velocity,
            &self.pickup,
            &self.carrying,
            &self.age,
            &self.noise,
        ];
        for tensor in state.into_iter().chain(outputs.iter().copied()) {
            tensor.eval()?;
        }
        Ok(())
    }

    /// The public boundary: a wrong dtype or shape is an error before any state moves.
    fn check_action(&self, action: &Tensor) -> Result<(), ExampleError> {
        let (dtype, width) = match self.world.config().actions {
            ActionMode::Discrete => (&I64_DTYPE, 1),
            ActionMode::Continuous => (&F32_DTYPE, self.world.config().grid.dimensions()),
        };
        if action.dtype().identity() != dtype.identity() || action.shape() != [self.lanes, width] {
            return Err(ExampleError::Check(format!(
                "actions are {} [{}, {width}], got {} {:?}",
                dtype.name(),
                self.lanes,
                action.dtype().name(),
                action.shape()
            )));
        }
        Ok(())
    }

    /// `[N, D]` command of each lane, after slipping. An out-of-range discrete index fails at
    /// realization.
    fn command(&mut self, action: &Tensor) -> Result<Tensor, TensorError> {
        let config = self.world.config();
        let intended = match config.actions {
            ActionMode::Discrete => self
                .constants
                .commands
                .index_select(0, &action.reshape(&[self.lanes])?)?,
            ActionMode::Continuous => action.clamp(-1.0f32, 1.0f32)?,
        };
        if config.slip == 0.0 {
            return Ok(intended);
        }
        let slipped = self
            .stream
            .uniform(&[self.lanes, 1])?
            .lt(&Tensor::scalar(config.slip)?)?;
        let random = self.stream.integers(
            &[self.lanes],
            IntegerRange::new(0, config.action_count() as i64),
        )?;
        self.constants
            .commands
            .index_select(0, &random)?
            .where_cond(&slipped, &intended)
    }

    /// New position and velocity after terrain, wind, inertia and wall sliding.
    fn move_lanes(
        &mut self,
        command: &Tensor,
        row: &Tensor,
    ) -> Result<(Tensor, Tensor), TensorError> {
        let config = self.world.config();
        let dimensions = config.grid.dimensions();
        let (wind, drag, pushed) = forces(&config, row, command)?;

        let (displacement, velocity) = match config.motion {
            Motion::Glide => {
                let mut coasting = self.velocity.mul(&drag.neg()?.add_scalar(1.0f32)?)?;
                if config.quadratic_drag > 0.0 {
                    let squared = self.velocity.mul(&self.velocity.abs()?)?;
                    coasting = coasting.sub(&squared.mul_scalar(config.quadratic_drag)?)?;
                }
                let mut wind = wind;
                if config.gust > 0.0 {
                    let limit = GUST_CLIP * config.gust;
                    let gust = self.stream.normal(&[self.lanes, dimensions], config.gust)?;
                    wind = wind.add(&gust.clamp(-limit, limit)?)?;
                }
                let raw = coasting.add(&pushed.mul_scalar(THRUST)?)?.add(&wind)?;
                let velocity = raw
                    .div_scalar(SPEED_LIMIT)?
                    .tanh()?
                    .mul_scalar(SPEED_LIMIT)?;
                (velocity.clone(), velocity)
            }
            Motion::Cell => {
                let noise = self.stream.uniform(&[self.lanes, dimensions])?;
                let moves = floor(&pushed.add(&wind)?.add(&noise)?)?;
                (moves, self.velocity.clone())
            }
        };
        self.constants
            .slide((&self.position, &velocity), &displacement)
    }

    /// The carry flag after this step and the Bool delivery mask. Pickup uses the new position
    /// and delivery uses the old flag, so a pickup and a delivery never share a step.
    fn events(&self, position: &Tensor) -> Result<(Tensor, Tensor), TensorError> {
        let radius = &self.constants.capture_radius;
        let was_carrying = self.carrying.gt(&self.constants.zero)?;
        let near_pickup = distance(position, &self.pickup)?.lt(radius)?;
        let picked = was_carrying.logical_not()?.logical_and(&near_pickup)?;
        let carrying = self.carrying.maximum(&picked.cast(&F32_DTYPE)?)?;

        let near_depot = distance(position, self.world.depot())?.lt(radius)?;
        Ok((carrying, was_carrying.logical_and(&near_depot)?))
    }

    /// `Phi` of a state with this episode's pickup point.
    fn potential_of(&self, position: &Tensor, carrying: &Tensor) -> Result<Tensor, TensorError> {
        let depot = self.world.depot();
        let to_pickup = distance(position, &self.pickup)?;
        let leg = distance(&self.pickup, depot)?;
        let searching = carrying
            .neg()?
            .add_scalar(1.0f32)?
            .mul(&to_pickup.add(&leg)?)?;
        let remaining = carrying.mul(&distance(position, depot)?)?.add(&searching)?;
        let longest_axis = self.world.config().grid.max_extent() as f32;
        remaining.div_scalar(longest_axis)?.neg()
    }

    /// Reward, shaping term and final potential. The shaping is `gamma Phi(s') - Phi(s)` with
    /// `Phi` of a delivered state defined as zero, so it changes no optimal policy when the
    /// learner's discount equals `gamma`. Step cost and terrain effort are not shaping: they
    /// change the objective on purpose.
    fn reward(
        &self,
        (position, carrying, delivered): (&Tensor, &Tensor, &Tensor),
        row: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), TensorError> {
        let config = self.world.config();
        let bonus = delivered.cast(&F32_DTYPE)?.mul_scalar(DELIVERY_REWARD)?;
        if config.reward == RewardMode::Sparse {
            let none = Tensor::zeros(&[self.lanes, 1])?;
            return Ok((bonus, none.clone(), none));
        }

        let still_going = delivered.logical_not()?.cast(&F32_DTYPE)?;
        let potential = self.potential_of(position, carrying)?.mul(&still_going)?;
        let shaping = potential
            .mul_scalar(config.discount)?
            .sub(&self.potential_of(&self.position, &self.carrying)?)?;
        let effort = row.narrow(1, config.grid.dimensions() as i64 + 2, 1)?;
        let reward = bonus.add(&shaping)?.sub_scalar(STEP_COST)?.sub(&effort)?;
        Ok((reward, shaping, potential))
    }

    /// `[N, O]` features of a state, in the order of `Config::layout`.
    fn observe(
        &self,
        (position, velocity, carrying): (&Tensor, &Tensor, &Tensor),
    ) -> Result<Tensor, TensorError> {
        let config = self.world.config();
        let dimensions = config.grid.dimensions();
        let row = self.constants.cell_row(position)?;
        let is_carrying = carrying.gt(&self.constants.zero)?;
        let longest_axis = config.grid.max_extent() as f32;

        // The sensor sees the position plus noise; the vector to the target follows from it.
        let seen = if config.sensor > 0.0 {
            position.add(&self.noise)?
        } else {
            position.clone()
        };
        let scaled_position = seen
            .mul(&self.constants.position_scale)?
            .sub_scalar(1.0f32)?;
        let scaled_velocity = velocity.div_scalar(SPEED_LIMIT)?;
        let target = self
            .world
            .depot()
            .where_cond(&is_carrying, &self.pickup)?
            .sub(&seen)?
            .div_scalar(longest_axis)?;
        let wind = row.narrow(1, 0, dimensions)?;
        let grip = row.narrow(1, dimensions as i64 + 1, 1)?;

        // The axis neighbors of the current cell, flattened to one batch of cells.
        let neighbors = floor(position)?
            .reshape(&[self.lanes, 1, dimensions])?
            .add(&self.constants.neighbors)?
            .reshape(&[self.lanes * 2 * dimensions, dimensions])?;
        let blocked = self
            .constants
            .blocked(&neighbors)?
            .cast(&F32_DTYPE)?
            .reshape(&[self.lanes, 2 * dimensions])?;

        let mut parts = vec![&scaled_position];
        if config.motion == Motion::Glide {
            parts.push(&scaled_velocity);
        }
        parts.extend([&target, carrying, &wind, &grip, &blocked]);
        Tensor::concatenate(&parts, 1)
    }

    /// Replaces the lanes in `ended` with fresh episodes and keeps the rest as given.
    fn reset_ended(
        &mut self,
        ended: &Tensor,
        (position, velocity, carrying, age): (Tensor, Tensor, Tensor, Tensor),
    ) -> Result<(), TensorError> {
        let (start, pickup) = draw_episodes(&mut self.stream, &self.world, self.lanes)?;
        let zero = &self.constants.zero;

        self.position = start.where_cond(ended, &position)?;
        self.velocity = zero.where_cond(ended, &velocity)?;
        self.pickup = pickup.where_cond(ended, &self.pickup)?;
        self.carrying = zero.where_cond(ended, &carrying)?;
        self.age = zero.where_cond(ended, &age)?;
        Ok(())
    }
}

/// `[N, D]` Gaussian sensor noise of one step; zeros, and no draw, when the sensor is perfect.
fn sensor_noise(stream: &mut Stream, config: Config, lanes: usize) -> Result<Tensor, TensorError> {
    let shape = [lanes, config.grid.dimensions()];
    if config.sensor > 0.0 {
        stream.normal(&shape, config.sensor)
    } else {
        Tensor::zeros(&shape)
    }
}

/// Start positions and pickup points `[N, D]` for `lanes` new episodes. The pickup index skips
/// the depot's index, so a pickup is never the depot and no draw is rejected.
fn draw_episodes(
    stream: &mut Stream,
    world: &World,
    lanes: usize,
) -> Result<(Tensor, Tensor), TensorError> {
    let free = world.free_cells() as i64;
    let start_index = stream.integers(&[lanes], IntegerRange::new(0, free))?;
    let raw = stream.integers(&[lanes], IntegerRange::new(0, free - 1))?;
    let skipped = raw
        .ge(&Tensor::scalar(world.depot_index())?)?
        .cast(&I64_DTYPE)?;
    let pickup_index = raw.add(&skipped)?;

    let centers = world.free_centers();
    Ok((
        centers.index_select(0, &start_index)?,
        centers.index_select(0, &pickup_index)?,
    ))
}
