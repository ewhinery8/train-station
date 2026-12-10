//! Cell geometry for the environment: rows and scalars built once, the wall test and the
//! per-axis wall collision.
use train_station::{F32_DTYPE, I64_DTYPE, ReduceOptions, Tensor, TensorError};

use crate::rl::config::Config;
use crate::rl::env::CAPTURE_RADIUS;
use crate::rl::world::{World, command_table, extents_row, strides_row};

/// Rows and scalars built once per environment, not per step.
#[derive(Debug)]
pub(crate) struct Constants {
    /// `[1, D]` cells per axis, and one less (the last cell index).
    pub extents: Tensor,
    pub last_cell: Tensor,
    /// `[1, D]` factor of `position -> 2 position / extent`.
    pub position_scale: Tensor,
    /// `[D, 1]` flat-index steps.
    pub strides: Tensor,
    /// `[2D + 1, D]` command of each discrete action.
    pub commands: Tensor,
    /// `[1, 2D, D]` offsets to the axis neighbors of a cell.
    pub neighbors: Tensor,
    /// `[1, D, D]` identity: row k selects axis k.
    pub axes: Tensor,
    pub zero: Tensor,
    pub capture_radius: Tensor,
    pub episode_limit: Tensor,
    /// The world's per-cell table and wall flags, shared with the world.
    table: Tensor,
    walls: Tensor,
}

impl Constants {
    pub fn new(world: &World) -> Result<Self, TensorError> {
        let config = world.config();
        let grid = config.grid;
        let dimensions = grid.dimensions();
        let extents = extents_row(&grid)?;

        let commands = command_table(&grid)?;
        let neighbors =
            commands
                .narrow(0, 0, 2 * dimensions)?
                .reshape(&[1, 2 * dimensions, dimensions])?;
        let axes = commands
            .narrow(0, 0, 2 * dimensions)?
            .reshape(&[dimensions, 2, dimensions])?
            .narrow(1, 0, 1)?
            .contiguous()?
            .reshape(&[1, dimensions, dimensions])?;

        Ok(Self {
            last_cell: extents.sub_scalar(1.0f32)?,
            position_scale: extents.reciprocal()?.mul_scalar(2.0f32)?,
            extents,
            strides: strides_row(&grid)?.reshape(&[dimensions, 1])?,
            commands,
            neighbors,
            axes,
            zero: Tensor::scalar(0.0f32)?,
            capture_radius: Tensor::scalar(CAPTURE_RADIUS)?,
            episode_limit: Tensor::scalar(config.episode_limit as f32)?,
            table: world.table().clone(),
            walls: world.walls().clone(),
        })
    }

    /// I64 `[M]` flat index of integer cells `[M, D]`; exact, since cells are below 2^20.
    pub fn flat_index(&self, cells: &Tensor) -> Result<Tensor, TensorError> {
        cells
            .matmul(&self.strides)?
            .reshape(&[cells.shape()[0]])?
            .cast(&I64_DTYPE)
    }

    /// `[N, D + 3]` wind, drag, grip and effort of the cell each position lies in.
    pub fn cell_row(&self, position: &Tensor) -> Result<Tensor, TensorError> {
        self.table
            .index_select(0, &self.flat_index(&floor(position)?)?)
    }

    /// `[M, 1]` Bool: the integer cell is off the grid or a wall.
    pub fn blocked(&self, cells: &Tensor) -> Result<Tensor, TensorError> {
        let outside = cells
            .lt(&self.zero)?
            .logical_or(&cells.ge(&self.extents)?)?
            .cast(&F32_DTYPE)?
            .sum_dims(&ReduceOptions::new([1isize], true))?
            .gt(&self.zero)?;
        let clamped = cells.maximum(&self.zero)?.minimum(&self.last_cell)?;
        let on_wall = self
            .walls
            .index_select(0, &self.flat_index(&clamped)?)?
            .gt(&self.zero)?;
        outside.logical_or(&on_wall)
    }

    /// Moves `position` by `displacement` (both `[N, D]`) and resolves walls one axis at a time,
    /// so a lane pushed into a wall slides along it. Each axis is tested alone from the old
    /// position, in one batched call over `[N * D, D]` candidate cells. An axis whose cell is
    /// blocked is cancelled and, in Glide, loses its velocity. The surviving axes can still
    /// meet at a wall corner, which one more test catches; that lane stays put and stops.
    pub fn slide(
        &self,
        (position, velocity): (&Tensor, &Tensor),
        displacement: &Tensor,
    ) -> Result<(Tensor, Tensor), TensorError> {
        let (lanes, dimensions) = (position.shape()[0], position.shape()[1]);
        let alone = position
            .reshape(&[lanes, 1, dimensions])?
            .add(
                &displacement
                    .reshape(&[lanes, dimensions, 1])?
                    .mul(&self.axes)?,
            )?
            .reshape(&[lanes * dimensions, dimensions])?;
        let bumped = self
            .blocked(&floor(&alone)?)?
            .reshape(&[lanes, dimensions])?;

        let slid = position.add(&self.zero.where_cond(&bumped, displacement)?)?;
        let cornered = self.blocked(&floor(&slid)?)?;
        Ok((
            position.where_cond(&cornered, &slid)?,
            self.zero
                .where_cond(&bumped.logical_or(&cornered)?, velocity)?,
        ))
    }
}

/// The forces of one step at the cells `row` describes: the wind scaled by the world's strength,
/// the drag, and `command` scaled by grip. The environment's move and the optimum's transition
/// table both read them from here, so the two cannot disagree.
pub(crate) fn forces(
    config: &Config,
    row: &Tensor,
    command: &Tensor,
) -> Result<(Tensor, Tensor, Tensor), TensorError> {
    let dimensions = config.grid.dimensions();
    let wind = row
        .narrow(1, 0, dimensions)?
        .mul_scalar(config.wind_strength)?;
    let drag = row.narrow(1, dimensions as i64, 1)?;
    let grip = row.narrow(1, dimensions as i64 + 1, 1)?;
    Ok((wind, drag, command.mul(&grip)?))
}

/// `values - values mod 1`. `remainder` takes the divisor's sign, so this is the true floor,
/// including for negatives.
pub fn floor(values: &Tensor) -> Result<Tensor, TensorError> {
    values.sub(&values.remainder_scalar(1.0f32)?)
}

/// `[N, 1]` Euclidean distance between rows of `from` and `to` (either may broadcast).
pub(crate) fn distance(from: &Tensor, to: &Tensor) -> Result<Tensor, TensorError> {
    from.sub(to)?
        .square()?
        .sum_dims(&ReduceOptions::new([1isize], true))?
        .sqrt()
}
