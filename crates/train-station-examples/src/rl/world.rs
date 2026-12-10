//! The map: walls, rough bands and wind, generated once from a seed and then read-only.
//!
//! Walls sit on a pillar lattice (cells whose coordinates are all odd), so every cell with an
//! even coordinate lies on a wall-free line and the free cells are always connected, with no
//! path search. Rough bands and wind come from one smooth sine field.
use std::f32::consts::PI;

use train_station::{
    Arange, F32_DTYPE, I64_DTYPE, IntegerRange, ReduceOptions, Tensor, TensorError, no_grad,
};

use crate::ExampleError;
use crate::data::Stream;
use crate::rl::config::{Config, Grid};

/// Material of each terrain class as (drag, grip, effort): open, rough, wall. A wall is never
/// occupied, so its row is a placeholder.
const MATERIALS: [f32; 9] = [0.15, 1.0, 0.0, 0.50, 0.5, 0.03, 0.15, 1.0, 0.0];

/// A generated world: a pure function of its configuration and seed.
#[derive(Clone, Debug)]
pub struct World {
    config: Config,
    /// `[cells, D + 3]`: wind field (D, components in `[-1, 1]`), drag, grip, effort.
    table: Tensor,
    /// `[cells, 1]` F32, 1.0 on a wall.
    walls: Tensor,
    /// `[cells]` F32: 0 open, 1 rough, 2 wall.
    classes: Tensor,
    /// `[free, D]` centers of the cells that are not walls.
    free_centers: Tensor,
    /// `[1, D]` center of the delivery cell.
    depot: Tensor,
    /// Position of the depot inside `free_centers`.
    depot_index: i64,
}

impl World {
    /// Generates the world. Everything is evaluated here, and the depot index is the only host
    /// read.
    pub fn generate(config: Config, seed: u64) -> Result<Self, ExampleError> {
        config.validate()?;
        let _guard = no_grad();
        let mut stream = Stream::new(seed);
        let grid = config.grid;
        let cells = grid.cells();
        let dimensions = grid.dimensions();

        let coordinate = coordinates(&grid)?;
        let wall = pillar_walls(&coordinate, &config, &mut stream)?;
        let field = smooth_field(&coordinate, &grid, &mut stream)?;

        // The field is a sine over a period or less, so `sin > cos(pi f)` covers about the
        // fraction `f` of the map.
        let threshold = Tensor::scalar((PI * config.rough_fraction).cos())?;
        let rough = field.narrow(1, dimensions as i64, 1)?.gt(&threshold)?;
        let open = Tensor::scalar(0.0f32)?;
        let class = Tensor::scalar(1.0f32)?.where_cond(&rough, &open)?;
        let class = Tensor::scalar(2.0f32)?.where_cond(&wall, &class)?;

        let materials = Tensor::from_slice(&MATERIALS)?
            .reshape(&[3, 3])?
            .index_select(0, &class.reshape(&[cells])?.cast(&I64_DTYPE)?)?;
        let wind = field.narrow(1, 0, dimensions)?;
        let table = Tensor::concatenate(&[&wind, &materials], 1)?;

        let walls = wall.cast(&F32_DTYPE)?;
        let is_free = walls.reshape(&[cells])?.eq(&open)?;
        let free_indices =
            Tensor::arange(Arange::new(0i64, cells as i64, 1))?.masked_select(&is_free)?;
        let free_centers = coordinate
            .add_scalar(0.5f32)?
            .index_select(0, &free_indices)?;

        let depot_pick =
            stream.integers(&[1], IntegerRange::new(0, free_centers.shape()[0] as i64))?;
        let depot = free_centers.index_select(0, &depot_pick)?;
        let classes = class.reshape(&[cells])?;

        for tensor in [&table, &walls, &classes, &free_centers, &depot] {
            tensor.eval()?;
        }

        Ok(Self {
            config,
            table,
            walls,
            classes,
            free_centers,
            depot,
            depot_index: depot_pick.item::<i64>()?,
        })
    }

    #[inline]
    pub const fn config(&self) -> Config {
        self.config
    }

    #[inline]
    pub const fn table(&self) -> &Tensor {
        &self.table
    }

    #[inline]
    pub const fn walls(&self) -> &Tensor {
        &self.walls
    }

    #[inline]
    pub const fn classes(&self) -> &Tensor {
        &self.classes
    }

    #[inline]
    pub const fn free_centers(&self) -> &Tensor {
        &self.free_centers
    }

    #[inline]
    pub const fn depot(&self) -> &Tensor {
        &self.depot
    }

    #[inline]
    pub const fn depot_index(&self) -> i64 {
        self.depot_index
    }

    /// Number of cells that are not walls.
    #[inline]
    pub fn free_cells(&self) -> usize {
        self.free_centers.shape()[0]
    }
}

/// `[2D + 1, D]` command of each discrete action: row 2k is +e_k, row 2k+1 is -e_k and the last
/// row is zero (stay).
pub fn command_table(grid: &Grid) -> Result<Tensor, TensorError> {
    let dimensions = grid.dimensions();
    let mut commands = vec![0.0f32; (2 * dimensions + 1) * dimensions];
    for axis in 0..dimensions {
        commands[2 * axis * dimensions + axis] = 1.0;
        commands[(2 * axis + 1) * dimensions + axis] = -1.0;
    }
    Tensor::from_slice(&commands)?.reshape(&[2 * dimensions + 1, dimensions])
}

/// `[1, D]` F32 cells per axis.
pub(crate) fn extents_row(grid: &Grid) -> Result<Tensor, TensorError> {
    axis_row(grid, |axis| grid.extent(axis))
}

/// `[1, D]` F32 flat-index step per axis.
pub(crate) fn strides_row(grid: &Grid) -> Result<Tensor, TensorError> {
    axis_row(grid, |axis| grid.stride(axis))
}

fn axis_row(grid: &Grid, per_axis: impl Fn(usize) -> usize) -> Result<Tensor, TensorError> {
    let dimensions = grid.dimensions();
    let values: Vec<f32> = (0..dimensions).map(|axis| per_axis(axis) as f32).collect();
    Tensor::from_slice(&values)?.reshape(&[1, dimensions])
}

/// `[cells, D]` integer coordinates of every cell: `flat / stride` modulo the extent.
fn coordinates(grid: &Grid) -> Result<Tensor, TensorError> {
    let cells = grid.cells();
    Tensor::arange(Arange::new(0.0f32, cells as f32, 1.0))?
        .reshape(&[cells, 1])?
        .div_floor(&strides_row(grid)?)?
        .remainder(&extents_row(grid)?)
}

/// `[cells, 1]` Bool: pillar cells (every coordinate odd) that drew a wall.
fn pillar_walls(
    coordinate: &Tensor,
    config: &Config,
    stream: &mut Stream,
) -> Result<Tensor, TensorError> {
    let cells = config.grid.cells();
    let dimensions = Tensor::scalar(config.grid.dimensions() as f32)?;
    let odd_axes = coordinate
        .remainder_scalar(2.0f32)?
        .sum_dims(&ReduceOptions::new([1isize], true))?;
    let drawn = stream
        .uniform(&[cells, 1])?
        .lt(&Tensor::scalar(config.wall_probability)?)?;
    odd_axes.eq(&dimensions)?.logical_and(&drawn)
}

/// `[cells, D + 1]` sine field with integer frequencies 0 to 2 per axis and random phases:
/// channels 0 to D-1 are the wind, channel D drives the rough bands.
fn smooth_field(
    coordinate: &Tensor,
    grid: &Grid,
    stream: &mut Stream,
) -> Result<Tensor, TensorError> {
    let dimensions = grid.dimensions();
    let frequencies = stream
        .integers(&[dimensions, dimensions + 1], IntegerRange::new(0, 3))?
        .cast(&F32_DTYPE)?;
    let phases = stream.uniform(&[1, dimensions + 1])?.mul_scalar(2.0 * PI)?;

    coordinate
        .add_scalar(0.5f32)?
        .div(&extents_row(grid)?)?
        .matmul(&frequencies)?
        .mul_scalar(2.0 * PI)?
        .add(&phases)?
        .sin()
}
