//! Shortest paths over the free cells and the policy that steers along them. The optimum's glide
//! bound counts hops on this map, and [`reference_policy`] follows its steady-pace paths.
use std::collections::HashMap;

use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::rl::config::{ActionMode, Grid};
use crate::rl::env::{CAPTURE_RADIUS, SPEED_LIMIT, THRUST};
use crate::rl::world::World;

/// The free cells and their moves, shared by the glide bound and the steering policy.
pub(crate) struct Map {
    pub(crate) grid: Grid,
    pub(crate) free: Vec<bool>,
    /// For each cell, the cells one step can reach and the length of that move in cells. A move
    /// changes each axis by at most one cell, and every axis that changes must have a free cell
    /// alone, or the environment's per-axis wall test would cancel it.
    adjacent: Vec<Vec<(usize, f32)>>,
    /// Steps per cell of travel at the steady speed the cell's drag, grip and quadratic drag
    /// allow, without wind: mud is slow. Used to steer around slow ground, not in the bound.
    pace: Vec<f32>,
}

impl Map {
    pub(crate) fn new(world: &World) -> Result<Self, TensorError> {
        let grid = world.config().grid;
        let free: Vec<bool> = world
            .walls()
            .to_vec::<f32>()?
            .iter()
            .map(|&wall| wall == 0.0)
            .collect();
        let adjacent = (0..grid.cells())
            .map(|cell| Self::moves(&grid, &free, cell))
            .collect();
        let config = world.config();
        let axes = grid.dimensions();
        let pace = world
            .table()
            .to_vec::<f32>()?
            .chunks(axes + 3)
            .map(|row| {
                let (drag, grip) = (row[axes], row[axes + 1]);
                let mut speed = 0.0f32;
                for _ in 0..64 {
                    let raw = speed * (1.0 - drag) - config.quadratic_drag * speed * speed
                        + THRUST * grip;
                    speed = SPEED_LIMIT * (raw / SPEED_LIMIT).tanh();
                }
                1.0 / speed
            })
            .collect();
        Ok(Self {
            grid,
            free,
            adjacent,
            pace,
        })
    }

    fn moves(grid: &Grid, free: &[bool], cell: usize) -> Vec<(usize, f32)> {
        if !free[cell] {
            return Vec::new();
        }
        let at = coordinates(grid, cell);
        let axes = grid.dimensions();
        let open = |offsets: [i64; 3]| shifted(grid, at, offsets).filter(|&next| free[next]);
        (0..3usize.pow(axes as u32))
            .filter_map(|code| {
                // The digits of `code` in base 3, minus one, are the offsets of the used axes.
                let offsets: [i64; 3] = std::array::from_fn(|axis| {
                    if axis < axes {
                        ((code / 3usize.pow(axis as u32)) % 3) as i64 - 1
                    } else {
                        0
                    }
                });
                let alone_free = (0..axes).all(|axis| {
                    let mut alone = [0; 3];
                    alone[axis] = offsets[axis];
                    offsets[axis] == 0 || open(alone).is_some()
                });
                let next = open(offsets)?;
                let moved = offsets.iter().filter(|&&offset| offset != 0).count();
                (moved > 0 && alone_free).then(|| (next, (moved as f32).sqrt()))
            })
            .collect()
    }

    pub(crate) fn center(&self, cell: usize) -> [f32; 3] {
        let at = coordinates(&self.grid, cell);
        std::array::from_fn(|axis| at[axis] as f32 + 0.5)
    }

    pub(crate) fn cell_of(&self, point: [f32; 3]) -> usize {
        cell_of(&self.grid, point)
    }

    /// Free cells that contain a point closer than the capture radius to `point`.
    pub(crate) fn capture_cells(&self, point: [f32; 3]) -> Vec<usize> {
        let near = |cell: usize| {
            let center = self.center(cell);
            let squares: f32 = (0..3)
                .map(|axis| ((center[axis] - point[axis]).abs() - 0.5).max(0.0).powi(2))
                .sum();
            squares.sqrt() < CAPTURE_RADIUS
        };
        (0..self.free.len())
            .filter(|&cell| self.free[cell] && near(cell))
            .collect()
    }

    /// Shortest distance from the nearest of `sources` to every cell, in moves when `hops`, else
    /// in steps at each cell's steady pace; infinite when unreachable.
    pub(crate) fn distances(&self, sources: &[usize], hops: bool) -> Vec<f32> {
        let mut best = vec![f32::INFINITY; self.free.len()];
        let mut done = vec![false; self.free.len()];
        for &source in sources {
            best[source] = 0.0;
        }
        while let Some(cell) = (0..best.len())
            .filter(|&cell| !done[cell] && best[cell].is_finite())
            .min_by(|&first, &second| best[first].total_cmp(&best[second]))
        {
            done[cell] = true;
            for &(next, length) in &self.adjacent[cell] {
                let slow = 0.5 * (self.pace[cell] + self.pace[next]);
                let cost = best[cell] + if hops { 1.0 } else { length * slow };
                best[next] = best[next].min(cost);
            }
        }
        best
    }
}

/// The flat index of the cell containing `point`, clamped to the grid.
pub(crate) fn cell_of(grid: &Grid, point: [f32; 3]) -> usize {
    (0..3)
        .map(|axis| {
            let last = grid.extent(axis) - 1;
            (point[axis].floor().max(0.0) as usize).min(last) * grid.stride(axis)
        })
        .sum()
}

fn coordinates(grid: &Grid, cell: usize) -> [usize; 3] {
    std::array::from_fn(|axis| (cell / grid.stride(axis)) % grid.extent(axis))
}

/// The flat index of the cell `at + offsets`, when it lies in the grid.
fn shifted(grid: &Grid, at: [usize; 3], offsets: [i64; 3]) -> Option<usize> {
    let mut cell = 0;
    for axis in 0..3 {
        let coordinate = at[axis] as i64 + offsets[axis];
        if coordinate < 0 || coordinate >= grid.extent(axis) as i64 {
            return None;
        }
        cell += coordinate as usize * grid.stride(axis);
    }
    Some(cell)
}

pub(crate) fn distance(from: [f32; 3], to: [f32; 3]) -> f32 {
    let squares: f32 = (0..3).map(|axis| (from[axis] - to[axis]).powi(2)).sum();
    squares.sqrt()
}

/// Zero-padded copy of per-axis `values` as a 3-D point.
pub(crate) fn padded(values: &[f32]) -> [f32; 3] {
    let mut point = [0.0; 3];
    point[..values.len()].copy_from_slice(values);
    point
}

/// The shortest-path steering policy: it reads the observation (position, vector to the target,
/// carry flag), finds the target's cell, and commands a full-thrust push toward the neighboring
/// cell that minimizes the distance to it plus that cell's shortest-path distance to the target.
/// It is a plain observation-to-action policy, so it sees the same noisy sensor a learner does,
/// and its return in the real environment is achievable, a lower bound on the optimum. For
/// discrete actions it picks the axis with the largest push.
pub fn reference_policy(
    world: &World,
) -> Result<impl FnMut(&Tensor) -> Result<Tensor, ExampleError> + use<>, ExampleError> {
    let map = Map::new(world)?;
    let config = world.config();
    let mut fields: HashMap<usize, Vec<f32>> = HashMap::new();
    Ok(move |observation: &Tensor| {
        let (axes, width) = (config.grid.dimensions(), config.observation_size());
        let layout = config.layout();
        let longest_axis = config.grid.max_extent() as f32;
        let rows = observation.to_vec::<f32>()?;
        let mut pushes = Vec::new();
        for row in rows.chunks(width) {
            let position: [f32; 3] = padded(
                &(0..axes)
                    .map(|axis| (row[axis] + 1.0) * config.grid.extent(axis) as f32 / 2.0)
                    .collect::<Vec<_>>(),
            );
            let target = std::array::from_fn(|axis| {
                position[axis]
                    + if axis < axes {
                        row[layout.target.start + axis] * longest_axis
                    } else {
                        0.0
                    }
            });
            let goal = map.cell_of(target);
            let field = fields
                .entry(goal)
                .or_insert_with(|| map.distances(&[goal], false));
            let here = map.cell_of(position);
            let aim = map.adjacent[here]
                .iter()
                .map(|&(next, _)| next)
                .min_by(|&first, &second| {
                    let cost = |cell: usize| {
                        distance(position, map.center(cell)) * map.pace[here] + field[cell]
                    };
                    cost(first).total_cmp(&cost(second))
                })
                .filter(|_| here != goal)
                .map_or(map.center(goal), |next| map.center(next));
            let push: [f32; 3] = std::array::from_fn(|axis| aim[axis] - position[axis]);
            pushes.extend_from_slice(&push[..axes]);
        }
        let lanes = rows.len() / width;
        match config.actions {
            ActionMode::Continuous => Ok(full_thrust(&pushes, axes, lanes)?),
            ActionMode::Discrete => Ok(strongest_axis(&pushes, axes, lanes)?),
        }
    })
}

/// `[lanes, axes]` commands: each push scaled so its largest component is 1.
fn full_thrust(pushes: &[f32], axes: usize, lanes: usize) -> Result<Tensor, TensorError> {
    let scaled: Vec<f32> = pushes
        .chunks(axes)
        .flat_map(|push| {
            let largest = push.iter().map(|value| value.abs()).fold(1e-6, f32::max);
            push.iter().map(move |value| value / largest)
        })
        .collect();
    Tensor::from_slice(&scaled)?.reshape(&[lanes, axes])
}

/// `[lanes, 1]` I64 command indices: the axis with the largest push, in its direction.
fn strongest_axis(pushes: &[f32], axes: usize, lanes: usize) -> Result<Tensor, TensorError> {
    let indices: Vec<i64> = pushes
        .chunks(axes)
        .map(|push| {
            let axis = (0..axes)
                .max_by(|&first, &second| push[first].abs().total_cmp(&push[second].abs()))
                .unwrap_or(0);
            (2 * axis + usize::from(push[axis] < 0.0)) as i64
        })
        .collect();
    Tensor::from_slice(&indices)?.reshape(&[lanes, 1])
}
