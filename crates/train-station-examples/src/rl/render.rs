//! A world as text: terrain on the left, wind on the right, one layer of the grid at a time.
use train_station::{Tensor, TensorError};

use crate::rl::world::World;

/// Terrain glyphs by class: open, rough, wall.
const TERRAIN_GLYPHS: [char; 3] = ['.', ',', '#'];
/// Wind components below this magnitude print as calm.
const CALM_BELOW: f32 = 0.25;

/// A glyph drawn over the terrain at a continuous position; later marks win.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub position: [f32; 3],
    pub glyph: char,
}

impl Mark {
    /// A mark at the host values of `position`, a `[D]` or `[1, D]` Tensor; a plane has z = 0.
    pub fn at(position: &Tensor, glyph: char) -> Result<Self, TensorError> {
        let values = position.to_vec::<f32>()?;
        let mut padded = [0.0; 3];
        padded[..values.len()].copy_from_slice(&values);
        Ok(Self {
            position: padded,
            glyph,
        })
    }
}

/// Renders `layer` (z, 0 for a plane) with the rows printed top-down, so up is +y. The classes
/// and the wind are read to the host once, here, at the observation boundary.
pub fn render_map(world: &World, layer: usize, marks: &[Mark]) -> Result<String, TensorError> {
    let config = world.config();
    let grid = config.grid;
    let width = grid.extent(0);
    let height = grid.extent(1);
    let columns = grid.dimensions() + 3;
    let classes = world.classes().to_vec::<f32>()?;
    let table = world.table().to_vec::<f32>()?;

    let mut terrain = vec![vec!['.'; width]; height];
    let mut wind = vec![vec!['\u{b7}'; width]; height];
    for row in 0..height {
        for column in 0..width {
            let flat = column + width * (row + height * layer);
            terrain[row][column] = TERRAIN_GLYPHS[classes[flat] as usize];
            if config.wind_strength > 0.0 {
                wind[row][column] = wind_glyph(table[flat * columns], table[flat * columns + 1]);
            }
        }
    }

    for mark in marks {
        let cell = mark.position.map(|coordinate| coordinate.floor() as i64);
        if cell[2] == layer as i64
            && (0..width as i64).contains(&cell[0])
            && (0..height as i64).contains(&cell[1])
        {
            terrain[cell[1] as usize][cell[0] as usize] = mark.glyph;
        }
    }

    let text_width = 2 * width - 1;
    let mut text = format!("{:<text_width$}   wind\n", "terrain");
    for row in (0..height).rev() {
        let left: Vec<String> = terrain[row].iter().map(char::to_string).collect();
        let right: Vec<String> = wind[row].iter().map(char::to_string).collect();
        text.push_str(&format!("{}   {}\n", left.join(" "), right.join(" ")));
    }
    Ok(text)
}

/// The arrow of the larger of the two in-plane components, or a dot when both are calm.
fn wind_glyph(east: f32, north: f32) -> char {
    if east.abs().max(north.abs()) < CALM_BELOW {
        '\u{b7}'
    } else if east.abs() >= north.abs() {
        if east > 0.0 { '\u{2192}' } else { '\u{2190}' }
    } else if north > 0.0 {
        '\u{2191}'
    } else {
        '\u{2193}'
    }
}
