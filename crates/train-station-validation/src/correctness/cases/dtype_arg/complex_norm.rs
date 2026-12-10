//! Exact Pythagorean fixtures for explicit complex norm computation dtypes.

use super::{DtypeArg, encode, round_to};
use crate::worker::{EncodedTensor, GradSlot};

pub(super) fn components(scenario: &DtypeArg) -> Vec<f64> {
    let (_, rows, extent) = scenario.geometry();
    let high = 2.0f64.powi(if scenario.input == "c64" { 60 } else { 500 });

    (0..rows * extent)
        .flat_map(|index| {
            let position = index % extent;
            match scenario.layout {
                "singleton" => [3.0, 4.0],
                "n10_scalar" | "n10_heap_rank" | "n10_mixed_axes" if position == 0 => [3.0, 4.0],
                "extreme" if position == 0 => [-0.0, high],
                "nan" if position == 0 => [0.0, f64::NAN],
                "infinite" if position == 0 => [0.0, f64::INFINITY],
                "tail" if position == 2 => [3.0, 4.0],
                "tail" if position == 40 => [0.0, -12.0],
                _ => [0.0, 0.0],
            }
        })
        .collect()
}

pub(super) fn expected(scenario: &DtypeArg) -> Vec<f64> {
    let (_, rows, _) = scenario.geometry();
    let norm = match scenario.layout {
        "empty" | "n10_large_empty" => 0.0,
        "singleton" | "n10_scalar" | "n10_heap_rank" | "n10_mixed_axes" => 5.0,
        "tail" => 13.0,
        "extreme" => 2.0f64.powi(if scenario.input == "c64" { 60 } else { 500 }),
        "nan" => f64::NAN,
        "infinite" => f64::INFINITY,
        _ => unreachable!("complex norm fixture"),
    };

    vec![norm; rows]
}

pub(super) fn gradients(scenario: &DtypeArg) -> Vec<GradSlot> {
    let (shape, _, extent) = scenario.geometry();
    let seeds = scenario.seed_values();
    let norms = expected(scenario);

    let values: Vec<_> = components(scenario)
        .into_iter()
        .enumerate()
        .map(|(index, component)| {
            let row = index / (2 * extent);
            let value = if component == 0.0 {
                0.0
            } else {
                component * seeds[row] / norms[row]
            };
            round_to(scenario.input, value)
        })
        .collect();

    vec![GradSlot::Defined(EncodedTensor::new(
        shape.into_iter().map(|extent| extent as u64).collect(),
        encode(scenario.input, &values),
    ))]
}

#[cfg(test)]
mod tests;
