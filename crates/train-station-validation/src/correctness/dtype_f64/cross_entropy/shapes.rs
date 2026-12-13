//! Unbatched and spatial class rows through the heap-rank boundary.

use super::{FixtureRow, WideOperand, words};

pub(in crate::correctness) fn fixtures(probability: bool) -> Vec<FixtureRow> {
    let mut fixtures = Vec::new();
    for (name, shape) in [
        ("unbatched", vec![4]),
        ("rank_five", vec![2, 4, 2, 1, 2]),
        ("heap_rank", vec![2, 4, 1, 1, 1, 1, 1, 2, 2]),
    ] {
        let elements: usize = shape.iter().product();
        let rows = elements / 4;

        let target_shape: Vec<_> = shape
            .iter()
            .enumerate()
            .filter_map(|(axis, &extent)| (axis != usize::from(shape.len() > 1)).then_some(extent))
            .collect();
        let spatial: usize = shape.get(2..).unwrap_or(&[]).iter().product();
        for reduction in [0, 1, 2] {
            for smoothing in [0.0f64, 0.25] {
                let mut inputs = vec![
                    WideOperand {
                        shape: shape.clone(),
                        values: (0..elements)
                            .map(|index| {
                                if probability {
                                    0.0
                                } else {
                                    (index % 7) as f64 * 0.125 - 0.5
                                }
                            })
                            .collect(),
                        wide: true,
                    },
                    WideOperand {
                        shape: if probability {
                            shape.clone()
                        } else {
                            target_shape.clone()
                        },
                        values: if probability {
                            (0..elements)
                                .map(|index| [0.125, 0.25, 0.375, 0.25][index / spatial % 4])
                                .collect()
                        } else {
                            (0..rows).map(|row| (row % 4) as f64).collect()
                        },
                        wide: probability,
                    },
                ];
                if probability {
                    inputs.push(WideOperand {
                        shape: vec![4],
                        values: vec![0.5, 2.0, 1.0, 0.25],
                        wide: true,
                    });
                }

                fixtures.push((
                    format!(
                        "{}_{}_r{reduction}_s{}",
                        if probability {
                            "form_probability_weight"
                        } else {
                            "shape_index"
                        },
                        name,
                        u8::from(smoothing != 0.0)
                    ),
                    inputs,
                    words(reduction, -100, smoothing),
                    (0..if reduction == 0 { rows } else { 1 })
                        .map(|index| [0.5, -0.75, 1.25][index % 3])
                        .collect(),
                ));
            }
        }
    }

    fixtures
}
