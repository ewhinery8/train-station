//! Independent coordinate polynomials. No native bytes participate in these expectations.

use super::{
    geometry::{Geometry, index},
    rounding::storage,
};
use crate::correctness::SeedCase;

pub(super) struct Forms {
    pub exact: Vec<f64>,
    pub staged: [Vec<f64>; 2],
}

fn operands(case: &SeedCase, ordinal: usize) -> Vec<f64> {
    let tensor = &case.fixture.tensors()[ordinal];
    let base = case
        .fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .unwrap();
    super::super::logical(base, tensor)
}

pub(super) fn seed(case: &SeedCase, dtype: &str) -> Vec<f64> {
    case.seed
        .as_ref()
        .unwrap()
        .iter()
        .map(|&value| storage(f64::from(value), dtype))
        .collect()
}

pub(super) fn input(case: &SeedCase, dtype: &str) -> Option<Forms> {
    let geometry = Geometry::new(case)?;
    let weight = operands(case, 1);
    let seed = seed(case, dtype);

    if seed.len() != geometry.output.iter().product::<usize>() {
        return None;
    }

    let mut exact = vec![0.0; geometry.input.iter().product()];
    let mut pieces = vec![Vec::new(); exact.len()];

    for n in 0..geometry.input[0] {
        for ci in 0..geometry.input[1] {
            let group = ci / geometry.weight[1];
            for ky in 0..geometry.weight[2] {
                for kx in 0..geometry.weight[3] {
                    for y in 0..geometry.output[2] {
                        for x in 0..geometry.output[3] {
                            let Some([iy, ix]) = geometry.coordinate([y, x], [ky, kx]) else {
                                continue;
                            };
                            let mut partial = 0.0;
                            for co in group * (geometry.weight[0] / geometry.groups)
                                ..(group + 1) * (geometry.weight[0] / geometry.groups)
                            {
                                partial += weight
                                    [index([co, ci % geometry.weight[1], ky, kx], geometry.weight)]
                                    * seed[index([n, co, y, x], geometry.output)];
                            }

                            let lane = index([n, ci, iy, ix], geometry.input);
                            exact[lane] += partial;
                            pieces[lane].push(([ky, kx], [y, x], storage(partial, dtype)));
                        }
                    }
                }
            }
        }
    }

    let staged = std::array::from_fn(|order| {
        pieces
            .iter()
            .map(|values| {
                let mut values = values.clone();
                values.sort_by_key(|&(tap, position, _)| {
                    if order == 0 {
                        (tap, position)
                    } else {
                        (position, tap)
                    }
                });
                values.into_iter().fold(0.0, |carry, (_, _, partial)| {
                    storage(carry + partial, dtype)
                })
            })
            .collect()
    });

    Some(Forms { exact, staged })
}

/// The two source-bound batch2 weight cases publish each beta-one GEMM update.
pub(super) fn weight(case: &SeedCase, dtype: &str) -> Option<Forms> {
    let geometry = Geometry::new(case)?;
    if geometry.input[0] != 2 {
        return None;
    }

    let input = operands(case, 0);
    let seed = seed(case, dtype);

    let mut exact = vec![0.0; geometry.weight.iter().product()];
    let mut staged = vec![0.0; exact.len()];

    for co in 0..geometry.weight[0] {
        for ci in 0..geometry.weight[1] {
            let channel = co / (geometry.weight[0] / geometry.groups) * geometry.weight[1] + ci;
            for ky in 0..geometry.weight[2] {
                for kx in 0..geometry.weight[3] {
                    let lane = index([co, ci, ky, kx], geometry.weight);
                    for n in 0..geometry.input[0] {
                        let mut partial = 0.0;
                        for y in 0..geometry.output[2] {
                            for x in 0..geometry.output[3] {
                                let Some([iy, ix]) = geometry.coordinate([y, x], [ky, kx]) else {
                                    continue;
                                };
                                partial += input[index([n, channel, iy, ix], geometry.input)]
                                    * seed[index([n, co, y, x], geometry.output)];
                            }
                        }

                        exact[lane] += partial;
                        // beta=1 adds the exact batch dot to the previously stored
                        // weight, then publishes once. The dot has no extra store.
                        staged[lane] = storage(staged[lane] + partial, dtype);
                    }
                }
            }
        }
    }

    Some(Forms {
        exact,
        staged: [staged.clone(), staged],
    })
}
