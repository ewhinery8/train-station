//! `mean` axis, empty-domain, IEEE and seeded-gradient edge cases: the table of
//! `edge_matrix::MEAN_EDGES` and `MEAN_ERRORS` built into fixtures. The default reduction family
//! keeps its `axis`, `keepdim`, `empty_domain`, `zero_output`, `strided` and `large` rows.

use train_station::ReduceOptions;

use super::spec;
use crate::contract::{MeanValidation, ValidationOperation};
use crate::correctness::CheckKind;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::edge_matrix;
use crate::correctness::seed_families::edges::push_orders;
use crate::correctness::seed_graphs::{packed, packed_one};
use crate::{Fixture, FixtureTensor, TensorIdentity, TensorLayout, ValidationError, ViewRecipe};

const PATH: &str = "mean_cpu_scalar";

/// One scenario: the input shape and values, the axes and the cotangent routed through it.
struct MeanScenario {
    shape: Vec<usize>,
    values: Vec<f32>,
    dims: Vec<isize>,
    keepdim: bool,
    seed: Vec<f32>,
}

/// Quarter steps in `[-1.5, 1.5]`: distinct, exact in F32 and without ties.
fn ladder(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 5 + 3) % 13) as f32 * 0.25 - 1.5)
        .collect()
}

/// Distinct signed cotangents, so a misrouted element changes the gradient.
fn seed_of(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (index as f32 - 2.5) * 0.375)
        .collect()
}

fn dense(shape: &[usize], axes: (&[isize], bool), outputs: usize) -> MeanScenario {
    let (dims, keepdim) = axes;
    MeanScenario {
        shape: shape.to_vec(),
        values: ladder(shape.iter().product()),
        dims: dims.to_vec(),
        keepdim,
        seed: seed_of(outputs),
    }
}

fn vector(values: &[f32]) -> MeanScenario {
    MeanScenario {
        shape: vec![values.len()],
        values: values.to_vec(),
        dims: Vec::new(),
        keepdim: false,
        seed: vec![1.0],
    }
}

fn scenario(name: &str) -> MeanScenario {
    let inf = f32::INFINITY;
    match name {
        "negative_axis" => dense(&[2, 3, 4], (&[-2], false), 8),
        "multi_axis" => dense(&[2, 3, 4], (&[0, 2], false), 3),
        "unordered_axes" => dense(&[2, 3, 4], (&[2, 0], false), 3),
        "all_axes" => dense(&[2, 3, 4], (&[], false), 1),
        "all_axes_keepdim" => dense(&[2, 3, 4], (&[], true), 1),
        "multi_axis_keepdim" => dense(&[2, 3, 4], (&[-3, -1], true), 3),
        "rank_zero" => dense(&[], (&[], false), 1),
        "rank_zero_axis" => dense(&[], (&[-1], true), 1),
        "scalar_empty" => dense(&[0, 3], (&[], false), 1),
        "empty_domain_keepdim" => dense(&[0, 3], (&[0], true), 3),
        "empty_inner_axis" => dense(&[2, 0, 4], (&[1], false), 8),
        "empty_output_inner" => dense(&[2, 0], (&[0], false), 0),
        "heap_rank" => dense(&[2, 1, 2, 1, 2, 1, 2, 1, 3], (&[1, 4, 8], false), 8),
        "singleton_axes" => dense(&[4, 1, 3], (&[1], false), 12),
        "nan_input" => vector(&[1.0, f32::NAN, 3.0, 4.0]),
        "infinite_input" => vector(&[1.0, inf, 3.0, 4.0]),
        "opposite_infinities" => vector(&[inf, 2.0, -inf, 4.0]),
        "signed_zero" => vector(&[-0.0, 0.0, -0.0, 0.0, -0.0]),
        "large_offset" => vector(
            &(0..4099)
                .map(|index| 1.0e7 + (index % 7) as f32)
                .collect::<Vec<f32>>(),
        ),
        "grad_signed_seed" => MeanScenario {
            seed: vec![-3.0, 0.5, -0.0, 8.0, 0.0, -1.25],
            ..dense(&[6, 4], (&[1], false), 6)
        },
        "grad_nonfinite_seed" => MeanScenario {
            seed: vec![inf, f32::NAN, -inf, -0.0, 1.0e38, 2.0],
            ..dense(&[6, 4], (&[1], false), 6)
        },
        "grad_empty_domain" => dense(&[0, 3], (&[0], false), 3),
        _ => dense(&[2, 3, 4], (&[1], false), 8),
    }
}

/// A packed `[base]` leaf with one tracked view over it (`byte_strides` are in bytes).
fn viewed(
    base: (&[usize], &[f32]),
    view: (&[usize], &[isize], ViewRecipe),
) -> Result<Fixture, ValidationError> {
    let (storage, _) = packed("input", base, (true, ViewRecipe::Identity))?;
    let (shape, byte_strides, recipe) = view;
    let layout = FixtureTensor::new(
        "view",
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: byte_strides.to_vec(),
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".to_string(),
            leaf_id: Some("leaf-view".to_string()),
            view_recipe: recipe,
        },
    );

    Ok(Fixture::new(vec![storage], vec![layout]))
}

/// The fixture of a view scenario, or `None` for a dense one.
fn view_fixture(name: &str) -> Result<Option<(Fixture, Vec<isize>, usize)>, ValidationError> {
    Ok(match name {
        "expanded" => {
            // Four equal rows broadcast from a stored `[1, 5]` leaf: stride zero on the rows.
            let fixture = viewed(
                (&[1, 5], &ladder(5)),
                (&[4, 5], &[0, 4], ViewRecipe::Expand { shape: vec![4, 5] }),
            )?;
            Some((fixture, vec![0], 5))
        }
        "transposed" => {
            // A `[4, 6]` base seen as `[6, 4]`: the reduced axis has the large stride.
            let fixture = viewed(
                (&[4, 6], &ladder(24)),
                (
                    &[6, 4],
                    &[4, 24],
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 },
                ),
            )?;
            Some((fixture, vec![0], 4))
        }
        "permuted" => {
            // A `[2, 3, 4]` base seen as `[4, 2, 3]`, reduced over two non-adjacent axes.
            let fixture = viewed(
                (&[2, 3, 4], &ladder(24)),
                (
                    &[4, 2, 3],
                    &[4, 48, 16],
                    ViewRecipe::Permute {
                        dims: vec![2, 0, 1],
                    },
                ),
            )?;
            Some((fixture, vec![0, 2], 2))
        }
        _ => None,
    })
}

fn attribute_bytes(dims: &[isize], keepdim: bool) -> Vec<u8> {
    ReduceOptions::new(dims.to_vec(), keepdim).encode()
}

pub(in crate::correctness) fn mean_edge_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = MeanValidation::contract();
    let mut cases = Vec::new();

    for &(name, orders) in edge_matrix::MEAN_EDGES {
        if let Some((fixture, dims, outputs)) = view_fixture(name)? {
            let seed = seed_of(outputs);
            push_orders(
                &mut cases,
                (
                    contract,
                    ("mean", PATH, name),
                    &attribute_bytes(&dims, false),
                ),
                (&fixture, orders, seed),
            );
            continue;
        }

        let body = scenario(name);
        let fixture = packed_one("input", &body.shape, &body.values)?;
        push_orders(
            &mut cases,
            (
                contract,
                ("mean", PATH, name),
                &attribute_bytes(&body.dims, body.keepdim),
            ),
            (&fixture, orders, body.seed),
        );
    }

    // Refusals: a duplicate axis (also one that wraps onto another) and an axis out of range.
    let matrix = packed_one("input", &[2, 3], &ladder(6))?;
    for &(name, kind) in edge_matrix::MEAN_ERRORS {
        let dims: &[isize] = match name {
            "duplicate_axis" => &[1, 1],
            "wrapped_duplicate_axis" => &[0, -2],
            "outside_axis" => &[2],
            _ => &[-3],
        };
        let mut case = order_case(
            contract,
            ("mean", PATH, name),
            spec(
                &matrix,
                (attribute_bytes(dims, false), 0, None, true),
                (&[CheckKind::ExpectedError], EquivalenceKind::Direct),
            ),
        );
        case.expected_error_kind = Some(kind);
        cases.push(case);
    }

    Ok(cases)
}
