//! `var` and `std` correction, domain, axes, IEEE and seeded-gradient edge cases:
//! the table of `edge_matrix::VAR_EDGES` and `VAR_ERRORS` built into fixtures, once per
//! family (`std` shares the scenarios: the same inputs, options and cotangents). The default stats
//! family keeps its `axis`, `keepdim`, `empty_domain`, `zero_output`, `strided`, `strided_seed`,
//! `large` and `large_offset` rows.

use train_station::VarOptions;

use super::spec;
use crate::contract::{StdValidation, ValidationOperation, VarValidation};
use crate::correctness::CheckKind;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::edge_matrix;
use crate::correctness::seed_families::edges::push_orders;
use crate::correctness::seed_graphs::{packed, packed_one};
use crate::{Fixture, FixtureTensor, TensorIdentity, TensorLayout, ValidationError, ViewRecipe};

/// One scenario: the input shape and values, the options and the cotangent routed through it.
struct VarScenario {
    shape: Vec<usize>,
    values: Vec<f32>,
    dims: Vec<isize>,
    keepdim: bool,
    correction: usize,
    seed: Vec<f32>,
}

/// Quarter steps in `[-1.5, 1.5]`: exact in F32.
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

/// A dense ladder input with `outputs` distinct cotangents.
fn dense(shape: &[usize], axes: (&[isize], bool, usize), outputs: usize) -> VarScenario {
    let (dims, keepdim, correction) = axes;
    VarScenario {
        shape: shape.to_vec(),
        values: ladder(shape.iter().product()),
        dims: dims.to_vec(),
        keepdim,
        correction,
        seed: seed_of(outputs),
    }
}

/// Explicit values with distinct cotangents (`outputs` of them).
fn with_values(
    (shape, values): (&[usize], &[f32]),
    axes: (&[isize], usize),
    outputs: usize,
) -> VarScenario {
    VarScenario {
        shape: shape.to_vec(),
        values: values.to_vec(),
        dims: axes.0.to_vec(),
        keepdim: false,
        correction: axes.1,
        seed: seed_of(outputs),
    }
}

fn vector(values: &[f32]) -> VarScenario {
    with_values((&[values.len()], values), (&[], 1), 1)
}

fn scenario(name: &str) -> VarScenario {
    let inf = f32::INFINITY;
    let spread = [1.0, 2.0, 3.0];
    let matrix = [1.0, 2.0, 3.0, 5.0];
    match name {
        "singleton_c0" => with_values((&[3, 1], &[3.0, 4.0, 5.0]), (&[1], 0), 3),
        "singleton_c1" => with_values((&[3, 1], &[3.0, 4.0, 5.0]), (&[1], 1), 3),
        "constant_c0" => with_values((&[2, 4], &[2.0; 8]), (&[1], 0), 2),
        "constant_c1" => with_values((&[2, 4], &[2.0; 8]), (&[1], 1), 2),
        "constant_dof_zero" => with_values((&[2, 3], &[2.0; 6]), (&[1], 3), 2),
        "correction_two" => dense(&[3, 4], (&[1], false, 2), 3),
        "dof_zero_axis" => with_values(
            (&[3, 3], &[1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 0.5, 1.5, 2.5]),
            (&[1], 3),
            3,
        ),
        "dof_negative_axis" => {
            with_values((&[2, 3], &[1.0, 2.0, 3.0, 4.0, 6.0, 8.0]), (&[1], 5), 2)
        }
        // The element equal to the mean (2) is NaN, the others infinite.
        "dof_zero_whole" => with_values((&[3], &spread), (&[], 3), 1),
        "dof_negative_whole" => with_values((&[2, 2], &matrix), (&[], 5), 1),
        "dof_zero_all_axes_listed" => with_values((&[2, 2], &matrix), (&[0, 1], 4), 1),
        "constant_dof_zero_whole" => with_values((&[3], &[2.0; 3]), (&[], 3), 1),
        "rank_zero_c0" => with_values((&[], &[3.0]), (&[0], 0), 1),
        "rank_zero_c1" => with_values((&[], &[3.0]), (&[], 1), 1),
        "reference_maximum_correction" => {
            with_values((&[3], &[1.0, 2.0, 4.0]), (&[0], i64::MAX as usize), 1)
        }
        "multi_axis_keepdim" => dense(&[2, 3, 4], (&[-3, -1], true, 2), 3),
        "all_axes" => dense(&[2, 3, 4], (&[], false, 1), 1),
        "heap_rank" => dense(&[2, 1, 2, 1, 2, 1, 2, 1, 3], (&[1, 4, 8], false, 1), 8),
        "nan_input" => vector(&[1.0, f32::NAN, 3.0, 4.0]),
        "infinite_input" => vector(&[1.0, inf, 3.0, 4.0]),
        "signed_zero" => vector(&[-0.0, 0.0, -0.0, 0.0, -0.0]),
        "grad_signed_seed" => VarScenario {
            seed: vec![-3.0, 0.5, -0.0, 8.0, 0.0, -1.25],
            ..dense(&[6, 4], (&[1], false, 1), 6)
        },
        "grad_nonfinite_seed" => VarScenario {
            seed: vec![inf, f32::NAN, -inf, -0.0, 1.0e38, 2.0],
            ..dense(&[6, 4], (&[1], false, 1), 6)
        },
        "grad_empty_domain" => dense(&[0, 3], (&[0], false, 1), 3),
        _ => dense(&[2, 3, 4], (&[1], false, 1), 8),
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

/// The fixture of a view scenario with its axes, or `None` for a dense one.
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
        _ => None,
    })
}

fn attribute_bytes(dims: &[isize], keepdim: bool, correction: usize) -> Vec<u8> {
    VarOptions::new(dims.to_vec(), keepdim, correction).encode()
}

/// The scenario cases of `family` (`var` or `std`).
pub(in crate::correctness) fn moment_edge_cases(
    family: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let contract = if family == "std" {
        StdValidation::contract()
    } else {
        VarValidation::contract()
    };
    let path = &format!("{family}_cpu_scalar");
    let mut cases = Vec::new();

    for &(name, orders) in edge_matrix::VAR_EDGES {
        if let Some((fixture, dims, outputs)) = view_fixture(name)? {
            push_orders(
                &mut cases,
                (
                    contract,
                    (family, path, name),
                    &attribute_bytes(&dims, false, 1),
                ),
                (&fixture, orders, seed_of(outputs)),
            );
            continue;
        }

        let body = scenario(name);
        let fixture = packed_one("input", &body.shape, &body.values)?;
        push_orders(
            &mut cases,
            (
                contract,
                (family, path, name),
                &attribute_bytes(&body.dims, body.keepdim, body.correction),
            ),
            (&fixture, orders, body.seed),
        );
    }

    // Refusals: a duplicate axis (also one that wraps onto another) and an axis out of range.
    let matrix = packed_one("input", &[2, 3], &ladder(6))?;
    for &(name, kind) in edge_matrix::VAR_ERRORS {
        let dims: &[isize] = match name {
            "duplicate_axis" => &[1, 1],
            "wrapped_duplicate_axis" => &[0, -2],
            "outside_axis" => &[2],
            _ => &[-3],
        };
        let mut case = order_case(
            contract,
            (family, path, name),
            spec(
                &matrix,
                (attribute_bytes(dims, false, 1), 0, None, true),
                (&[CheckKind::ExpectedError], EquivalenceKind::Direct),
            ),
        );
        case.expected_error_kind = Some(kind);
        cases.push(case);
    }

    Ok(cases)
}
