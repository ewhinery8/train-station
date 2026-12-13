//! Seed cases of F32 `stack`, `concatenate` and `compact`, one per row of the shared matrix.

use super::gather_mask_support::describe;
use super::matrix_assembler::{Matrix, Recipe, assemble_matrix};
use super::{dispatch_case, negative_stride_gap};
use crate::contract::{CompactValidation, ConcatenateValidation, StackValidation};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::SeedCase;
use crate::correctness::compose_matrix::{checks, matrix};
use crate::correctness::seed_families::fixture_parts::{
    Built, NONFINITE, Part, built, f32_leaf, ramp, seed, transposed_f32, words,
};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation, ViewRecipe,
};

/// A cotangent that is `-0.0` at the first and third positions: a copy keeps the sign.
const NEGATIVE_ZERO_SEED: [f32; 4] = [-0.0, 0.5, -0.0, -1.5];

pub(in crate::correctness) fn stack_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = assemble::<StackValidation>("stack", stack_scenarios()?)?;
    cases.extend(extras::<StackValidation>("stack", &|| {
        Ok(built("extra", leaves(&[&[2], &[2]]), words(&[0]), None))
    })?);
    Ok(cases)
}

pub(in crate::correctness) fn concatenate_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = assemble::<ConcatenateValidation>("concatenate", concatenate_scenarios()?)?;
    cases.extend(extras::<ConcatenateValidation>("concatenate", &|| {
        Ok(built("extra", leaves(&[&[3], &[2]]), words(&[0]), None))
    })?);
    Ok(cases)
}

pub(in crate::correctness) fn compact_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = assemble::<CompactValidation>("compact", compact_scenarios()?)?;
    cases.extend(extras::<CompactValidation>("compact", &|| {
        Ok(built("extra", leaves(&[&[5]]), Vec::new(), None))
    })?);
    Ok(cases)
}

/// The automatic-dispatch case and the negative-stride reference gap of `family`.
fn extras<V: ValidationOperation>(
    family: &str,
    probe: &dyn Fn() -> Result<Built, ValidationError>,
) -> Result<Vec<SeedCase>, ValidationError> {
    let (_, path) = matrix(family);
    let automatic = probe()?;
    let reversed = probe()?;
    let mut gap = negative_stride_gap(V::contract(), (family, path), reversed.fixture);
    gap.attributes = reversed.attributes;

    Ok(vec![
        dispatch_case(
            V::contract(),
            (family, path),
            (automatic.fixture, automatic.attributes),
        ),
        gap,
    ])
}

/// Every scenario of the matrix, built exactly once, with the checks the ledger requires.
fn assemble<V: ValidationOperation>(
    family: &str,
    scenarios: Vec<Built>,
) -> Result<Vec<SeedCase>, ValidationError> {
    let (rows, path) = matrix(family);
    let table = Matrix {
        family,
        path,
        rows,
        describe,
    };
    assemble_matrix::<V, _>(&table, scenarios, &|row, order| Recipe {
        checks: checks(row.mode, order),
        equivalence: EquivalenceKind::Direct,
        obligation: None,
    })
}

/// Tracked F32 leaves `p0`, `p1`, ... of the given shapes holding distinct ascending values.
fn leaves(shapes: &[&[usize]]) -> Vec<Part> {
    let total: usize = shapes
        .iter()
        .map(|shape| shape.iter().product::<usize>())
        .sum();
    let values = ramp(total);
    let mut next = 0;
    shapes
        .iter()
        .enumerate()
        .map(|(index, shape)| {
            let count = shape.iter().product::<usize>();
            let part = f32_leaf(&format!("p{index}"), shape, &values[next..next + count]);
            next += count;
            part.expect("a leaf fixture of matching size")
        })
        .collect()
}

fn leaf_from(id: &str, shape: &[usize], values: &[f32]) -> Part {
    f32_leaf(id, shape, values).expect("a leaf fixture of matching size")
}

/// A `[rows, width]` view of a stored `[1, width]` leaf with stride zero on the rows.
fn expanded_rows(id: &str, row: &[f32], rows: usize) -> Part {
    let stored = leaf_from(id, &[1, row.len()], row);
    let view = FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![rows, row.len()],
            byte_strides: vec![0, 4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: id.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: ViewRecipe::Expand {
                shape: vec![rows, row.len()],
            },
        },
    );
    (stored.0, view)
}

/// Rows `span` of a stored `[rows, cols]` leaf: a view with an offset and a row stride.
fn offset_rows(id: &str, base: (usize, usize), span: (usize, usize)) -> Part {
    let (rows, cols) = base;
    let (start, end) = span;
    let stored = leaf_from(id, &[rows, cols], &ramp(rows * cols));
    let view = FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![end - start, cols],
            byte_strides: vec![4 * cols as isize, 4],
            byte_offset: 4 * cols * start,
        },
        TensorIdentity {
            base_id: id.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: ViewRecipe::Slice { dim: 0, start, end },
        },
    );
    (stored.0, view)
}

/// One storage leaf used twice: both inputs are views of the same leaf.
fn repeated(shape: &[usize]) -> Result<(Vec<StorageBase>, Vec<FixtureTensor>), ValidationError> {
    let (base, first) = f32_leaf("shared", shape, &ramp(shape.iter().product()))?;
    let second = FixtureTensor::new(
        "again",
        TensorLayout {
            shape: first.shape().to_vec(),
            byte_strides: first.byte_strides().to_vec(),
            byte_offset: first.byte_offset(),
        },
        TensorIdentity {
            base_id: "shared".to_string(),
            leaf_id: Some("leaf-shared".to_string()),
            view_recipe: ViewRecipe::Identity,
        },
    );
    Ok((vec![base], vec![first, second]))
}

fn repeated_case(
    scenario: &'static str,
    shape: &[usize],
    body: (Vec<u8>, usize),
) -> Result<Built, ValidationError> {
    let (attributes, seed_len) = body;
    let (bases, tensors) = repeated(shape)?;
    Ok(Built {
        scenario,
        fixture: Fixture::new(bases, tensors),
        attributes,
        seed: Some(seed(seed_len)),
    })
}

/// Contiguous, transposed and offset-sliced `[2, 3]` pieces in one call.
fn mixed() -> Vec<Part> {
    vec![
        leaf_from("a", &[2, 3], &ramp(6)),
        transposed_f32("b", (3, 2), &ramp(6)),
        offset_rows("c", (4, 3), (1, 3)),
    ]
}

fn transposed_pair() -> Vec<Part> {
    vec![
        transposed_f32("left", (2, 3), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        transposed_f32("right", (2, 3), &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
    ]
}

fn expanded_pair() -> Vec<Part> {
    vec![
        expanded_rows("left", &[1.0, 2.0], 3),
        expanded_rows("right", &[3.0, 4.0], 3),
    ]
}

fn nonfinite_pair() -> Vec<Part> {
    let mut reversed = NONFINITE;
    reversed.reverse();
    vec![
        leaf_from("p0", &[2, 3], &NONFINITE),
        leaf_from("p1", &[2, 3], &reversed),
    ]
}

fn stack_scenarios() -> Result<Vec<Built>, ValidationError> {
    let mut scenarios = vec![
        built(
            "insert",
            vec![
                leaf_from("left", &[2], &[1.0, 2.0]),
                leaf_from("right", &[2], &[3.0, 4.0]),
            ],
            words(&[0]),
            Some(seed(4)),
        ),
        built(
            "negative_axis",
            leaves(&[&[2, 2], &[2, 2]]),
            words(&[-1]),
            Some(seed(8)),
        ),
        built(
            "middle_axis",
            leaves(&[&[2, 3], &[2, 3], &[2, 3]]),
            words(&[1]),
            Some(seed(18)),
        ),
        built(
            "row_bands_tail",
            leaves(&[&[3, 16385], &[3, 16385]]),
            words(&[1]),
            Some(seed(2 * 3 * 16385)),
        ),
        built("one_piece", leaves(&[&[2]]), words(&[0]), Some(seed(2))),
        built(
            "zero_size_pieces",
            leaves(&[&[0, 3], &[0, 3]]),
            words(&[1]),
            Some(Vec::new()),
        ),
        built(
            "rank_zero_pieces",
            leaves(&[&[], &[], &[]]),
            words(&[0]),
            Some(seed(3)),
        ),
        repeated_case("repeated_tensor", &[2, 3], (words(&[1]), 12))?,
        built("mixed_layouts", mixed(), words(&[2]), Some(seed(18))),
        built("transposed", transposed_pair(), words(&[0]), Some(seed(12))),
        built("expanded", expanded_pair(), words(&[0]), Some(seed(12))),
        built("nonfinite_values", nonfinite_pair(), words(&[0]), None),
        built(
            "negative_zero_seed",
            leaves(&[&[2], &[2]]),
            words(&[0]),
            Some(NEGATIVE_ZERO_SEED.to_vec()),
        ),
        built("ragged_shape", leaves(&[&[2], &[3]]), words(&[0]), None),
        built("rank_mismatch", leaves(&[&[2], &[2, 2]]), words(&[0]), None),
        built(
            "axis_out_of_range",
            leaves(&[&[2], &[2]]),
            words(&[2]),
            None,
        ),
    ];
    scenarios.extend(tile_scenarios("stack"));
    Ok(scenarios)
}

fn concatenate_scenarios() -> Result<Vec<Built>, ValidationError> {
    let mut scenarios = vec![
        built(
            "join",
            vec![
                leaf_from("left", &[2], &[1.0, 2.0]),
                leaf_from("right", &[1], &[3.0]),
            ],
            words(&[0]),
            Some(seed(3)),
        ),
        built(
            "negative_axis",
            leaves(&[&[2, 3], &[2, 2]]),
            words(&[-1]),
            Some(seed(10)),
        ),
        built(
            "middle_axis",
            leaves(&[&[2, 1, 2], &[2, 3, 2], &[2, 2, 2]]),
            words(&[1]),
            Some(seed(24)),
        ),
        built("one_piece", leaves(&[&[2, 3]]), words(&[0]), Some(seed(6))),
        built(
            "zero_size_piece",
            leaves(&[&[0, 3], &[2, 3], &[0, 3]]),
            words(&[0]),
            Some(seed(6)),
        ),
        built(
            "empty_output",
            leaves(&[&[0], &[0]]),
            words(&[0]),
            Some(Vec::new()),
        ),
        repeated_case("repeated_tensor", &[2, 2], (words(&[1]), 8))?,
        built("mixed_layouts", mixed(), words(&[1]), Some(seed(18))),
        built("transposed", transposed_pair(), words(&[0]), Some(seed(12))),
        built("expanded", expanded_pair(), words(&[0]), Some(seed(12))),
        built("nonfinite_values", nonfinite_pair(), words(&[1]), None),
        built(
            "negative_zero_seed",
            leaves(&[&[2], &[2]]),
            words(&[0]),
            Some(NEGATIVE_ZERO_SEED.to_vec()),
        ),
        built(
            "ragged_shape",
            leaves(&[&[2, 3], &[2, 4]]),
            words(&[0]),
            None,
        ),
        built("rank_mismatch", leaves(&[&[2, 3], &[6]]), words(&[0]), None),
        built("rank_zero_join", leaves(&[&[], &[]]), words(&[0]), None),
        built(
            "axis_out_of_range",
            leaves(&[&[2], &[2]]),
            words(&[1]),
            None,
        ),
    ];
    scenarios.extend(tile_scenarios("concatenate"));
    Ok(scenarios)
}

fn compact_scenarios() -> Result<Vec<Built>, ValidationError> {
    let single = |scenario, part: Part, seed: Option<Vec<f32>>| {
        built(scenario, vec![part], Vec::new(), seed)
    };
    let mut scenarios = vec![
        single(
            "exact_copy",
            leaf_from("input", &[3], &[1.0, -2.0, 0.5]),
            Some(seed(3)),
        ),
        single("empty", leaf_from("input", &[0], &[]), Some(Vec::new())),
        single(
            "transposed",
            transposed_f32("input", (2, 3), &ramp(6)),
            Some(seed(6)),
        ),
        single(
            "expanded",
            expanded_rows("input", &[1.0, 2.0], 3),
            Some(seed(6)),
        ),
        single(
            "offset",
            offset_rows("input", (4, 3), (1, 3)),
            Some(seed(6)),
        ),
        single(
            "rank_zero",
            leaf_from("input", &[], &[2.5]),
            Some(vec![1.5]),
        ),
        single(
            "nonfinite_values",
            leaf_from("input", &[2, 3], &NONFINITE),
            None,
        ),
        single(
            "negative_zero_seed",
            leaf_from("input", &[3], &[1.0, 2.0, 3.0]),
            Some(vec![-0.0, -0.0, 0.5]),
        ),
    ];
    scenarios.extend(tile_scenarios("compact"));

    Ok(scenarios)
}

fn tile_scenarios(family: &str) -> Vec<Built> {
    [
        ("transpose_tile_tail", 5, 17),
        ("transpose_tile_team", 257, 513),
    ]
    .into_iter()
    .map(|(name, rows, columns)| {
        let count = rows * columns;
        let parts = if family == "compact" {
            vec![transposed_f32("input", (columns, rows), &ramp(count))]
        } else {
            vec![
                transposed_f32("left", (columns, rows), &ramp(count)),
                transposed_f32("right", (columns, rows), &ramp(count)),
            ]
        };
        let seed_count = count * parts.len();

        let attributes = match family {
            "compact" => Vec::new(),
            "stack" => words(&[0]),
            _ => words(&[-1]),
        };
        built(name, parts, attributes, Some(seed(seed_count)))
    })
    .collect()
}
