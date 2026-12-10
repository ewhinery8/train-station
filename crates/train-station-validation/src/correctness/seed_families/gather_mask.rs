//! Seed cases of `gather` and `index_select`.
//!
//! Indices are I64 fixture tensors, never routed through F32. Seeds are
//! nonuniform so a permuted or merged adjoint cannot pass, and duplicate
//! indices sit in every gradient case because the adjoint adds.

use crate::ValidationError;
use crate::contract::{GatherValidation, IndexSelectValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_families::fixture_parts::{
    Built, NONFINITE, Part, automatic, bool_tensor, built, expanded_f32, f32_leaf, f32_plain,
    i64_tensor, negative_stride, ramp, scattered, seed, sliced_i64, transposed_f32, transposed_i64,
    words,
};
use crate::correctness::seed_families::gather_mask_support::assemble;

/// Longer than `2^24`: past it F32 stops counting by one. The last odd index rounds out of range.
const LARGE: usize = (1 << 24) + 16;

pub(in crate::correctness) fn gather_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = assemble::<GatherValidation>("gather", gather_scenarios()?)?;

    let probe = built(
        "automatic",
        vec![source(&[2, 2])?, index(&[2, 2], &[1, 0, 0, 1])?],
        words(&[0]),
        None,
    );
    cases.push(automatic::<GatherValidation>(
        ("gather", "gather_cpu"),
        probe,
    ));

    let reversed = built(
        "negative_stride",
        vec![source(&[4])?, index(&[3], &[3, 0, 1])?],
        words(&[0]),
        None,
    );
    cases.push(negative_stride::<GatherValidation>(
        ("gather", "gather_cpu"),
        reversed,
    ));

    Ok(cases)
}

pub(in crate::correctness) fn index_select_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = assemble::<IndexSelectValidation>("index_select", index_select_scenarios()?)?;

    let probe = built(
        "automatic",
        vec![source(&[3, 2])?, index(&[2], &[2, 0])?],
        words(&[0]),
        None,
    );
    cases.push(automatic::<IndexSelectValidation>(
        ("index_select", "index_select_cpu"),
        probe,
    ));

    let reversed = built(
        "negative_stride",
        vec![source(&[3, 4])?, index(&[2], &[1, 0])?],
        words(&[0]),
        None,
    );
    cases.push(negative_stride::<IndexSelectValidation>(
        ("index_select", "index_select_cpu"),
        reversed,
    ));

    Ok(cases)
}

fn source(shape: &[usize]) -> Result<Part, ValidationError> {
    f32_leaf("source", shape, &ramp(shape.iter().product()))
}

fn index(shape: &[usize], values: &[i64]) -> Result<Part, ValidationError> {
    i64_tensor("index", shape, values)
}

fn gather_scenarios() -> Result<Vec<Built>, ValidationError> {
    let mut all = gather_values()?;
    all.extend(gather_typed()?);
    all.extend(gather_layouts()?);
    all.extend(gather_errors()?);
    all.extend(super::gather_mask_teams::gather_teams()?);

    Ok(all)
}

fn gather_values() -> Result<Vec<Built>, ValidationError> {
    let rows = [2, 0, 1, 2, 0, 0, 2, 1];
    let duplicates = [4, 4, 0, 2, 4, 0, 1, 4];
    let large = scattered(512 * 512, 512, 7);

    Ok(vec![
        built(
            "dim0",
            vec![source(&[3, 4])?, index(&[2, 4], &rows)?],
            words(&[0]),
            Some(seed(8)),
        ),
        built(
            "dim1_negative_axis",
            vec![source(&[3, 4])?, index(&[3, 2], &[3, 1, 0, 0, 2, 3])?],
            words(&[-1]),
            Some(seed(6)),
        ),
        built(
            "duplicates",
            vec![source(&[5])?, index(&[8], &duplicates)?],
            words(&[0]),
            Some(seed(8)),
        ),
        built(
            "negative_zero_seed",
            vec![source(&[4])?, index(&[4], &[3, 3, 0, 1])?],
            words(&[0]),
            Some(vec![-0.0, -0.0, -0.0, 2.0]),
        ),
        built(
            "nonfinite_values",
            vec![
                f32_leaf("source", &[6], &NONFINITE)?,
                index(&[6], &[3, 1, 0, 5, 2, 4])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "nonfinite_seed",
            vec![source(&[4])?, index(&[6], &[0, 0, 1, 2, 2, 3])?],
            words(&[0]),
            Some(vec![
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                1.0,
                f32::INFINITY,
                2.0,
            ]),
        ),
        built(
            "empty_index",
            vec![source(&[3, 4])?, index(&[2, 0], &[])?],
            words(&[0]),
            Some(vec![]),
        ),
        built(
            "rank_zero",
            vec![f32_leaf("source", &[], &[7.5])?, index(&[], &[0])?],
            words(&[0]),
            Some(vec![2.5]),
        ),
        built(
            "row_parallel",
            vec![source(&[512, 512])?, index(&[512, 512], &large)?],
            words(&[1]),
            Some(seed(512 * 512)),
        ),
    ])
}

fn gather_typed() -> Result<Vec<Built>, ValidationError> {
    let rows = [2, 0, 1, 2, 0, 0, 2, 1];

    Ok(vec![
        built(
            "large_index",
            vec![
                expanded_f32("source", 2.5, LARGE),
                index(&[3], &[16_777_231, 16_777_219, 0])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "i64_source",
            vec![
                i64_tensor(
                    "source",
                    &[3, 4],
                    &[
                        16_777_217,
                        -5,
                        i64::MAX,
                        i64::MIN,
                        0,
                        1,
                        2,
                        3,
                        -16_777_217,
                        9,
                        10,
                        11,
                    ],
                )?,
                index(&[2, 4], &rows)?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "bool_source",
            vec![
                bool_tensor("source", &[2, 5], &[1, 0, 1, 1, 0, 0, 1, 0, 0, 1])?,
                index(&[2, 3], &[4, 0, 2, 1, 1, 3])?,
            ],
            words(&[1]),
            None,
        ),
    ])
}

fn gather_layouts() -> Result<Vec<Built>, ValidationError> {
    // A [3, 2] index viewed from a stored [2, 3].
    let view = transposed_i64("index", (2, 3), &[2, 0, 1, 1, 2, 0]);

    // Positions 1..5 of a stored [6]; the ends hold indices that would fail if read.
    let offset_index = built(
        "offset_index",
        vec![
            source(&[4])?,
            sliced_i64("index", &[9, 3, 3, 1, 0, 9], (1, 5)),
        ],
        words(&[0]),
        Some(seed(4)),
    );

    Ok(vec![
        built(
            "transposed_index",
            vec![source(&[3, 4])?, view],
            words(&[0]),
            Some(seed(6)),
        ),
        offset_index,
        built(
            "transposed_source",
            vec![
                transposed_f32("source", (4, 3), &ramp(12)),
                index(&[2, 4], &[2, 0, 1, 2, 0, 0, 2, 1])?,
            ],
            words(&[0]),
            Some(seed(8)),
        ),
    ])
}

fn gather_errors() -> Result<Vec<Built>, ValidationError> {
    let mut tail = vec![0i64; 100_000];
    tail[99_999] = 8;

    Ok(vec![
        built(
            "index_out_of_bounds",
            vec![source(&[3, 4])?, index(&[2, 4], &[2, 0, 1, 3, 0, 0, 2, 1])?],
            words(&[0]),
            None,
        ),
        built(
            "negative_index",
            vec![
                source(&[3, 4])?,
                index(&[2, 4], &[2, 0, -1, 2, 0, 0, 2, 1])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "tail_out_of_bounds",
            vec![source(&[8])?, index(&[100_000], &tail)?],
            words(&[0]),
            None,
        ),
        built(
            "dim_out_of_range",
            vec![source(&[3, 4])?, index(&[2, 4], &[0; 8])?],
            words(&[2]),
            None,
        ),
        built(
            "rank_mismatch",
            vec![source(&[3, 4])?, index(&[2], &[0, 1])?],
            words(&[0]),
            None,
        ),
        built(
            "index_dtype",
            vec![source(&[3, 4])?, f32_plain("index", &[2, 4], &[0.0; 8])?],
            words(&[0]),
            None,
        ),
    ])
}

fn index_select_scenarios() -> Result<Vec<Built>, ValidationError> {
    let mut all = select_values()?;
    all.extend(select_layouts()?);
    all.extend(select_errors()?);
    all.extend(super::gather_mask_teams::index_select_teams()?);

    Ok(all)
}

fn select_values() -> Result<Vec<Built>, ValidationError> {
    let embedding = scattered(2048, 4096, 11);

    Ok(vec![
        built(
            "dim0_rows",
            vec![source(&[4, 3])?, index(&[3], &[2, 0, 2])?],
            words(&[0]),
            Some(seed(9)),
        ),
        built(
            "dim1_columns",
            vec![source(&[3, 4])?, index(&[2], &[3, 1])?],
            words(&[1]),
            Some(seed(6)),
        ),
        built(
            "duplicates_negative_axis",
            vec![source(&[5, 2])?, index(&[6], &[4, 4, 0, 1, 4, 0])?],
            words(&[-2]),
            Some(seed(12)),
        ),
        built(
            "negative_zero_seed",
            vec![source(&[3, 2])?, index(&[3], &[2, 2, 0])?],
            words(&[0]),
            Some(vec![-0.0, -0.0, -0.0, -0.0, 4.0, -0.0]),
        ),
        built(
            "nonfinite_values",
            vec![
                f32_leaf("source", &[2, 3], &NONFINITE)?,
                index(&[3], &[2, 0, 2])?,
            ],
            words(&[1]),
            None,
        ),
        built(
            "nonfinite_seed",
            vec![source(&[3, 2])?, index(&[3], &[0, 0, 2])?],
            words(&[0]),
            Some(vec![
                f32::INFINITY,
                1.0,
                f32::NEG_INFINITY,
                f32::NAN,
                2.0,
                3.0,
            ]),
        ),
        built(
            "scalar_index",
            vec![source(&[4])?, index(&[], &[2])?],
            words(&[0]),
            Some(vec![1.5]),
        ),
        built(
            "rank_zero",
            vec![f32_leaf("source", &[], &[7.5])?, index(&[1], &[0])?],
            words(&[0]),
            Some(vec![2.5]),
        ),
        built(
            "empty_result",
            vec![source(&[3, 4])?, index(&[0], &[])?],
            words(&[1]),
            Some(vec![]),
        ),
        built(
            "row_parallel",
            vec![source(&[4096, 64])?, index(&[2048], &embedding)?],
            words(&[0]),
            Some(seed(2048 * 64)),
        ),
        built(
            "large_index",
            vec![
                expanded_f32("source", 2.5, LARGE),
                index(&[3], &[16_777_231, 16_777_219, 0])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "i64_source",
            vec![
                i64_tensor(
                    "source",
                    &[3, 2],
                    &[16_777_217, -5, i64::MAX, i64::MIN, 7, 8],
                )?,
                index(&[3], &[2, 0, 2])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "bool_source",
            vec![
                bool_tensor("source", &[2, 3], &[1, 0, 1, 0, 0, 1])?,
                index(&[2], &[2, 0])?,
            ],
            words(&[1]),
            None,
        ),
    ])
}

fn select_layouts() -> Result<Vec<Built>, ValidationError> {
    let offset_index = built(
        "offset_index",
        vec![
            source(&[5, 2])?,
            sliced_i64("index", &[9, 4, 0, 4, 9], (1, 4)),
        ],
        words(&[0]),
        Some(seed(6)),
    );

    Ok(vec![
        built(
            "transposed_source",
            vec![
                transposed_f32("source", (4, 3), &ramp(12)),
                index(&[2], &[3, 1])?,
            ],
            words(&[1]),
            Some(seed(6)),
        ),
        offset_index,
    ])
}

fn select_errors() -> Result<Vec<Built>, ValidationError> {
    let mut tail = vec![0i64; 100_000];
    tail[99_999] = 8;

    Ok(vec![
        built(
            "index_out_of_bounds",
            vec![source(&[4, 3])?, index(&[3], &[2, 4, 0])?],
            words(&[0]),
            None,
        ),
        built(
            "negative_index",
            vec![source(&[4, 3])?, index(&[3], &[2, -1, 0])?],
            words(&[0]),
            None,
        ),
        built(
            "tail_out_of_bounds",
            vec![source(&[8, 4])?, index(&[100_000], &tail)?],
            words(&[0]),
            None,
        ),
        built(
            "dim_out_of_range",
            vec![source(&[4, 3])?, index(&[1], &[0])?],
            words(&[2]),
            None,
        ),
        built(
            "matrix_index",
            vec![source(&[4, 3])?, index(&[1, 2], &[0, 1])?],
            words(&[0]),
            None,
        ),
        built(
            "scalar_source_two_indices",
            vec![f32_leaf("source", &[], &[1.0])?, index(&[2], &[0, 0])?],
            words(&[0]),
            None,
        ),
        built(
            "index_dtype",
            vec![source(&[4, 3])?, f32_plain("index", &[2], &[0.0, 1.0])?],
            words(&[0]),
            None,
        ),
    ])
}
