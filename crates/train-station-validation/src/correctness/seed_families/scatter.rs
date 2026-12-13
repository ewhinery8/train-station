//! Seed cases of `scatter` and `scatter_add`.
//!
//! The index is an I64 fixture tensor, never routed through F32. The target and
//! the source are tracked leaves. Gradient scenarios with duplicate destinations
//! are separate from the unique-index ones: `scatter` sends a destination's
//! cotangent to its last writer only, where LibTorch sends it to every duplicate,
//! so those scenarios are workspace divergences decided by the gradient oracle.

use crate::ValidationError;
use crate::contract::{ScatterAddValidation, ScatterValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_families::fixture_parts::{
    Built, NONFINITE, Part, automatic, bool_tensor, built, expanded_leaf, f32_leaf, f32_plain,
    i64_tensor, negative_stride, ramp, scattered, seed, sliced_f32, transposed_f32, transposed_i64,
    words,
};
use crate::correctness::seed_families::scatter_support::assemble_scatter;

pub(in crate::correctness) fn scatter_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut all = shared()?;
    all.extend(scatter_only()?);
    let mut cases = assemble_scatter::<ScatterValidation>("scatter", all)?;
    cases.push(automatic::<ScatterValidation>(
        ("scatter", "scatter_cpu"),
        probe()?,
    ));
    cases.push(negative_stride::<ScatterValidation>(
        ("scatter", "scatter_cpu"),
        reversed()?,
    ));

    Ok(cases)
}

pub(in crate::correctness) fn scatter_add_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut all = shared()?;
    all.extend(scatter_add_only()?);
    let mut cases = assemble_scatter::<ScatterAddValidation>("scatter_add", all)?;
    cases.push(automatic::<ScatterAddValidation>(
        ("scatter_add", "scatter_add_cpu"),
        probe()?,
    ));
    cases.push(negative_stride::<ScatterAddValidation>(
        ("scatter_add", "scatter_add_cpu"),
        reversed()?,
    ));

    Ok(cases)
}

fn target(shape: &[usize]) -> Result<Part, ValidationError> {
    f32_leaf("target", shape, &ramp(shape.iter().product()))
}

/// Source values apart from the target's, so a mixed-up read shows.
fn src_values(count: usize) -> Vec<f32> {
    ramp(count).into_iter().map(|value| value + 100.0).collect()
}

fn src(shape: &[usize]) -> Result<Part, ValidationError> {
    f32_leaf("src", shape, &src_values(shape.iter().product()))
}

fn index(shape: &[usize], values: &[i64]) -> Result<Part, ValidationError> {
    i64_tensor("index", shape, values)
}

fn probe() -> Result<Built, ValidationError> {
    Ok(built(
        "automatic",
        vec![target(&[3])?, index(&[2], &[2, 0])?, src(&[2])?],
        words(&[0]),
        None,
    ))
}

fn reversed() -> Result<Built, ValidationError> {
    Ok(built(
        "negative_stride",
        vec![target(&[4])?, index(&[3], &[3, 0, 1])?, src(&[3])?],
        words(&[0]),
        None,
    ))
}

/// Unique along each column of dim 0: `[2, 4]` into `[3, 4]`.
const DIM0_ROWS: [i64; 8] = [1, 0, 2, 0, 0, 2, 1, 1];

/// Scenarios both operations share.
fn shared() -> Result<Vec<Built>, ValidationError> {
    let mut all = values()?;
    all.extend(layouts()?);
    all.extend(teams()?);
    all.extend(errors()?);

    Ok(all)
}

fn values() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "dim0",
            vec![target(&[3, 4])?, index(&[2, 4], &DIM0_ROWS)?, src(&[2, 4])?],
            words(&[0]),
            Some(seed(12)),
        ),
        built(
            "dim1_negative_axis",
            vec![
                target(&[3, 4])?,
                index(&[3, 2], &[3, 1, 0, 2, 1, 0])?,
                src(&[3, 2])?,
            ],
            words(&[-1]),
            Some(seed(12)),
        ),
        built(
            "negative_zero_seed",
            vec![target(&[4])?, index(&[2], &[3, 0])?, src(&[2])?],
            words(&[0]),
            Some(vec![-0.0, -0.0, -0.0, 2.0]),
        ),
        built(
            "nonfinite_values",
            vec![
                f32_leaf("target", &[6], &NONFINITE)?,
                index(&[3], &[5, 1, 0])?,
                f32_leaf("src", &[3], &[f32::NAN, -0.0, f32::INFINITY])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "nonfinite_seed",
            vec![target(&[4])?, index(&[3], &[0, 3, 1])?, src(&[3])?],
            words(&[0]),
            Some(vec![f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 2.0]),
        ),
        built(
            "empty_index",
            vec![target(&[3, 4])?, index(&[2, 0], &[])?, src(&[2, 0])?],
            words(&[0]),
            Some(seed(12)),
        ),
        built(
            "rank_zero",
            vec![
                f32_leaf("target", &[], &[7.5])?,
                index(&[], &[0])?,
                f32_leaf("src", &[], &[2.25])?,
            ],
            words(&[0]),
            Some(vec![2.5]),
        ),
    ])
}

fn layouts() -> Result<Vec<Built>, ValidationError> {
    // The `[2, 4]` index of `DIM0_ROWS` viewed from a stored `[4, 2]`.
    let stored_index = transposed_i64("index", (4, 2), &[1, 0, 0, 2, 2, 1, 0, 1]);
    Ok(vec![
        built(
            "transposed_target",
            vec![
                transposed_f32("target", (4, 3), &ramp(12)),
                index(&[2, 4], &DIM0_ROWS)?,
                src(&[2, 4])?,
            ],
            words(&[0]),
            Some(seed(12)),
        ),
        built(
            "transposed_source",
            vec![
                target(&[3, 4])?,
                index(&[2, 4], &DIM0_ROWS)?,
                transposed_f32("src", (4, 2), &src_values(8)),
            ],
            words(&[0]),
            Some(seed(12)),
        ),
        built(
            "transposed_index",
            vec![target(&[3, 4])?, stored_index, src(&[2, 4])?],
            words(&[0]),
            Some(seed(12)),
        ),
        built(
            "offset_source",
            vec![
                target(&[4])?,
                index(&[3], &[3, 0, 2])?,
                sliced_f32("src", &src_values(6), (1, 4)),
            ],
            words(&[0]),
            Some(seed(4)),
        ),
        // ATen cannot differentiate a source larger than the index (its gradient
        // is index-shaped), so this one is a forward comparison; the gradient is
        // checked by the library tests against the definition.
        built(
            "larger_source",
            vec![target(&[2, 3])?, index(&[1, 2], &[1, 0])?, src(&[3, 4])?],
            words(&[0]),
            None,
        ),
        built(
            "expanded_source",
            vec![
                target(&[2, 3])?,
                index(&[2, 3], &[1, 0, 1, 0, 1, 0])?,
                expanded_leaf("src", 7.5, &[2, 3]),
            ],
            words(&[0]),
            Some(seed(6)),
        ),
    ])
}

/// Team-sized cases in every layout class the timing rows use. Duplicates are
/// dense (`scattered` over the whole axis), so `scatter` gradients diverge.
fn teams() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "row_parallel",
            vec![
                target(&[512, 512])?,
                index(&[512, 512], &scattered(512 * 512, 512, 7))?,
                src(&[512, 512])?,
            ],
            words(&[1]),
            Some(seed(512 * 512)),
        ),
        built(
            "row_parallel_dim0",
            vec![
                target(&[512, 512])?,
                index(&[512, 512], &scattered(512 * 512, 512, 9))?,
                src(&[512, 512])?,
            ],
            words(&[0]),
            Some(seed(512 * 512)),
        ),
        built(
            "row_parallel_mixed",
            vec![
                target(&[256, 300])?,
                index(&[256, 200], &scattered(256 * 200, 300, 11))?,
                src(&[256, 200])?,
            ],
            words(&[1]),
            Some(seed(256 * 300)),
        ),
        built(
            "row_parallel_strided",
            vec![
                transposed_f32("target", (256, 256), &ramp(256 * 256)),
                index(&[256, 256], &scattered(256 * 256, 256, 13))?,
                transposed_f32("src", (256, 256), &src_values(256 * 256)),
            ],
            words(&[0]),
            Some(seed(256 * 256)),
        ),
    ])
}

fn errors() -> Result<Vec<Built>, ValidationError> {
    let mut tail = vec![0i64; 100_000];
    tail[99_999] = 8;
    Ok(vec![
        built(
            "index_out_of_bounds",
            vec![
                target(&[3, 4])?,
                index(&[2, 4], &[2, 0, 1, 3, 0, 0, 2, 1])?,
                src(&[2, 4])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "negative_index",
            vec![
                target(&[3, 4])?,
                index(&[2, 4], &[2, 0, -1, 2, 0, 0, 2, 1])?,
                src(&[2, 4])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "tail_out_of_bounds",
            vec![target(&[8])?, index(&[100_000], &tail)?, src(&[100_000])?],
            words(&[0]),
            None,
        ),
        built(
            "dim_out_of_range",
            vec![target(&[3, 4])?, index(&[2, 4], &[0; 8])?, src(&[2, 4])?],
            words(&[2]),
            None,
        ),
        built(
            "rank_mismatch",
            vec![target(&[3, 4])?, index(&[2], &[0, 1])?, src(&[2, 4])?],
            words(&[0]),
            None,
        ),
        built(
            "index_larger_than_target",
            vec![target(&[3, 4])?, index(&[4, 4], &[0; 16])?, src(&[4, 4])?],
            words(&[1]),
            None,
        ),
        built(
            "index_larger_than_source",
            vec![target(&[3, 4])?, index(&[2, 4], &[0; 8])?, src(&[2, 3])?],
            words(&[0]),
            None,
        ),
        built(
            "index_dtype",
            vec![
                target(&[3, 4])?,
                f32_plain("index", &[2, 4], &[0.0; 8])?,
                src(&[2, 4])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "source_dtype",
            vec![
                target(&[3, 4])?,
                index(&[2, 4], &DIM0_ROWS)?,
                i64_tensor("src", &[2, 4], &[1; 8])?,
            ],
            words(&[0]),
            None,
        ),
    ])
}

fn scatter_only() -> Result<Vec<Built>, ValidationError> {
    let rows = [4, 4, 0, 2, 4, 0, 1, 4];
    Ok(vec![
        built(
            "duplicates",
            vec![target(&[5])?, index(&[8], &rows)?, src(&[8])?],
            words(&[0]),
            None,
        ),
        built(
            "duplicates_winner",
            vec![target(&[5])?, index(&[8], &rows)?, src(&[8])?],
            words(&[0]),
            Some(seed(5)),
        ),
        built(
            "duplicates_base",
            vec![
                target(&[5])?,
                index(&[8], &rows)?,
                f32_plain("src", &[8], &src_values(8))?,
            ],
            words(&[0]),
            Some(seed(5)),
        ),
        built(
            "scalar_with_vector_index",
            vec![
                f32_leaf("target", &[], &[9.0])?,
                index(&[1], &[0])?,
                f32_leaf("src", &[2], &[5.5, 6.5])?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "i64_target",
            vec![
                i64_tensor(
                    "target",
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
                index(&[2, 4], &DIM0_ROWS)?,
                i64_tensor(
                    "src",
                    &[2, 4],
                    &[i64::MAX, i64::MIN, 7, -7, 16_777_219, 8, 9, 10],
                )?,
            ],
            words(&[0]),
            None,
        ),
        built(
            "bool_target",
            vec![
                bool_tensor("target", &[3, 4], &[1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0])?,
                index(&[2, 4], &DIM0_ROWS)?,
                bool_tensor("src", &[2, 4], &[0, 1, 0, 1, 1, 1, 0, 0])?,
            ],
            words(&[0]),
            None,
        ),
    ])
}

fn scatter_add_only() -> Result<Vec<Built>, ValidationError> {
    // Per slot a small value, a huge one and its negative: ascending, `1 + 1e8` loses the
    // small value and the huge pair cancels; descending, the small value survives.
    let long: Vec<f32> = (0..64)
        .map(|position| {
            let huge = 1.0e8 * (1 + position % 4) as f32;
            match position / 4 % 3 {
                0 => 1.0,
                1 => huge,
                _ => -huge,
            }
        })
        .collect();
    let cyclic: Vec<i64> = (0..64).map(|position| position % 4).collect();
    let rows = [4, 4, 0, 2, 4, 0, 1, 4];

    Ok(vec![
        built(
            "duplicates",
            vec![target(&[5])?, index(&[8], &rows)?, src(&[8])?],
            words(&[0]),
            Some(seed(5)),
        ),
        built(
            "order_sensitive",
            vec![
                target(&[4])?,
                index(&[64], &cyclic)?,
                f32_leaf("src", &[64], &long)?,
            ],
            words(&[0]),
            Some(seed(4)),
        ),
        built(
            "negative_zero_values",
            vec![
                f32_leaf("target", &[4], &[-0.0, -0.0, 0.0, -0.0])?,
                index(&[5], &[0, 1, 1, 2, 3])?,
                f32_leaf("src", &[5], &[-0.0, -0.0, 0.0, -0.0, 0.0])?,
            ],
            words(&[0]),
            None,
        ),
    ])
}
