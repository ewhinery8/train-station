//! Seed cases of `masked_scatter_`.
//!
//! The mask is a Bool fixture tensor with no gradient edge. Cases cover the empty
//! and full masks, a mask that broadcasts onto the target, strided targets, masks
//! and sources, a source longer than the selection, unselected NaN and infinity
//! that must only be copied, and sizes that cross the 32768-position block.

use crate::ValidationError;
use crate::contract::MaskedScatterValidation;
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_families::fixture_parts::{
    Built, Part, automatic, bool_tensor, built, expanded_bool, f32_leaf, f32_plain, i64_tensor,
    negative_stride, periodic, ramp, seed, sliced_f32, transposed_bool, transposed_f32,
};
use crate::correctness::seed_families::scatter_support::assemble_scatter;

const MIXED: [f32; 8] = [
    f32::NAN,
    f32::INFINITY,
    -0.0,
    5.0,
    f32::NEG_INFINITY,
    6.0,
    1.0e-40,
    7.0,
];
const PICK: [u8; 8] = [0, 0, 1, 1, 0, 1, 1, 1];
const BLOCK: usize = 32_768;

pub(in crate::correctness) fn masked_scatter_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut all = shapes()?;
    all.extend(layouts()?);
    all.extend(values()?);
    all.extend(blocks()?);
    all.extend(errors()?);
    let mut cases = assemble_scatter::<MaskedScatterValidation>("masked_scatter", all)?;

    let probe = built(
        "automatic",
        vec![target(&[4])?, mask(&[4], &[1, 0, 1, 1])?, source(&[3])?],
        Vec::new(),
        None,
    );
    cases.push(automatic::<MaskedScatterValidation>(
        ("masked_scatter", "masked_scatter_cpu"),
        probe,
    ));

    let reversed = built(
        "negative_stride",
        vec![
            target(&[6])?,
            mask(&[6], &[1, 0, 1, 1, 0, 1])?,
            source(&[4])?,
        ],
        Vec::new(),
        None,
    );
    cases.push(negative_stride::<MaskedScatterValidation>(
        ("masked_scatter", "masked_scatter_cpu"),
        reversed,
    ));

    Ok(cases)
}

fn target(shape: &[usize]) -> Result<Part, ValidationError> {
    f32_leaf("target", shape, &ramp(shape.iter().product()))
}

fn source_values(count: usize) -> Vec<f32> {
    ramp(count).into_iter().map(|value| value + 100.0).collect()
}

fn source(shape: &[usize]) -> Result<Part, ValidationError> {
    f32_leaf("source", shape, &source_values(shape.iter().product()))
}

fn mask(shape: &[usize], values: &[u8]) -> Result<Part, ValidationError> {
    bool_tensor("mask", shape, values)
}

fn shapes() -> Result<Vec<Built>, ValidationError> {
    let eight = [1, 0, 1, 1, 0, 0, 1, 0];
    let row = [1, 0, 1, 1];
    Ok(vec![
        built(
            "contiguous",
            vec![target(&[8])?, mask(&[8], &eight)?, source(&[4])?],
            Vec::new(),
            Some(seed(8)),
        ),
        built(
            "all_false",
            vec![target(&[8])?, mask(&[8], &[0; 8])?, source(&[3])?],
            Vec::new(),
            Some(seed(8)),
        ),
        built(
            "all_true",
            vec![target(&[8])?, mask(&[8], &[1; 8])?, source(&[8])?],
            Vec::new(),
            Some(seed(8)),
        ),
        built(
            "empty_target",
            vec![target(&[0, 3])?, mask(&[3], &[1, 0, 1])?, source(&[2])?],
            Vec::new(),
            Some(vec![]),
        ),
        built(
            "rank_zero",
            vec![
                f32_leaf("target", &[], &[7.5])?,
                mask(&[], &[1])?,
                source(&[1])?,
            ],
            Vec::new(),
            Some(vec![2.5]),
        ),
        built(
            "broadcast_mask",
            vec![target(&[3, 4])?, mask(&[1, 4], &row)?, source(&[9])?],
            Vec::new(),
            Some(seed(12)),
        ),
        built(
            "broadcast_rank",
            vec![target(&[2, 3, 4])?, mask(&[4], &row)?, source(&[3, 6])?],
            Vec::new(),
            Some(seed(24)),
        ),
        built(
            "expanded_mask",
            vec![target(&[6])?, expanded_bool("mask", 1, 6), source(&[6])?],
            Vec::new(),
            Some(seed(6)),
        ),
        built(
            "longer_source",
            vec![target(&[4])?, mask(&[4], &[1, 1, 0, 1])?, source(&[7])?],
            Vec::new(),
            Some(seed(4)),
        ),
    ])
}

fn layouts() -> Result<Vec<Built>, ValidationError> {
    let flags = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0];
    Ok(vec![
        built(
            "transposed_target",
            vec![
                transposed_f32("target", (4, 3), &ramp(12)),
                mask(&[3, 4], &flags)?,
                source(&[7])?,
            ],
            Vec::new(),
            Some(seed(12)),
        ),
        built(
            "transposed_mask",
            vec![
                target(&[3, 4])?,
                transposed_bool("mask", (4, 3), &flags),
                source(&[7])?,
            ],
            Vec::new(),
            Some(seed(12)),
        ),
        built(
            "transposed_source",
            vec![
                target(&[3, 4])?,
                mask(&[3, 4], &flags)?,
                transposed_f32("source", (4, 2), &source_values(8)),
            ],
            Vec::new(),
            Some(seed(12)),
        ),
        built(
            "offset_source",
            vec![
                target(&[3, 4])?,
                mask(&[3, 4], &flags)?,
                sliced_f32("source", &source_values(12), (2, 10)),
            ],
            Vec::new(),
            Some(seed(12)),
        ),
    ])
}

fn values() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "nonfinite_unselected",
            vec![
                f32_leaf("target", &[8], &MIXED)?,
                mask(&[8], &PICK)?,
                source(&[5])?,
            ],
            Vec::new(),
            Some(seed(8)),
        ),
        built(
            "nonfinite_selected",
            vec![
                target(&[8])?,
                mask(&[8], &PICK)?,
                f32_leaf(
                    "source",
                    &[5],
                    &[f32::NAN, -0.0, f32::INFINITY, 1.0e-40, 2.0],
                )?,
            ],
            Vec::new(),
            None,
        ),
        built(
            "negative_zero_seed",
            vec![
                target(&[6])?,
                mask(&[6], &[1, 0, 1, 0, 0, 1])?,
                source(&[3])?,
            ],
            Vec::new(),
            Some(vec![-0.0, -0.0, -0.0, 4.0, -0.0, -0.0]),
        ),
        built(
            "i64_target",
            vec![
                i64_tensor("target", &[6], &[16_777_217, -5, i64::MAX, i64::MIN, 0, 1])?,
                mask(&[6], &[1, 0, 1, 0, 1, 0])?,
                i64_tensor("source", &[4], &[i64::MIN, 16_777_219, i64::MAX, 7])?,
            ],
            Vec::new(),
            None,
        ),
        built(
            "bool_target",
            vec![
                bool_tensor("target", &[6], &[1, 0, 1, 1, 0, 0])?,
                mask(&[6], &[0, 1, 1, 0, 1, 0])?,
                bool_tensor("source", &[4], &[1, 0, 1, 1])?,
            ],
            Vec::new(),
            None,
        ),
    ])
}

/// A position count, its mask and a source of the target's shape (longer than the
/// selection, and the layout class the timing rows pair with).
fn sized(positions: usize, period: usize) -> Result<(Part, Part, Part), ValidationError> {
    let flags = periodic(positions, period, 1);
    Ok((
        target(&[positions])?,
        mask(&[positions], &flags)?,
        source(&[positions])?,
    ))
}

fn blocks() -> Result<Vec<Built>, ValidationError> {
    let sized_case = |name, positions: usize, period, graded: bool| {
        let (target, mask, source) = sized(positions, period)?;
        let seed = graded.then(|| seed(positions));
        Ok::<_, ValidationError>(built(name, vec![target, mask, source], Vec::new(), seed))
    };
    let multi = sized_case("multi_block", 8 * BLOCK, 3, true)?;
    let sparse = sized_case("sparse", 8 * BLOCK, 100, false)?;
    let dense = sized_case("dense", 8 * BLOCK, 1, true)?;
    let exact = sized_case("block_exact", BLOCK, 3, false)?;
    let plus_one = sized_case("block_plus_one", BLOCK + 1, 3, false)?;

    // A row mask broadcast over eight blocks of a `[256, 1024]` target.
    let row = periodic(1024, 3, 1);
    let mixed = built(
        "multi_block_mixed",
        vec![
            target(&[256, 1024])?,
            mask(&[1024], &row)?,
            source(&[256, 1024])?,
        ],
        Vec::new(),
        Some(seed(256 * 1024)),
    );
    let flags = periodic(512 * 512, 3, 1);
    let strided = built(
        "multi_block_strided",
        vec![
            transposed_f32("target", (512, 512), &ramp(512 * 512)),
            mask(&[512, 512], &flags)?,
            source(&[512, 512])?,
        ],
        Vec::new(),
        Some(seed(512 * 512)),
    );

    Ok(vec![multi, sparse, dense, exact, plus_one, mixed, strided])
}

fn errors() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "source_too_short",
            vec![target(&[4])?, mask(&[4], &[1, 1, 1, 0])?, source(&[2])?],
            Vec::new(),
            None,
        ),
        built(
            "mask_not_bool",
            vec![
                target(&[4])?,
                f32_plain("mask", &[4], &[1.0, 0.0, 1.0, 0.0])?,
                source(&[2])?,
            ],
            Vec::new(),
            None,
        ),
        built(
            "mask_larger_than_target",
            vec![
                target(&[3])?,
                mask(&[2, 3], &[1, 0, 1, 0, 1, 0])?,
                source(&[3])?,
            ],
            Vec::new(),
            None,
        ),
        built(
            "source_dtype",
            vec![
                target(&[4])?,
                mask(&[4], &[1, 0, 1, 0])?,
                i64_tensor("source", &[2], &[1, 2])?,
            ],
            Vec::new(),
            None,
        ),
    ])
}
