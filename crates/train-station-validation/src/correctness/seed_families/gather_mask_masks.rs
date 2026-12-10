//! Seed cases of `masked_select` and `masked_fill_`.
//!
//! The mask is a Bool fixture tensor with no gradient edge. Cases cover the
//! empty and full masks, a mask and a source that broadcast against each other,
//! strided masks and sources, unselected NaN and infinity that must only be
//! copied, and sizes that cross the 32768-position discovery block.

use crate::ValidationError;
use crate::contract::{MaskedFillValidation, MaskedSelectValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_families::fixture_parts::{
    Built, Part, automatic, bool_tensor, built, expanded_bool, f32_leaf, f32_plain, i64_tensor,
    negative_stride, periodic, ramp, seed, signed_seed, sliced_bool, sliced_f32, transposed_bool,
    transposed_f32,
};
use crate::correctness::seed_families::gather_mask_support::assemble;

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

pub(in crate::correctness) fn masked_select_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = assemble::<MaskedSelectValidation>("masked_select", select_scenarios()?)?;

    let probe = built(
        "automatic",
        vec![source(&[4])?, mask(&[4], &[1, 0, 1, 1])?],
        Vec::new(),
        None,
    );
    cases.push(automatic::<MaskedSelectValidation>(
        ("masked_select", "masked_select_cpu"),
        probe,
    ));

    let reversed = built(
        "negative_stride",
        vec![source(&[6])?, mask(&[6], &[1, 0, 1, 1, 0, 1])?],
        Vec::new(),
        None,
    );
    cases.push(negative_stride::<MaskedSelectValidation>(
        ("masked_select", "masked_select_cpu"),
        reversed,
    ));

    Ok(cases)
}

pub(in crate::correctness) fn masked_fill_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = assemble::<MaskedFillValidation>("masked_fill", fill_scenarios()?)?;

    let probe = built(
        "automatic",
        vec![source(&[4])?, mask(&[4], &[1, 0, 1, 1])?],
        value(2.0),
        None,
    );
    cases.push(automatic::<MaskedFillValidation>(
        ("masked_fill", "masked_fill_cpu"),
        probe,
    ));

    let reversed = built(
        "negative_stride",
        vec![source(&[6])?, mask(&[6], &[1, 0, 1, 1, 0, 1])?],
        value(2.0),
        None,
    );
    cases.push(negative_stride::<MaskedFillValidation>(
        ("masked_fill", "masked_fill_cpu"),
        reversed,
    ));

    Ok(cases)
}

fn source(shape: &[usize]) -> Result<Part, ValidationError> {
    f32_leaf("source", shape, &ramp(shape.iter().product()))
}

fn mask(shape: &[usize], values: &[u8]) -> Result<Part, ValidationError> {
    bool_tensor("mask", shape, values)
}

fn ones(count: usize) -> Vec<u8> {
    vec![1; count]
}

fn count(values: &[u8]) -> usize {
    values.iter().filter(|&&byte| byte != 0).count()
}

fn select_scenarios() -> Result<Vec<Built>, ValidationError> {
    let mut all = select_shapes()?;
    all.extend(select_values()?);
    all.extend(select_blocks()?);
    all.extend(select_errors()?);
    all.extend(super::gather_mask_teams::masked_select_teams()?);

    Ok(all)
}

fn select_shapes() -> Result<Vec<Built>, ValidationError> {
    let eight = [1, 0, 1, 1, 0, 0, 1, 0];
    let row = [1, 0, 1, 1];
    let column = [1, 0, 1];

    let expanded_mask = built(
        "expanded_mask",
        vec![source(&[6])?, expanded_bool("mask", 1, 6)],
        Vec::new(),
        Some(seed(6)),
    );

    Ok(vec![
        built(
            "contiguous",
            vec![source(&[8])?, mask(&[8], &eight)?],
            Vec::new(),
            Some(seed(4)),
        ),
        built(
            "all_false",
            vec![source(&[8])?, mask(&[8], &[0; 8])?],
            Vec::new(),
            Some(vec![]),
        ),
        built(
            "all_true",
            vec![source(&[8])?, mask(&[8], &ones(8))?],
            Vec::new(),
            Some(seed(8)),
        ),
        built(
            "empty_source",
            vec![source(&[0])?, mask(&[0], &[])?],
            Vec::new(),
            Some(vec![]),
        ),
        built(
            "rank_zero",
            vec![f32_leaf("source", &[], &[7.5])?, mask(&[], &[1])?],
            Vec::new(),
            Some(vec![2.5]),
        ),
        built(
            "broadcast_mask",
            vec![source(&[3, 4])?, mask(&[1, 4], &row)?],
            Vec::new(),
            Some(seed(9)),
        ),
        built(
            "broadcast_source",
            vec![source(&[3, 1])?, mask(&[3, 4], &periodic(12, 2, 0))?],
            Vec::new(),
            Some(seed(6)),
        ),
        built(
            "broadcast_both",
            vec![source(&[2, 1])?, mask(&[1, 3], &column)?],
            Vec::new(),
            Some(seed(4)),
        ),
        built(
            "rank_broadcast",
            vec![source(&[4])?, mask(&[2, 3, 4], &periodic(24, 3, 1))?],
            Vec::new(),
            Some(seed(8)),
        ),
        built(
            "transposed_mask",
            vec![
                source(&[3, 4])?,
                transposed_bool("mask", (4, 3), &periodic(12, 3, 2)),
            ],
            Vec::new(),
            Some(seed(4)),
        ),
        built(
            "transposed_source",
            vec![
                transposed_f32("source", (4, 3), &ramp(12)),
                mask(&[3, 4], &periodic(12, 2, 1))?,
            ],
            Vec::new(),
            Some(seed(6)),
        ),
        expanded_mask,
    ])
}

fn select_values() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "nonfinite_unselected",
            vec![f32_leaf("source", &[8], &MIXED)?, mask(&[8], &PICK)?],
            Vec::new(),
            Some(seed(count(&PICK))),
        ),
        built(
            "nonfinite_selected",
            vec![f32_leaf("source", &[8], &MIXED)?, mask(&[8], &ones(8))?],
            Vec::new(),
            None,
        ),
        built(
            "negative_zero_seed",
            vec![source(&[6])?, mask(&[6], &[1, 1, 0, 1, 0, 1])?],
            Vec::new(),
            Some(vec![-0.0, 1.5, -0.0, 2.5]),
        ),
        built(
            "i64_source",
            vec![
                i64_tensor(
                    "source",
                    &[2, 3],
                    &[16_777_217, -5, i64::MAX, i64::MIN, 7, 8],
                )?,
                mask(&[2, 3], &[1, 0, 1, 1, 0, 1])?,
            ],
            Vec::new(),
            None,
        ),
        built(
            "bool_source",
            vec![
                bool_tensor("source", &[2, 3], &[1, 0, 1, 0, 0, 1])?,
                mask(&[1, 3], &[1, 1, 0])?,
            ],
            Vec::new(),
            None,
        ),
    ])
}

/// Sizes around the discovery block (32768 positions) and a team of blocks.
fn select_blocks() -> Result<Vec<Built>, ValidationError> {
    let wide = periodic(100_000, 3, 0);

    let dense: Vec<u8> = (0..70_000)
        .map(|index| u8::from(index % 100 != 7))
        .collect();
    let sparse = periodic(70_000, 100, 3);

    Ok(vec![
        built(
            "multi_block",
            vec![source(&[100_000])?, mask(&[100_000], &wide)?],
            Vec::new(),
            Some(seed(count(&wide))),
        ),
        built(
            "sparse",
            vec![source(&[70_000])?, mask(&[70_000], &sparse)?],
            Vec::new(),
            None,
        ),
        built(
            "dense",
            vec![source(&[70_000])?, mask(&[70_000], &dense)?],
            Vec::new(),
            Some(seed(count(&dense))),
        ),
        built(
            "block_exact",
            vec![
                source(&[32_768])?,
                mask(&[32_768], &periodic(32_768, 2, 1))?,
            ],
            Vec::new(),
            None,
        ),
        built(
            "block_plus_one",
            vec![
                source(&[32_769])?,
                mask(&[32_769], &periodic(32_769, 2, 0))?,
            ],
            Vec::new(),
            None,
        ),
    ])
}

fn select_errors() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "mask_not_bool",
            vec![
                source(&[4])?,
                f32_plain("mask", &[4], &[1.0, 0.0, 1.0, 0.0])?,
            ],
            Vec::new(),
            None,
        ),
        built(
            "shapes_do_not_broadcast",
            vec![source(&[3])?, mask(&[4], &[1, 0, 1, 0])?],
            Vec::new(),
            None,
        ),
    ])
}

fn value(fill: f32) -> Vec<u8> {
    fill.to_le_bytes().to_vec()
}

fn fill_scenarios() -> Result<Vec<Built>, ValidationError> {
    let mut all = fill_shapes()?;
    all.extend(fill_values()?);
    all.extend(fill_errors()?);
    all.extend(super::gather_mask_teams::masked_fill_teams()?);

    Ok(all)
}

fn fill_shapes() -> Result<Vec<Built>, ValidationError> {
    let eight = [1, 0, 1, 1, 0, 0, 1, 0];
    let large = periodic(512 * 512, 2, 0);

    let expanded_mask = built(
        "expanded_mask",
        vec![source(&[6])?, expanded_bool("mask", 1, 6)],
        value(9.5),
        Some(seed(6)),
    );

    Ok(vec![
        built(
            "contiguous",
            vec![source(&[8])?, mask(&[8], &eight)?],
            value(7.5),
            Some(seed(8)),
        ),
        built(
            "broadcast_mask",
            vec![source(&[3, 4])?, mask(&[1, 4], &[1, 0, 1, 1])?],
            value(-2.5),
            Some(seed(12)),
        ),
        built(
            "broadcast_rank",
            vec![source(&[3, 4])?, mask(&[4], &[0, 1, 1, 0])?],
            value(4.0),
            Some(seed(12)),
        ),
        built(
            "all_true",
            vec![source(&[8])?, mask(&[8], &ones(8))?],
            value(1.5),
            Some(seed(8)),
        ),
        built(
            "all_false",
            vec![source(&[8])?, mask(&[8], &[0; 8])?],
            value(1.5),
            Some(seed(8)),
        ),
        built(
            "empty",
            vec![source(&[0])?, mask(&[0], &[])?],
            value(1.5),
            Some(vec![]),
        ),
        built(
            "rank_zero",
            vec![f32_leaf("source", &[], &[7.5])?, mask(&[], &[1])?],
            value(2.5),
            Some(vec![3.5]),
        ),
        built(
            "transposed_source",
            vec![
                transposed_f32("source", (4, 3), &ramp(12)),
                mask(&[3, 4], &periodic(12, 2, 1))?,
            ],
            value(8.5),
            Some(seed(12)),
        ),
        built(
            "transposed_mask",
            vec![
                source(&[3, 4])?,
                transposed_bool("mask", (4, 3), &periodic(12, 3, 2)),
            ],
            value(8.5),
            Some(seed(12)),
        ),
        expanded_mask,
        built(
            "row_parallel",
            vec![source(&[512, 512])?, mask(&[512, 512], &large)?],
            value(3.25),
            Some(seed(512 * 512)),
        ),
    ])
}

fn fill_values() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "negative_zero",
            vec![
                f32_leaf("source", &[4], &[-0.0, 1.0, -0.0, 2.0])?,
                mask(&[4], &[0, 1, 0, 0])?,
            ],
            value(-0.0),
            Some(vec![-0.0, 1.5, -0.0, 2.5]),
        ),
        built(
            "nonfinite_value",
            vec![source(&[6])?, mask(&[6], &[1, 0, 1, 0, 1, 0])?],
            value(f32::NAN),
            None,
        ),
        built(
            "nonfinite_source",
            vec![f32_leaf("source", &[8], &MIXED)?, mask(&[8], &PICK)?],
            value(f32::INFINITY),
            Some(seed(8)),
        ),
        built(
            "infinite_value",
            vec![f32_leaf("source", &[8], &MIXED)?, mask(&[8], &PICK)?],
            value(f32::NEG_INFINITY),
            Some(signed_seed(8)),
        ),
        built(
            "signed_seed",
            vec![source(&[3, 4])?, mask(&[1, 4], &[1, 0, 0, 1])?],
            value(2.5),
            Some(signed_seed(12)),
        ),
        built(
            "offset_source",
            vec![
                sliced_f32("source", &ramp(6), (1, 5)),
                mask(&[4], &[1, 0, 1, 1])?,
            ],
            value(-3.5),
            Some(signed_seed(4)),
        ),
        built(
            "offset_mask",
            vec![
                source(&[4])?,
                sliced_bool("mask", &[1, 0, 1, 1, 0, 1], (1, 5)),
            ],
            value(-3.5),
            Some(signed_seed(4)),
        ),
        built(
            "empty_broadcast",
            vec![source(&[0, 3])?, mask(&[3], &[1, 0, 1])?],
            value(1.5),
            Some(vec![]),
        ),
    ])
}

fn fill_errors() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "mask_not_bool",
            vec![
                source(&[4])?,
                f32_plain("mask", &[4], &[1.0, 0.0, 1.0, 0.0])?,
            ],
            value(1.0),
            None,
        ),
        built(
            "mask_larger_than_target",
            vec![source(&[3])?, mask(&[2, 3], &[1, 0, 1, 0, 1, 0])?],
            value(1.0),
            None,
        ),
        built(
            "target_larger_than_mask",
            vec![source(&[2, 1])?, mask(&[2, 3], &[1, 0, 1, 0, 1, 0])?],
            value(1.0),
            None,
        ),
    ])
}
