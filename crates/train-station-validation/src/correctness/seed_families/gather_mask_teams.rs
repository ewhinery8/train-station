//! Team-sized seed cases in every layout class the timing rows use.
//!
//! The timing eligibility check pairs a timed row's operation, shape class and
//! kernel configuration with a passing validated case. Cases of 32768 positions
//! and more admit the 2 and 4 worker teams, so each class (same shapes, mixed
//! shapes, strided source) has a forced-team case with a LibTorch comparison,
//! an oracle verdict and a seeded gradient.

use crate::ValidationError;
use crate::correctness::seed_families::fixture_parts::{
    Built, Part, bool_tensor, built, f32_leaf, ramp, scattered, seed, transposed_f32, words,
};

fn source(shape: &[usize]) -> Result<Part, ValidationError> {
    f32_leaf("source", shape, &ramp(shape.iter().product()))
}

fn index(shape: &[usize], values: &[i64]) -> Result<Part, ValidationError> {
    super::fixture_parts::i64_tensor("index", shape, values)
}

fn mask(shape: &[usize], values: &[u8]) -> Result<Part, ValidationError> {
    bool_tensor("mask", shape, values)
}

fn pattern(count: usize, period: usize) -> Vec<u8> {
    super::fixture_parts::periodic(count, period, 1)
}

/// `gather`: different shapes and a transposed source.
pub(super) fn gather_teams() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![
        built(
            "row_parallel_mixed",
            vec![
                source(&[256, 300])?,
                index(&[256, 200], &scattered(256 * 200, 300, 11))?,
            ],
            words(&[1]),
            Some(seed(256 * 200)),
        ),
        built(
            "row_parallel_strided",
            vec![
                transposed_f32("source", (256, 256), &ramp(256 * 256)),
                index(&[256, 256], &scattered(256 * 256, 256, 13))?,
            ],
            words(&[0]),
            Some(seed(256 * 256)),
        ),
    ])
}

/// `index_select`: a transposed source.
pub(super) fn index_select_teams() -> Result<Vec<Built>, ValidationError> {
    Ok(vec![built(
        "row_parallel_strided",
        vec![
            transposed_f32("source", (256, 256), &ramp(256 * 256)),
            index(&[256], &scattered(256, 256, 17))?,
        ],
        words(&[0]),
        Some(seed(256 * 256)),
    )])
}

/// `masked_select`: a broadcast mask, a broadcast source and a transposed source over eight blocks.
pub(super) fn masked_select_teams() -> Result<Vec<Built>, ValidationError> {
    let picked = |period| {
        pattern(512 * 512, period)
            .iter()
            .filter(|&&byte| byte != 0)
            .count()
    };
    Ok(vec![
        built(
            "multi_block_mixed",
            vec![source(&[256, 1024])?, mask(&[1024], &pattern(1024, 3))?],
            Vec::new(),
            Some(seed(
                256 * pattern(1024, 3).iter().filter(|&&byte| byte != 0).count(),
            )),
        ),
        built(
            "multi_block_source_broadcast",
            vec![
                source(&[1024])?,
                mask(&[256, 1024], &pattern(256 * 1024, 3))?,
            ],
            Vec::new(),
            Some(seed(
                pattern(256 * 1024, 3)
                    .iter()
                    .filter(|&&byte| byte != 0)
                    .count(),
            )),
        ),
        built(
            "multi_block_strided",
            vec![
                transposed_f32("source", (512, 512), &ramp(512 * 512)),
                mask(&[512, 512], &pattern(512 * 512, 3))?,
            ],
            Vec::new(),
            Some(seed(picked(3))),
        ),
    ])
}

/// `masked_fill`: a broadcast mask and a transposed target.
pub(super) fn masked_fill_teams() -> Result<Vec<Built>, ValidationError> {
    let value = 6.5f32.to_le_bytes().to_vec();
    Ok(vec![
        built(
            "row_parallel_mixed",
            vec![source(&[256, 256])?, mask(&[256], &pattern(256, 2))?],
            value.clone(),
            Some(seed(256 * 256)),
        ),
        built(
            "row_parallel_strided",
            vec![
                transposed_f32("source", (256, 256), &ramp(256 * 256)),
                mask(&[256, 256], &pattern(256 * 256, 2))?,
            ],
            value,
            Some(seed(256 * 256)),
        ),
    ])
}
