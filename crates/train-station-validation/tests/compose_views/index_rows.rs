//! Basic indexing and indexed assignment against LibTorch 2.14.
//!
//! Positive steps only: ATen `applySlice` rejects `step <= 0`, so negative
//! steps are checked by the crate tests and the independent oracle instead.
//! Seeds are nonuniform so a reversed or transposed gradient map cannot pass,
//! and one seed is `-0` because the harness compares gradient bytes.

use super::{Case, OMIT, bool_row, f32_row, i64_row, offset_line, row, spec_words, transposed};

const GRID: [f32; 12] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];

pub(super) fn index_rows() -> Vec<Case> {
    vec![
        row(
            "index-step-two-nonuniform",
            "index",
            spec_words(&[[1, OMIT, OMIT, 2]]),
            vec![f32_row(&[5], &[0.0, 1.0, 2.0, 3.0, 4.0])],
            Some((&[3], &[1.0, 2.0, 3.0])),
        ),
        row(
            "index-grid-nonuniform",
            "index",
            spec_words(&[[1, 1, OMIT, 1], [1, OMIT, OMIT, 2]]),
            vec![f32_row(&[3, 4], &GRID)],
            Some((&[2, 2], &[1.0, 2.0, 3.0, 4.0])),
        ),
        row(
            "index-negative-zero-seed",
            "index",
            spec_words(&[[1, 1, 3, 1]]),
            vec![f32_row(&[4], &[1.0, 2.0, 3.0, 4.0])],
            Some((&[2], &[-0.0, -0.0])),
        ),
        row(
            "index-rank-zero",
            "index",
            spec_words(&[[0, -2, 0, 0]]),
            vec![f32_row(&[3], &[7.0, 8.0, 9.0])],
            Some((&[], &[2.5])),
        ),
        row(
            "index-transposed-base",
            "index",
            spec_words(&[[1, 1, 3, 1], [1, 0, 2, 1]]),
            vec![transposed([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])],
            Some((&[2, 2], &[1.0, 2.0, 3.0, 4.0])),
        ),
        row(
            "index-offset-base",
            "index",
            spec_words(&[[1, 1, 4, 2]]),
            vec![offset_line()],
            Some((&[2], &[3.0, 5.0])),
        ),
        row(
            "index-i64",
            "index",
            spec_words(&[[1, OMIT, OMIT, 2]]),
            vec![i64_row(&[4], &[10, -20, 16_777_217, 40])],
            None,
        ),
        row(
            "index-bool",
            "index",
            spec_words(&[[1, 1, OMIT, 1]]),
            vec![bool_row(&[3], &[1, 0, 1])],
            None,
        ),
    ]
}

pub(super) fn set_index_rows() -> Vec<Case> {
    let nonuniform: &[f32] = &[1.0, 2.0, 3.0, 4.0];
    vec![
        row(
            "set-index-leading-one-value",
            "set_index",
            spec_words(&[[0, 2, 0, 0]]),
            vec![f32_row(&[4], &[1.0, 2.0, 3.0, 4.0]), f32_row(&[1], &[9.0])],
            Some((&[4], nonuniform)),
        ),
        row(
            "set-index-leading-ones-slice",
            "set_index",
            spec_words(&[[1, 1, 3, 1]]),
            vec![
                f32_row(&[4], &[1.0, 2.0, 3.0, 4.0]),
                f32_row(&[1, 1, 2], &[8.0, 9.0]),
            ],
            Some((&[4], nonuniform)),
        ),
        row(
            "set-index-broadcast-vjp",
            "set_index",
            spec_words(&[[1, OMIT, OMIT, 1], [1, 1, OMIT, 1]]),
            vec![
                f32_row(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                f32_row(&[2], &[7.0, 8.0]),
            ],
            Some((&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ),
        row(
            "set-index-unit-value-over-slice",
            "set_index",
            spec_words(&[[1, 0, 3, 1]]),
            vec![f32_row(&[3], &[1.0, 2.0, 3.0]), f32_row(&[1, 1], &[5.0])],
            Some((&[3], &[1.0, 2.0, 4.0])),
        ),
        row(
            "set-index-transposed-base",
            "set_index",
            spec_words(&[[1, 1, OMIT, 1]]),
            vec![
                transposed([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
                f32_row(&[2], &[7.0, 8.0]),
            ],
            Some((&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ),
        row(
            "set-index-offset-base",
            "set_index",
            spec_words(&[[1, 1, 3, 1]]),
            vec![offset_line(), f32_row(&[2], &[7.0, 8.0])],
            Some((&[5], &[1.0, 2.0, 3.0, 4.0, 5.0])),
        ),
        row(
            "set-index-negative-zero-seed",
            "set_index",
            spec_words(&[[1, 1, 3, 1]]),
            vec![
                f32_row(&[4], &[1.0, 2.0, 3.0, 4.0]),
                f32_row(&[2], &[8.0, 9.0]),
            ],
            Some((&[4], &[-0.0, -0.0, -0.0, -0.0])),
        ),
        row(
            "set-index-i64",
            "set_index",
            spec_words(&[[0, -1, 0, 0]]),
            vec![i64_row(&[3], &[10, 20, 30]), i64_row(&[1], &[i64::MIN])],
            None,
        ),
        row(
            "set-index-bool",
            "set_index",
            spec_words(&[[1, 1, 3, 1]]),
            vec![bool_row(&[3], &[0, 0, 0]), bool_row(&[1], &[1])],
            None,
        ),
    ]
}
