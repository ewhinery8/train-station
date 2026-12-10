//! `index_select` rows: whole slices along one axis chosen by an I64 vector.

use train_station::ErrorKind;

use crate::common::selection_rows::{
    Case, bool_in, bool_transposed, f32_in, f32_plain, f32_transposed, i64_in, i64_sliced,
    i64_transposed, ramp, row, seed, words,
};

const NONFINITE: [f32; 6] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    -0.0,
    1.0e-40,
    3.0,
];
const WIDE: [i64; 5] = [16_777_217, -5, i64::MAX, i64::MIN, 0];

pub fn index_select_rows() -> Vec<Case> {
    let mut all = index_select_rows_a();
    all.extend(index_select_rows_b());
    all
}

fn index_select_rows_a() -> Vec<Case> {
    vec![
        row(
            "index-select-dim0",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[4, 3], &ramp(12)), i64_in(&[3], &[2, 0, 2])],
            ),
        )
        .seeded(&[3, 3], seed(9)),
        row(
            "index-select-dim1",
            "index_select",
            (
                words(&[1]),
                vec![f32_in(&[3, 4], &ramp(12)), i64_in(&[2], &[3, 1])],
            ),
        )
        .seeded(&[3, 2], seed(6)),
        row(
            "index-select-duplicates-negative-axis",
            "index_select",
            (
                words(&[-2]),
                vec![
                    f32_in(&[5, 2], &ramp(10)),
                    i64_in(&[6], &[4, 4, 0, 1, 4, 0]),
                ],
            ),
        )
        .seeded(&[6, 2], seed(12)),
        row(
            "index-select-three-d",
            "index_select",
            (
                words(&[1]),
                vec![f32_in(&[2, 3, 2], &ramp(12)), i64_in(&[4], &[2, 2, 0, 1])],
            ),
        )
        .seeded(&[2, 4, 2], seed(16)),
        row(
            "index-select-negative-zero-seed",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[3, 2], &ramp(6)), i64_in(&[3], &[2, 2, 0])],
            ),
        )
        .seeded(&[3, 2], vec![-0.0, -0.0, -0.0, -0.0, 4.0, -0.0]),
        row(
            "index-select-nonfinite-values",
            "index_select",
            (
                words(&[1]),
                vec![f32_in(&[2, 3], &NONFINITE), i64_in(&[3], &[2, 0, 2])],
            ),
        ),
        row(
            "index-select-nonfinite-seed",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[3, 2], &ramp(6)), i64_in(&[3], &[0, 0, 2])],
            ),
        )
        .seeded(
            &[3, 2],
            vec![f32::INFINITY, 1.0, f32::NEG_INFINITY, f32::NAN, 2.0, 3.0],
        ),
        row(
            "index-select-transposed-source",
            "index_select",
            (
                words(&[1]),
                vec![f32_transposed((4, 3), &ramp(12)), i64_in(&[2], &[3, 1])],
            ),
        )
        .seeded(&[3, 2], seed(6)),
    ]
}

fn index_select_rows_b() -> Vec<Case> {
    vec![
        row(
            "index-select-offset-index",
            "index_select",
            (
                words(&[0]),
                vec![
                    f32_in(&[5, 2], &ramp(10)),
                    i64_sliced(&[9, 4, 0, 4, 9], (1, 4)),
                ],
            ),
        )
        .seeded(&[3, 2], seed(6)),
        row(
            "index-select-scalar-index",
            "index_select",
            (words(&[0]), vec![f32_in(&[4], &ramp(4)), i64_in(&[], &[2])]),
        )
        .seeded(&[1], vec![1.5]),
        row(
            "index-select-rank-zero",
            "index_select",
            (words(&[0]), vec![f32_in(&[], &[7.5]), i64_in(&[1], &[0])]),
        )
        .seeded(&[], vec![2.5]),
        row(
            "index-select-empty-result",
            "index_select",
            (
                words(&[1]),
                vec![f32_in(&[3, 4], &ramp(12)), i64_in(&[0], &[])],
            ),
        )
        .seeded(&[3, 0], vec![]),
        row(
            "index-select-i64-source",
            "index_select",
            (
                words(&[0]),
                vec![
                    i64_transposed((3, 2), &[1, 2, 3, 4, 5, 6]),
                    i64_in(&[2], &[1, 0]),
                ],
            ),
        ),
        row(
            "index-select-i64-wide",
            "index_select",
            (
                words(&[0]),
                vec![i64_in(&[5], &WIDE), i64_in(&[3], &[2, 0, 3])],
            ),
        ),
        row(
            "index-select-bool-source",
            "index_select",
            (
                words(&[1]),
                vec![bool_in(&[2, 3], &[1, 0, 1, 0, 0, 1]), i64_in(&[2], &[2, 0])],
            ),
        ),
        row(
            "index-select-bool-transposed",
            "index_select",
            (
                words(&[0]),
                vec![
                    bool_transposed((2, 3), &[1, 0, 1, 0, 0, 1]),
                    i64_in(&[2], &[2, 0]),
                ],
            ),
        ),
    ]
}

pub fn index_select_failures() -> Vec<Case> {
    let mut tail = vec![0i64; 100_000];
    tail[99_999] = 8;

    vec![
        row(
            "index-select-equal-to-size",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[4, 3], &ramp(12)), i64_in(&[3], &[2, 4, 0])],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "index-select-negative",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[4, 3], &ramp(12)), i64_in(&[3], &[2, -1, 0])],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "index-select-tail",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[8, 4], &ramp(32)), i64_in(&[100_000], &tail)],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "index-select-bad-index-empty-output",
            "index_select",
            (words(&[0]), vec![f32_in(&[3, 0], &[]), i64_in(&[1], &[7])]),
        )
        .fails(ErrorKind::Index),
        row(
            "index-select-dim-out-of-range",
            "index_select",
            (
                words(&[2]),
                vec![f32_in(&[4, 3], &ramp(12)), i64_in(&[1], &[0])],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "index-select-matrix-index",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[4, 3], &ramp(12)), i64_in(&[1, 2], &[0, 1])],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "index-select-scalar-two-indices",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[], &[1.0]), i64_in(&[2], &[0, 0])],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            "index-select-index-dtype",
            "index_select",
            (
                words(&[0]),
                vec![f32_in(&[4, 3], &ramp(12)), f32_plain(&[2], &[0.0, 1.0])],
            ),
        )
        .fails(ErrorKind::Dtype),
    ]
}
