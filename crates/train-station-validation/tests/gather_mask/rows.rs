//! `gather` and `index_select` rows. Seeds are nonuniform so a permuted or
//! merged adjoint cannot pass; duplicate indices sit in the seeded rows.

use train_station::ErrorKind;

use crate::common::selection_rows::{
    Case, bool_in, f32_in, f32_plain, f32_transposed, i64_in, i64_sliced, i64_transposed, ramp,
    row, seed, words,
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

pub fn gather_rows() -> Vec<Case> {
    let mut all = gather_rows_a();
    all.extend(gather_rows_b());
    all
}

fn gather_rows_a() -> Vec<Case> {
    let dim0 = [2, 0, 1, 2, 0, 0, 2, 1];

    vec![
        row(
            "gather-dim0",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[3, 4], &ramp(12)), i64_in(&[2, 4], &dim0)],
            ),
        )
        .seeded(&[2, 4], seed(8)),
        row(
            "gather-dim1",
            "gather",
            (
                words(&[1]),
                vec![
                    f32_in(&[3, 4], &ramp(12)),
                    i64_in(&[3, 2], &[3, 1, 0, 0, 2, 3]),
                ],
            ),
        )
        .seeded(&[3, 2], seed(6)),
        row(
            "gather-negative-axis",
            "gather",
            (
                words(&[-1]),
                vec![
                    f32_in(&[3, 4], &ramp(12)),
                    i64_in(&[3, 2], &[3, 1, 0, 0, 2, 3]),
                ],
            ),
        )
        .seeded(&[3, 2], seed(6)),
        row(
            "gather-three-d-middle",
            "gather",
            (
                words(&[1]),
                vec![
                    f32_in(&[2, 3, 2], &ramp(12)),
                    i64_in(&[2, 2, 2], &[2, 0, 1, 1, 0, 2, 2, 2]),
                ],
            ),
        )
        .seeded(&[2, 2, 2], seed(8)),
        row(
            "gather-duplicates",
            "gather",
            (
                words(&[0]),
                vec![
                    f32_in(&[5], &ramp(5)),
                    i64_in(&[8], &[4, 4, 0, 2, 4, 0, 1, 4]),
                ],
            ),
        )
        .seeded(&[8], seed(8)),
        row(
            "gather-negative-zero-seed",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[4], &ramp(4)), i64_in(&[4], &[3, 3, 0, 1])],
            ),
        )
        .seeded(&[4], vec![-0.0, -0.0, -0.0, 2.0]),
        row(
            "gather-nonfinite-values",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[6], &NONFINITE), i64_in(&[6], &[3, 1, 0, 5, 2, 4])],
            ),
        ),
        row(
            "gather-nonfinite-seed",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[4], &ramp(4)), i64_in(&[6], &[0, 0, 1, 2, 2, 3])],
            ),
        )
        .seeded(
            &[6],
            vec![
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                1.0,
                f32::INFINITY,
                2.0,
            ],
        ),
    ]
}

fn gather_rows_b() -> Vec<Case> {
    let dim0 = [2, 0, 1, 2, 0, 0, 2, 1];

    vec![
        row(
            "gather-transposed-index",
            "gather",
            (
                words(&[0]),
                vec![
                    f32_in(&[3, 4], &ramp(12)),
                    i64_transposed((2, 3), &[2, 0, 1, 1, 2, 0]),
                ],
            ),
        )
        .seeded(&[3, 2], seed(6)),
        row(
            "gather-offset-index",
            "gather",
            (
                words(&[0]),
                vec![
                    f32_in(&[4], &ramp(4)),
                    i64_sliced(&[9, 3, 3, 1, 0, 9], (1, 5)),
                ],
            ),
        )
        .seeded(&[4], seed(4)),
        row(
            "gather-transposed-source",
            "gather",
            (
                words(&[0]),
                vec![f32_transposed((4, 3), &ramp(12)), i64_in(&[2, 4], &dim0)],
            ),
        )
        .seeded(&[2, 4], seed(8)),
        row(
            "gather-empty-index",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[3, 4], &ramp(12)), i64_in(&[2, 0], &[])],
            ),
        )
        .seeded(&[2, 0], vec![]),
        row(
            "gather-rank-zero",
            "gather",
            (words(&[0]), vec![f32_in(&[], &[7.5]), i64_in(&[], &[0])]),
        )
        .seeded(&[], vec![2.5]),
        row(
            "gather-i64-source",
            "gather",
            (
                words(&[0]),
                vec![i64_in(&[5], &WIDE), i64_in(&[4], &[0, 2, 3, 0])],
            ),
        ),
        row(
            "gather-bool-source",
            "gather",
            (
                words(&[1]),
                vec![
                    bool_in(&[2, 5], &[1, 0, 1, 1, 0, 0, 1, 0, 0, 1]),
                    i64_in(&[2, 3], &[4, 0, 2, 1, 1, 3]),
                ],
            ),
        ),
        row(
            "gather-index-oversized-axis",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[2, 4], &ramp(8)), i64_in(&[3, 4], &[1; 12])],
            ),
        ),
    ]
}

pub fn gather_failures() -> Vec<Case> {
    let mut tail = vec![0i64; 100_000];
    tail[99_999] = 8;

    vec![
        row(
            "gather-equal-to-size",
            "gather",
            (
                words(&[0]),
                vec![
                    f32_in(&[3, 4], &ramp(12)),
                    i64_in(&[2, 4], &[2, 0, 1, 3, 0, 0, 2, 1]),
                ],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "gather-negative",
            "gather",
            (
                words(&[0]),
                vec![
                    f32_in(&[3, 4], &ramp(12)),
                    i64_in(&[2, 4], &[2, 0, -1, 2, 0, 0, 2, 1]),
                ],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "gather-tail",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[8], &ramp(8)), i64_in(&[100_000], &tail)],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "gather-dim-out-of-range",
            "gather",
            (
                words(&[2]),
                vec![f32_in(&[3, 4], &ramp(12)), i64_in(&[2, 4], &[0; 8])],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            "gather-rank-mismatch",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[3, 4], &ramp(12)), i64_in(&[2], &[0, 1])],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            "gather-index-too-wide",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[2, 3], &ramp(6)), i64_in(&[2, 4], &[0; 8])],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            "gather-index-dtype",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[3, 4], &ramp(12)), f32_plain(&[2, 4], &[0.0; 8])],
            ),
        )
        .fails(ErrorKind::Dtype),
        row(
            "gather-bool-index",
            "gather",
            (
                words(&[0]),
                vec![f32_in(&[3, 4], &ramp(12)), bool_in(&[2, 4], &[0; 8])],
            ),
        )
        .fails(ErrorKind::Dtype),
    ]
}
