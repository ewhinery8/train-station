//! `scatter_add` rows and the failure rows of `scatter` and `scatter_add`.

use train_station::ErrorKind;

use crate::common::selection_rows::{
    Case, f32_in, f32_plain, f32_transposed, i64_in, i64_transposed, ramp, row, seed, words,
};

use super::Row;
use super::rows_scatter::{DIM0_ROWS, DUPLICATES, NONFINITE, plain, src, src_values, target};

pub fn scatter_add_rows() -> Vec<Row> {
    // Per slot a small value, a huge one and its negative (see the library test): the sum
    // depends on the order of the additions.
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
    let many: Vec<i64> = (0..64 * 64)
        .map(|slot| ((slot * 31 + slot / 7) % 9 % 64) as i64)
        .collect();
    let picks: Vec<i64> = (0..64).map(|slot| slot % 4).collect();

    let mut all = vec![
        plain(
            row(
                "scatter-add-dim0",
                "scatter_add",
                (
                    words(&[0]),
                    vec![target(&[3, 4]), i64_in(&[2, 4], &DIM0_ROWS), src(&[2, 4])],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-add-dim1-negative-axis",
                "scatter_add",
                (
                    words(&[-1]),
                    vec![
                        target(&[3, 4]),
                        i64_in(&[3, 2], &[3, 1, 0, 0, 1, 1]),
                        src(&[3, 2]),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-add-duplicates",
                "scatter_add",
                (
                    words(&[0]),
                    vec![target(&[5]), i64_in(&[8], &DUPLICATES), src(&[8])],
                ),
            )
            .seeded(&[5], seed(5)),
        ),
        plain(
            row(
                "scatter-add-order-sensitive",
                "scatter_add",
                (
                    words(&[0]),
                    vec![target(&[4]), i64_in(&[64], &picks), f32_in(&[64], &long)],
                ),
            )
            .seeded(&[4], seed(4)),
        ),
        plain(
            row(
                "scatter-add-dense-duplicates",
                "scatter_add",
                (
                    words(&[1]),
                    vec![target(&[64, 64]), i64_in(&[64, 64], &many), src(&[64, 64])],
                ),
            )
            .seeded(&[64, 64], seed(64 * 64)),
        ),
        plain(row(
            "scatter-add-negative-zero-values",
            "scatter_add",
            (
                words(&[0]),
                vec![
                    f32_in(&[4], &[-0.0, -0.0, 0.0, -0.0]),
                    i64_in(&[5], &[0, 1, 1, 2, 3]),
                    f32_in(&[5], &[-0.0, -0.0, 0.0, -0.0, 0.0]),
                ],
            ),
        )),
        plain(row(
            "scatter-add-nonfinite-values",
            "scatter_add",
            (
                words(&[0]),
                vec![
                    f32_in(&[6], &NONFINITE),
                    i64_in(&[4], &[5, 1, 0, 1]),
                    f32_in(&[4], &[f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 1.0]),
                ],
            ),
        )),
        plain(
            row(
                "scatter-add-nonfinite-seed",
                "scatter_add",
                (
                    words(&[0]),
                    vec![target(&[4]), i64_in(&[3], &[0, 3, 1]), src(&[3])],
                ),
            )
            .seeded(&[4], vec![f32::INFINITY, f32::NAN, f32::NEG_INFINITY, -0.0]),
        ),
        plain(
            row(
                "scatter-add-empty-index",
                "scatter_add",
                (
                    words(&[0]),
                    vec![target(&[3, 4]), i64_in(&[2, 0], &[]), src(&[2, 0])],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-add-rank-zero",
                "scatter_add",
                (
                    words(&[0]),
                    vec![f32_in(&[], &[7.5]), i64_in(&[], &[0]), f32_in(&[], &[2.25])],
                ),
            )
            .seeded(&[], vec![2.5]),
        ),
        plain(row(
            "scatter-add-larger-source",
            "scatter_add",
            (
                words(&[0]),
                vec![target(&[2, 3]), i64_in(&[1, 2], &[1, 0]), src(&[3, 4])],
            ),
        )),
    ];
    all.extend(add_layouts());
    all
}

fn add_layouts() -> Vec<Row> {
    vec![
        plain(
            row(
                "scatter-add-transposed-target",
                "scatter_add",
                (
                    words(&[0]),
                    vec![
                        f32_transposed((4, 3), &ramp(12)),
                        i64_in(&[2, 4], &DIM0_ROWS),
                        src(&[2, 4]),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-add-transposed-source",
                "scatter_add",
                (
                    words(&[1]),
                    vec![
                        target(&[4, 3]),
                        i64_in(&[4, 2], &[2, 0, 1, 1, 0, 2, 2, 2]),
                        f32_transposed((2, 4), &src_values(8)),
                    ],
                ),
            )
            .seeded(&[4, 3], seed(12)),
        ),
        plain(
            row(
                "scatter-add-transposed-index",
                "scatter_add",
                (
                    words(&[0]),
                    vec![
                        target(&[3, 4]),
                        i64_transposed((4, 2), &[1, 0, 0, 1, 2, 1, 0, 1]),
                        src(&[2, 4]),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
    ]
}

/// Failure rows of `scatter` and `scatter_add`.
pub fn failures(operation: &'static str, prefix: &'static str) -> Vec<Case> {
    let name =
        |suffix: &str| -> &'static str { Box::leak(format!("{prefix}-{suffix}").into_boxed_str()) };

    let mut tail = vec![0i64; 100_000];
    tail[99_999] = 8;
    let target_input = || target(&[3, 4]);
    let source_input = || src(&[2, 4]);

    vec![
        row(
            name("index-out-of-bounds"),
            operation,
            (
                words(&[0]),
                vec![
                    target_input(),
                    i64_in(&[2, 4], &[2, 0, 1, 3, 0, 0, 2, 1]),
                    source_input(),
                ],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            name("negative-index"),
            operation,
            (
                words(&[0]),
                vec![
                    target_input(),
                    i64_in(&[2, 4], &[2, 0, -1, 2, 0, 0, 2, 1]),
                    source_input(),
                ],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            name("index-equal-to-size"),
            operation,
            (
                words(&[1]),
                vec![
                    target_input(),
                    i64_in(&[2, 4], &[0, 1, 2, 4, 0, 1, 2, 3]),
                    source_input(),
                ],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            name("tail-out-of-bounds"),
            operation,
            (
                words(&[0]),
                vec![target(&[8]), i64_in(&[100_000], &tail), src(&[100_000])],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            name("dim-out-of-range"),
            operation,
            (
                words(&[2]),
                vec![target_input(), i64_in(&[2, 4], &[0; 8]), source_input()],
            ),
        )
        .fails(ErrorKind::Index),
        row(
            name("rank-mismatch"),
            operation,
            (
                words(&[0]),
                vec![target_input(), i64_in(&[2], &[0, 1]), source_input()],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            name("index-larger-than-target"),
            operation,
            (
                words(&[1]),
                vec![target_input(), i64_in(&[4, 4], &[0; 16]), src(&[4, 4])],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            name("index-larger-than-source"),
            operation,
            (
                words(&[0]),
                vec![target_input(), i64_in(&[2, 4], &[0; 8]), src(&[2, 3])],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            name("index-dtype"),
            operation,
            (
                words(&[0]),
                vec![
                    target_input(),
                    f32_plain(&[2, 4], &[0.0; 8]),
                    source_input(),
                ],
            ),
        )
        .fails(ErrorKind::Dtype),
        row(
            name("source-dtype"),
            operation,
            (
                words(&[0]),
                vec![
                    target_input(),
                    i64_in(&[2, 4], &DIM0_ROWS),
                    i64_in(&[2, 4], &[1; 8]),
                ],
            ),
        )
        .fails(ErrorKind::Dtype),
    ]
}
