//! `masked_scatter_` rows. The reference is `clone().masked_scatter_`, whose
//! gradients (`masked_fill` for the target, a padded `masked_select` for the
//! source) are the definition, so every seeded row compares both slots with LibTorch.

use train_station::ErrorKind;

use crate::common::selection_rows::{
    Case, bool_expanded, bool_in, bool_transposed, f32_in, f32_plain, f32_transposed, i64_in, ramp,
    row, seed,
};

use super::Row;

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

fn source_values(count: usize) -> Vec<f32> {
    ramp(count).into_iter().map(|value| value + 100.0).collect()
}

fn target(shape: &[usize]) -> crate::common::selection_rows::Input {
    f32_in(shape, &ramp(shape.iter().product()))
}

fn source(shape: &[usize]) -> crate::common::selection_rows::Input {
    f32_in(shape, &source_values(shape.iter().product()))
}

fn periodic(count: usize, period: usize) -> Vec<u8> {
    (0..count)
        .map(|slot| u8::from(slot % period == 1))
        .collect()
}

fn count(flags: &[u8]) -> usize {
    flags.iter().filter(|&&flag| flag != 0).count()
}

fn plain(case: Case) -> Row {
    Row { case, winner: None }
}

pub fn masked_scatter_rows() -> Vec<Row> {
    let mut all = shapes();
    all.extend(layouts());
    all.extend(values());
    all.extend(blocks());
    all
}

fn shapes() -> Vec<Row> {
    let eight = [1, 0, 1, 1, 0, 0, 1, 0];
    let row_mask = [1, 0, 1, 1];
    let mut all = Vec::new();

    for (name, inputs, seed_shape) in [
        (
            "masked-scatter-contiguous",
            vec![target(&[8]), bool_in(&[8], &eight), source(&[4])],
            vec![8],
        ),
        (
            "masked-scatter-all-false",
            vec![target(&[8]), bool_in(&[8], &[0; 8]), source(&[3])],
            vec![8],
        ),
        (
            "masked-scatter-all-true",
            vec![target(&[8]), bool_in(&[8], &[1; 8]), source(&[8])],
            vec![8],
        ),
        (
            "masked-scatter-empty-target",
            vec![target(&[0, 3]), bool_in(&[3], &[1, 0, 1]), source(&[2])],
            vec![0, 3],
        ),
        (
            "masked-scatter-rank-zero",
            vec![f32_in(&[], &[7.5]), bool_in(&[], &[1]), source(&[1])],
            vec![],
        ),
        (
            "masked-scatter-broadcast-mask",
            vec![target(&[3, 4]), bool_in(&[1, 4], &row_mask), source(&[9])],
            vec![3, 4],
        ),
        (
            "masked-scatter-broadcast-rank",
            vec![
                target(&[2, 3, 4]),
                bool_in(&[4], &row_mask),
                source(&[3, 6]),
            ],
            vec![2, 3, 4],
        ),
        (
            "masked-scatter-expanded-mask",
            vec![target(&[6]), bool_expanded(1, 6), source(&[6])],
            vec![6],
        ),
        (
            "masked-scatter-longer-source",
            vec![target(&[4]), bool_in(&[4], &[1, 1, 0, 1]), source(&[7])],
            vec![4],
        ),
    ] {
        let numel: usize = seed_shape.iter().product();
        all.push(plain(
            row(name, "masked_scatter", (Vec::new(), inputs)).seeded(&seed_shape, seed(numel)),
        ));
    }

    all
}

fn layouts() -> Vec<Row> {
    let flags = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0];
    vec![
        plain(
            row(
                "masked-scatter-transposed-target",
                "masked_scatter",
                (
                    Vec::new(),
                    vec![
                        f32_transposed((4, 3), &ramp(12)),
                        bool_in(&[3, 4], &flags),
                        source(&[7]),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "masked-scatter-transposed-mask",
                "masked_scatter",
                (
                    Vec::new(),
                    vec![
                        target(&[3, 4]),
                        bool_transposed((4, 3), &flags),
                        source(&[7]),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "masked-scatter-transposed-source",
                "masked_scatter",
                (
                    Vec::new(),
                    vec![
                        target(&[3, 4]),
                        bool_in(&[3, 4], &flags),
                        f32_transposed((4, 2), &source_values(8)),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
    ]
}

fn values() -> Vec<Row> {
    vec![
        plain(
            row(
                "masked-scatter-nonfinite-unselected",
                "masked_scatter",
                (
                    Vec::new(),
                    vec![f32_in(&[8], &MIXED), bool_in(&[8], &PICK), source(&[5])],
                ),
            )
            .seeded(&[8], seed(8)),
        ),
        plain(row(
            "masked-scatter-nonfinite-selected",
            "masked_scatter",
            (
                Vec::new(),
                vec![
                    target(&[8]),
                    bool_in(&[8], &PICK),
                    f32_in(&[5], &[f32::NAN, -0.0, f32::INFINITY, 1.0e-40, 2.0]),
                ],
            ),
        )),
        plain(
            row(
                "masked-scatter-negative-zero-seed",
                "masked_scatter",
                (
                    Vec::new(),
                    vec![
                        target(&[6]),
                        bool_in(&[6], &[1, 0, 1, 0, 0, 1]),
                        source(&[3]),
                    ],
                ),
            )
            .seeded(&[6], vec![-0.0, -0.0, -0.0, 4.0, -0.0, -0.0]),
        ),
        plain(row(
            "masked-scatter-i64",
            "masked_scatter",
            (
                Vec::new(),
                vec![
                    i64_in(&[6], &[16_777_217, -5, i64::MAX, i64::MIN, 0, 1]),
                    bool_in(&[6], &[1, 0, 1, 0, 1, 0]),
                    i64_in(&[4], &[i64::MIN, 16_777_219, i64::MAX, 7]),
                ],
            ),
        )),
        plain(row(
            "masked-scatter-bool",
            "masked_scatter",
            (
                Vec::new(),
                vec![
                    bool_in(&[6], &[1, 0, 1, 1, 0, 0]),
                    bool_in(&[6], &[0, 1, 1, 0, 1, 0]),
                    bool_in(&[4], &[1, 0, 1, 1]),
                ],
            ),
        )),
    ]
}

fn blocks() -> Vec<Row> {
    let mut all = Vec::new();
    for (name, positions, period, gradient) in [
        ("masked-scatter-three-blocks", 3 * 32_768 + 77, 3usize, true),
        ("masked-scatter-sparse", 3 * 32_768 + 77, 100, false),
        ("masked-scatter-dense", 3 * 32_768 + 77, 1, true),
        ("masked-scatter-block-exact", 32_768, 3, false),
        ("masked-scatter-block-plus-one", 32_769, 3, false),
    ] {
        let flags = periodic(positions, period);
        let selected = count(&flags);

        let case = row(
            name,
            "masked_scatter",
            (
                Vec::new(),
                vec![
                    target(&[positions]),
                    bool_in(&[positions], &flags),
                    source(&[selected + 1]),
                ],
            ),
        );

        all.push(plain(if gradient {
            case.seeded(&[positions], seed(positions))
        } else {
            case
        }));
    }

    all
}

/// Failure rows of `masked_scatter_`.
pub fn masked_scatter_failures() -> Vec<Case> {
    vec![
        row(
            "masked-scatter-source-too-short",
            "masked_scatter",
            (
                Vec::new(),
                vec![target(&[4]), bool_in(&[4], &[1, 1, 1, 0]), source(&[2])],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            "masked-scatter-mask-not-bool",
            "masked_scatter",
            (
                Vec::new(),
                vec![
                    target(&[4]),
                    f32_plain(&[4], &[1.0, 0.0, 1.0, 0.0]),
                    source(&[2]),
                ],
            ),
        )
        .fails(ErrorKind::Dtype),
        row(
            "masked-scatter-mask-larger-than-target",
            "masked_scatter",
            (
                Vec::new(),
                vec![
                    target(&[3]),
                    bool_in(&[2, 3], &[1, 0, 1, 0, 1, 0]),
                    source(&[3]),
                ],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            "masked-scatter-source-dtype",
            "masked_scatter",
            (
                Vec::new(),
                vec![
                    target(&[4]),
                    bool_in(&[4], &[1, 0, 1, 0]),
                    i64_in(&[2], &[1, 2]),
                ],
            ),
        )
        .fails(ErrorKind::Dtype),
    ]
}
