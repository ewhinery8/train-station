//! `scatter` and `scatter_add` rows. Seeds are nonuniform so a permuted or merged
//! adjoint cannot pass. `scatter` rows with duplicate destinations carry the
//! source gradient the definition names (the last writer only), because ATen
//! routes the cotangent to every duplicate; every other gradient is ATen's.

use super::Row;
use crate::common::selection_rows::{
    Case, bool_in, f32_in, f32_plain, f32_transposed, i64_in, i64_transposed, ramp, row, seed,
    words,
};

pub(super) const NONFINITE: [f32; 6] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    -0.0,
    1.0e-40,
    3.0,
];
/// Unique along each column of dim 0: `[2, 4]` into `[3, 4]`.
pub(super) const DIM0_ROWS: [i64; 8] = [1, 0, 2, 0, 0, 2, 1, 1];
pub(super) const DUPLICATES: [i64; 8] = [4, 4, 0, 2, 4, 0, 1, 4];

pub(super) fn src_values(count: usize) -> Vec<f32> {
    ramp(count).into_iter().map(|value| value + 100.0).collect()
}

pub(super) fn src(shape: &[usize]) -> crate::common::selection_rows::Input {
    f32_in(shape, &src_values(shape.iter().product()))
}

pub(super) fn target(shape: &[usize]) -> crate::common::selection_rows::Input {
    f32_in(shape, &ramp(shape.iter().product()))
}

/// The source gradient of `scatter` by the definition: a source element receives the
/// cotangent of its destination only when no later element names that destination.
/// `index` is row-major over `index_shape`; `src_shape` may be larger.
pub fn winner_gradient(
    cotangent: &[f32],
    index: (&[i64], usize),
    shapes: (&[usize], &[usize], &[usize]),
) -> Vec<f32> {
    let (index, dim) = index;
    let (target, index_shape, src_shape) = shapes;

    let ravel = |coords: &[usize], shape: &[usize]| {
        coords
            .iter()
            .zip(shape)
            .fold(0, |flat, (&at, &extent)| flat * extent + at)
    };

    let mut writes = Vec::new();
    for (flat, &picked) in index.iter().enumerate() {
        let mut coords = vec![0; index_shape.len()];
        let mut rest = flat;

        for axis in (0..index_shape.len()).rev() {
            coords[axis] = rest % index_shape[axis];
            rest /= index_shape[axis];
        }

        let at = ravel(&coords, src_shape);
        coords[dim] = picked as usize;
        writes.push((ravel(&coords, target), at));
    }

    let mut out = vec![0.0; src_shape.iter().product()];
    for (position, &(slot, at)) in writes.iter().enumerate() {
        if writes[position + 1..]
            .iter()
            .all(|&(later, _)| later != slot)
        {
            out[at] = cotangent[slot];
        }
    }

    out
}

pub fn scatter_rows() -> Vec<Row> {
    let mut all = scatter_values();
    all.extend(scatter_duplicates());
    all.extend(scatter_layouts());
    all.extend(scatter_typed());
    all
}

pub(super) fn plain(case: Case) -> Row {
    Row { case, winner: None }
}

fn scatter_values() -> Vec<Row> {
    vec![
        plain(
            row(
                "scatter-dim0",
                "scatter",
                (
                    words(&[0]),
                    vec![target(&[3, 4]), i64_in(&[2, 4], &DIM0_ROWS), src(&[2, 4])],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-dim1-negative-axis",
                "scatter",
                (
                    words(&[-1]),
                    vec![
                        target(&[3, 4]),
                        i64_in(&[3, 2], &[3, 1, 0, 2, 1, 0]),
                        src(&[3, 2]),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-three-d-middle",
                "scatter",
                (
                    words(&[1]),
                    vec![
                        target(&[2, 3, 2]),
                        i64_in(&[2, 2, 2], &[2, 0, 1, 1, 0, 2, 2, 1]),
                        src(&[2, 2, 2]),
                    ],
                ),
            )
            .seeded(&[2, 3, 2], seed(12)),
        ),
        plain(
            row(
                "scatter-negative-zero-seed",
                "scatter",
                (
                    words(&[0]),
                    vec![target(&[4]), i64_in(&[2], &[3, 0]), src(&[2])],
                ),
            )
            .seeded(&[4], vec![-0.0, -0.0, -0.0, 2.0]),
        ),
        plain(row(
            "scatter-nonfinite-values",
            "scatter",
            (
                words(&[0]),
                vec![
                    f32_in(&[6], &NONFINITE),
                    i64_in(&[3], &[5, 1, 0]),
                    f32_in(&[3], &[f32::NAN, -0.0, f32::INFINITY]),
                ],
            ),
        )),
        plain(
            row(
                "scatter-nonfinite-seed",
                "scatter",
                (
                    words(&[0]),
                    vec![target(&[4]), i64_in(&[3], &[0, 3, 1]), src(&[3])],
                ),
            )
            .seeded(&[4], vec![f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 2.0]),
        ),
        plain(
            row(
                "scatter-empty-index",
                "scatter",
                (
                    words(&[0]),
                    vec![target(&[3, 4]), i64_in(&[2, 0], &[]), src(&[2, 0])],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-rank-zero",
                "scatter",
                (
                    words(&[0]),
                    vec![f32_in(&[], &[7.5]), i64_in(&[], &[0]), f32_in(&[], &[2.25])],
                ),
            )
            .seeded(&[], vec![2.5]),
        ),
        plain(row(
            "scatter-scalar-with-vector-index",
            "scatter",
            (
                words(&[0]),
                vec![
                    f32_in(&[], &[9.0]),
                    i64_in(&[1], &[0]),
                    f32_in(&[2], &[5.5, 6.5]),
                ],
            ),
        )),
        plain(row(
            "scatter-larger-source",
            "scatter",
            (
                words(&[0]),
                vec![target(&[2, 3]), i64_in(&[1, 2], &[1, 0]), src(&[3, 4])],
            ),
        )),
    ]
}

fn scatter_duplicates() -> Vec<Row> {
    let many: Vec<i64> = (0..64 * 64)
        .map(|slot| ((slot * 31 + slot / 7) % 9 % 64) as i64)
        .collect();
    let seed_many = seed(64 * 64);

    vec![
        plain(row(
            "scatter-duplicates-forward",
            "scatter",
            (
                words(&[0]),
                vec![target(&[5]), i64_in(&[8], &DUPLICATES), src(&[8])],
            ),
        )),
        plain(
            row(
                "scatter-duplicates-base-gradient",
                "scatter",
                (
                    words(&[0]),
                    vec![
                        target(&[5]),
                        i64_in(&[8], &DUPLICATES),
                        f32_plain(&[8], &src_values(8)),
                    ],
                ),
            )
            .seeded(&[5], seed(5)),
        ),
        Row {
            case: row(
                "scatter-duplicates-winner",
                "scatter",
                (
                    words(&[0]),
                    vec![target(&[5]), i64_in(&[8], &DUPLICATES), src(&[8])],
                ),
            )
            .seeded(&[5], seed(5)),
            winner: Some(winner_gradient(
                &seed(5),
                (&DUPLICATES, 0),
                (&[5], &[8], &[8]),
            )),
        },
        Row {
            case: row(
                "scatter-duplicates-dense-dim1",
                "scatter",
                (
                    words(&[1]),
                    vec![target(&[64, 64]), i64_in(&[64, 64], &many), src(&[64, 64])],
                ),
            )
            .seeded(&[64, 64], seed_many.clone()),
            winner: Some(winner_gradient(
                &seed_many,
                (&many, 1),
                (&[64, 64], &[64, 64], &[64, 64]),
            )),
        },
        Row {
            case: row(
                "scatter-duplicates-dense-dim0",
                "scatter",
                (
                    words(&[0]),
                    vec![target(&[64, 64]), i64_in(&[64, 64], &many), src(&[64, 64])],
                ),
            )
            .seeded(&[64, 64], seed_many.clone()),
            winner: Some(winner_gradient(
                &seed_many,
                (&many, 0),
                (&[64, 64], &[64, 64], &[64, 64]),
            )),
        },
    ]
}

fn scatter_layouts() -> Vec<Row> {
    vec![
        plain(
            row(
                "scatter-transposed-target",
                "scatter",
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
                "scatter-transposed-source",
                "scatter",
                (
                    words(&[0]),
                    vec![
                        target(&[3, 4]),
                        i64_in(&[2, 4], &DIM0_ROWS),
                        f32_transposed((4, 2), &src_values(8)),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
        plain(
            row(
                "scatter-transposed-index",
                "scatter",
                (
                    words(&[0]),
                    vec![
                        target(&[3, 4]),
                        i64_transposed((4, 2), &[1, 0, 0, 2, 2, 1, 0, 1]),
                        src(&[2, 4]),
                    ],
                ),
            )
            .seeded(&[3, 4], seed(12)),
        ),
    ]
}

fn scatter_typed() -> Vec<Row> {
    vec![
        plain(row(
            "scatter-i64",
            "scatter",
            (
                words(&[0]),
                vec![
                    crate::common::selection_rows::i64_in(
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
                            -9,
                            9,
                            10,
                            11,
                        ],
                    ),
                    i64_in(&[2, 4], &DIM0_ROWS),
                    crate::common::selection_rows::i64_in(
                        &[2, 4],
                        &[i64::MAX, i64::MIN, 7, -7, 16_777_219, 8, 9, 10],
                    ),
                ],
            ),
        )),
        plain(row(
            "scatter-bool",
            "scatter",
            (
                words(&[0]),
                vec![
                    bool_in(&[3, 4], &[1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0]),
                    i64_in(&[2, 4], &DIM0_ROWS),
                    bool_in(&[2, 4], &[0, 1, 0, 1, 1, 1, 0, 0]),
                ],
            ),
        )),
    ]
}
