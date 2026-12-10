//! `masked_select` and `masked_fill_` rows: empty and full masks, broadcast in
//! both directions, strided masks and sources, nonfinite values that must only
//! be copied, and sizes around the 32768-position discovery block.

use train_station::ErrorKind;

use crate::common::selection_rows::{
    Case, Input, bool_expanded, bool_in, bool_transposed, f32_in, f32_plain, f32_transposed,
    i64_in, ramp, row, seed,
};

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

fn periodic(count: usize, period: usize, phase: usize) -> Vec<u8> {
    (0..count)
        .map(|index| u8::from(index % period == phase))
        .collect()
}

fn on(mask: &[u8]) -> usize {
    mask.iter().filter(|&&byte| byte != 0).count()
}

pub fn masked_select_rows() -> Vec<Case> {
    let mut all = masked_select_shapes();
    all.extend(masked_select_values());
    all.extend(masked_select_blocks());
    all
}

fn selecting(name: &'static str, source: Input, mask: Input) -> Case {
    row(name, "masked_select", (Vec::new(), vec![source, mask]))
}

fn masked_select_shapes() -> Vec<Case> {
    let eight = [1, 0, 1, 1, 0, 0, 1, 0];

    let nothing = |name, shape: &[usize]| {
        let count = shape.iter().product();
        selecting(
            name,
            f32_in(shape, &ramp(count)),
            bool_in(shape, &vec![0; count]),
        )
        .seeded(&[0], vec![])
    };

    vec![
        selecting(
            "masked-select-contiguous",
            f32_in(&[8], &ramp(8)),
            bool_in(&[8], &eight),
        )
        .seeded(&[4], seed(4)),
        nothing("masked-select-all-false", &[8]),
        selecting(
            "masked-select-all-true",
            f32_in(&[8], &ramp(8)),
            bool_in(&[8], &[1; 8]),
        )
        .seeded(&[8], seed(8)),
        nothing("masked-select-empty", &[0]),
        selecting(
            "masked-select-rank-zero",
            f32_in(&[], &[7.5]),
            bool_in(&[], &[1]),
        )
        .seeded(&[1], vec![2.5]),
        selecting(
            "masked-select-broadcast-mask",
            f32_in(&[3, 4], &ramp(12)),
            bool_in(&[1, 4], &[1, 0, 1, 1]),
        )
        .seeded(&[9], seed(9)),
        selecting(
            "masked-select-broadcast-source",
            f32_in(&[3, 1], &ramp(3)),
            bool_in(&[3, 4], &periodic(12, 2, 0)),
        )
        .seeded(&[6], seed(6)),
        selecting(
            "masked-select-broadcast-both",
            f32_in(&[2, 1], &ramp(2)),
            bool_in(&[1, 3], &[1, 0, 1]),
        )
        .seeded(&[4], seed(4)),
        selecting(
            "masked-select-rank-broadcast",
            f32_in(&[4], &ramp(4)),
            bool_in(&[2, 3, 4], &periodic(24, 3, 1)),
        )
        .seeded(&[8], seed(8)),
        selecting(
            "masked-select-transposed-mask",
            f32_in(&[3, 4], &ramp(12)),
            bool_transposed((4, 3), &periodic(12, 3, 2)),
        )
        .seeded(&[4], seed(4)),
        selecting(
            "masked-select-transposed-source",
            f32_transposed((4, 3), &ramp(12)),
            bool_in(&[3, 4], &periodic(12, 2, 1)),
        )
        .seeded(&[6], seed(6)),
        selecting(
            "masked-select-expanded-mask",
            f32_in(&[6], &ramp(6)),
            bool_expanded(1, 6),
        )
        .seeded(&[6], seed(6)),
    ]
}

fn masked_select_values() -> Vec<Case> {
    vec![
        selecting(
            "masked-select-nonfinite-unselected",
            f32_in(&[8], &MIXED),
            bool_in(&[8], &PICK),
        )
        .seeded(&[5], seed(5)),
        selecting(
            "masked-select-nonfinite-selected",
            f32_in(&[8], &MIXED),
            bool_in(&[8], &[1; 8]),
        ),
        selecting(
            "masked-select-negative-zero-seed",
            f32_in(&[6], &ramp(6)),
            bool_in(&[6], &[1, 1, 0, 1, 0, 1]),
        )
        .seeded(&[4], vec![-0.0, 1.5, -0.0, 2.5]),
        selecting(
            "masked-select-i64-source",
            i64_in(&[2, 3], &[16_777_217, -5, i64::MAX, i64::MIN, 7, 8]),
            bool_in(&[2, 3], &[1, 0, 1, 1, 0, 1]),
        ),
        selecting(
            "masked-select-bool-source",
            bool_in(&[2, 3], &[1, 0, 1, 0, 0, 1]),
            bool_in(&[1, 3], &[1, 1, 0]),
        ),
    ]
}

/// Sizes around the 32768-position discovery block and a team of blocks.
fn masked_select_blocks() -> Vec<Case> {
    let wide = periodic(100_000, 3, 0);
    let sparse = periodic(70_000, 100, 3);
    let dense: Vec<u8> = (0..70_000)
        .map(|index| u8::from(index % 100 != 7))
        .collect();

    let sized = |name, count: usize, mask: &[u8]| {
        selecting(
            name,
            f32_in(&[count], &ramp(count)),
            bool_in(&[count], mask),
        )
    };

    vec![
        sized("masked-select-multi-block", 100_000, &wide).seeded(&[on(&wide)], seed(on(&wide))),
        sized("masked-select-sparse", 70_000, &sparse),
        sized("masked-select-dense", 70_000, &dense).seeded(&[on(&dense)], seed(on(&dense))),
        sized("masked-select-half", 70_000, &periodic(70_000, 2, 0)),
        sized("masked-select-block-exact", 32_768, &periodic(32_768, 2, 1)),
        sized(
            "masked-select-block-plus-one",
            32_769,
            &periodic(32_769, 2, 0),
        ),
    ]
}

pub fn masked_select_failures() -> Vec<Case> {
    vec![
        row(
            "masked-select-mask-dtype",
            "masked_select",
            (
                Vec::new(),
                vec![
                    f32_in(&[4], &ramp(4)),
                    f32_plain(&[4], &[1.0, 0.0, 1.0, 0.0]),
                ],
            ),
        )
        .fails(ErrorKind::Dtype),
        row(
            "masked-select-int-mask",
            "masked_select",
            (
                Vec::new(),
                vec![f32_in(&[4], &ramp(4)), i64_in(&[4], &[1, 0, 1, 0])],
            ),
        )
        .fails(ErrorKind::Dtype),
        row(
            "masked-select-no-broadcast",
            "masked_select",
            (
                Vec::new(),
                vec![f32_in(&[3], &ramp(3)), bool_in(&[4], &[1, 0, 1, 0])],
            ),
        )
        .fails(ErrorKind::Shape),
    ]
}

fn value(fill: f32) -> Vec<u8> {
    fill.to_le_bytes().to_vec()
}

pub fn masked_fill_rows() -> Vec<Case> {
    let mut all = masked_fill_rows_a();
    all.extend(masked_fill_rows_b());
    all
}

fn masked_fill_rows_a() -> Vec<Case> {
    let eight = [1, 0, 1, 1, 0, 0, 1, 0];

    vec![
        row(
            "masked-fill-contiguous",
            "masked_fill",
            (
                value(7.5),
                vec![f32_in(&[8], &ramp(8)), bool_in(&[8], &eight)],
            ),
        )
        .seeded(&[8], seed(8)),
        row(
            "masked-fill-broadcast-mask",
            "masked_fill",
            (
                value(-2.5),
                vec![f32_in(&[3, 4], &ramp(12)), bool_in(&[1, 4], &[1, 0, 1, 1])],
            ),
        )
        .seeded(&[3, 4], seed(12)),
        row(
            "masked-fill-broadcast-rank",
            "masked_fill",
            (
                value(4.0),
                vec![f32_in(&[3, 4], &ramp(12)), bool_in(&[4], &[0, 1, 1, 0])],
            ),
        )
        .seeded(&[3, 4], seed(12)),
        row(
            "masked-fill-all-true",
            "masked_fill",
            (
                value(1.5),
                vec![f32_in(&[8], &ramp(8)), bool_in(&[8], &[1; 8])],
            ),
        )
        .seeded(&[8], seed(8)),
        row(
            "masked-fill-all-false",
            "masked_fill",
            (
                value(1.5),
                vec![f32_in(&[8], &ramp(8)), bool_in(&[8], &[0; 8])],
            ),
        )
        .seeded(&[8], seed(8)),
        row(
            "masked-fill-empty",
            "masked_fill",
            (value(1.5), vec![f32_in(&[0], &[]), bool_in(&[0], &[])]),
        )
        .seeded(&[0], vec![]),
        row(
            "masked-fill-rank-zero",
            "masked_fill",
            (value(2.5), vec![f32_in(&[], &[7.5]), bool_in(&[], &[1])]),
        )
        .seeded(&[], vec![3.5]),
    ]
}

fn masked_fill_rows_b() -> Vec<Case> {
    let large = periodic(512 * 512, 2, 0);

    vec![
        row(
            "masked-fill-transposed-source",
            "masked_fill",
            (
                value(8.5),
                vec![
                    f32_transposed((4, 3), &ramp(12)),
                    bool_in(&[3, 4], &periodic(12, 2, 1)),
                ],
            ),
        )
        .seeded(&[3, 4], seed(12)),
        row(
            "masked-fill-transposed-mask",
            "masked_fill",
            (
                value(8.5),
                vec![
                    f32_in(&[3, 4], &ramp(12)),
                    bool_transposed((4, 3), &periodic(12, 3, 2)),
                ],
            ),
        )
        .seeded(&[3, 4], seed(12)),
        row(
            "masked-fill-expanded-mask",
            "masked_fill",
            (
                value(9.5),
                vec![f32_in(&[6], &ramp(6)), bool_expanded(1, 6)],
            ),
        )
        .seeded(&[6], seed(6)),
        row(
            "masked-fill-negative-zero",
            "masked_fill",
            (
                value(-0.0),
                vec![
                    f32_in(&[4], &[-0.0, 1.0, -0.0, 2.0]),
                    bool_in(&[4], &[0, 1, 0, 0]),
                ],
            ),
        )
        .seeded(&[4], vec![-0.0, 1.5, -0.0, 2.5]),
        row(
            "masked-fill-nan-value",
            "masked_fill",
            (
                value(f32::NAN),
                vec![f32_in(&[6], &ramp(6)), bool_in(&[6], &[1, 0, 1, 0, 1, 0])],
            ),
        ),
        row(
            "masked-fill-infinite-value",
            "masked_fill",
            (
                value(f32::INFINITY),
                vec![f32_in(&[8], &MIXED), bool_in(&[8], &PICK)],
            ),
        )
        .seeded(&[8], seed(8)),
        row(
            "masked-fill-row-parallel",
            "masked_fill",
            (
                value(3.25),
                vec![
                    f32_in(&[512, 512], &ramp(512 * 512)),
                    bool_in(&[512, 512], &large),
                ],
            ),
        )
        .seeded(&[512, 512], seed(512 * 512)),
    ]
}

pub fn masked_fill_failures() -> Vec<Case> {
    vec![
        row(
            "masked-fill-mask-dtype",
            "masked_fill",
            (
                value(1.0),
                vec![
                    f32_in(&[4], &ramp(4)),
                    f32_plain(&[4], &[1.0, 0.0, 1.0, 0.0]),
                ],
            ),
        )
        .fails(ErrorKind::Dtype),
        row(
            "masked-fill-mask-larger",
            "masked_fill",
            (
                value(1.0),
                vec![
                    f32_in(&[3], &ramp(3)),
                    bool_in(&[2, 3], &[1, 0, 1, 0, 1, 0]),
                ],
            ),
        )
        .fails(ErrorKind::Shape),
        row(
            "masked-fill-mask-wider",
            "masked_fill",
            (
                value(1.0),
                vec![f32_in(&[3, 1], &ramp(3)), bool_in(&[3, 4], &[1; 12])],
            ),
        )
        .fails(ErrorKind::Shape),
    ]
}
