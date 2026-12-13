//! The fixture families of the floor `remainder` oracle: one builder per risk group.

use super::Spec;
use crate::correctness::dtype_half::equality::{Operand, laid_out, pair_fixture};
use crate::fixture::ViewRecipe;

const FLOATS: [&str; 2] = ["f32", "f64"];

/// Dividend counts around the vector loop of ATen's CPU kernels: below, at and past two vectors.
const VECTOR_COUNTS: [usize; 7] = [8, 31, 32, 33, 64, 65, 128];

/// The smallest subnormal and the largest finite value of `dtype`.
fn extremes(dtype: &str) -> (f64, f64) {
    match dtype {
        "f32" => (f64::from(f32::from_bits(1)), f64::from(f32::MAX)),
        _ => (f64::from_bits(1), f64::MAX),
    }
}

/// Every sign, exact-multiple, near-tie, IEEE, promotion, broadcast, zero-divisor and layout
/// cell, as operand specifications that the floor operation turns into scenarios.
pub(in super::super) fn specs() -> Vec<Spec> {
    let mut rows = Vec::new();
    for dtype in FLOATS {
        rows.extend(sign_rows(dtype));
        rows.extend(ieee_rows(dtype));
        rows.extend(extreme_rows(dtype));
        rows.extend(zero_divisor_rows(dtype));
        rows.extend(broadcast_rows(dtype));
        rows.extend(layout_rows(dtype));
    }
    rows.extend(promotion_rows());
    rows
}

fn row(name: &str, dtype: &str, (left, right): (&Operand, &Operand)) -> Spec {
    Spec::of(
        format!("floor_remainder_{dtype}_{name}"),
        left.clone(),
        right.clone(),
    )
}

/// All four sign combinations, exact multiples with signed-zero results, near-ties that the
/// final addition rounds onto the divisor, and the 6 / 0.3 reconstruction counterexamples.
fn sign_rows(dtype: &'static str) -> Vec<Spec> {
    let literal = |name: &str, dividends: &[f64], divisors: &[f64]| {
        row(
            name,
            dtype,
            (
                &Operand::new(dtype, &[dividends.len()], dividends),
                &Operand::new(dtype, &[divisors.len()], divisors),
            ),
        )
    };
    let (tiny, _) = extremes(dtype);

    vec![
        literal(
            "signs",
            &[7.5, -7.5, 7.5, -7.5, 0.5, -0.5, 0.5, -0.5, 100.25, -100.25],
            &[3.0, 3.0, -3.0, -3.0, 3.0, 3.0, -3.0, -3.0, 0.5, 0.5],
        ),
        literal(
            "exact_multiples",
            &[
                6.0, -6.0, 6.0, -6.0, 0.75, -0.75, 9.0, -9.0, 0.0, -0.0, 0.0, -0.0,
            ],
            &[
                3.0, 3.0, -3.0, -3.0, 0.25, 0.25, -3.0, -3.0, 5.0, 5.0, -5.0, -5.0,
            ],
        ),
        literal(
            "rounds_to_divisor",
            &[
                -1.0e-30, -1.0e-10, -3.0e-8, -6.0e-8, 1.0e-30, 1.0e-10, 3.0e-8, -tiny, tiny,
            ],
            &[1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 3.0, -3.0],
        ),
        literal(
            "near_ties",
            &[
                2.9999998, -2.9999998, 3.0000002, -3.0000002, 1.0000001, -1.0000001,
            ],
            &[1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
        ),
        literal(
            "reconstruction",
            &[
                6.0, -6.0, 6.0, -6.0, 0.9, -0.9, 1.0, -1.0, 3.0, -3.0, 5.4, -5.4,
            ],
            &[0.3, 0.3, -0.3, -0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.8, 1.8],
        ),
    ]
}

/// NaN, infinities, signed zeros, the smallest subnormal and large values against infinite and
/// ordinary divisors. Divisors stay clear of the subnormal range so no quotient overflows (the
/// `extreme` rows own those).
fn ieee_rows(dtype: &'static str) -> Vec<Spec> {
    let (tiny, largest) = extremes(dtype);
    let dividends = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        tiny,
        -tiny,
        1.0,
        7.5,
        -7.5,
        largest / 16.0,
    ];
    let divisors = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        1.0,
        3.0,
        0.1,
        -0.1,
    ];

    // Eleven dividends against nine divisors: every pair appears within ninety-nine elements.
    [0, 1, 7, 8, 9, 15, 16, 17, 33, 65, 99]
        .iter()
        .map(|&count| {
            row(
                &format!("ieee_tail{count}"),
                dtype,
                (
                    &Operand::new(dtype, &[count], &dividends),
                    &Operand::new(dtype, &[count], &divisors),
                ),
            )
        })
        .collect()
}

/// Finite pairs whose quotient overflows the dtype: ATen's vector lane answers NaN for them
/// where `std::fmod` is defined (the recorded exception), so the rows are independent-only.
fn extreme_rows(dtype: &'static str) -> Vec<Spec> {
    let (tiny, largest) = extremes(dtype);

    VECTOR_COUNTS
        .iter()
        .map(|&count| {
            row(
                &format!("extreme{count}"),
                dtype,
                (
                    &Operand::new(dtype, &[count], &[largest, -largest]),
                    &Operand::new(dtype, &[count], &[tiny, 1.0e-30, 7.0]),
                ),
            )
        })
        .collect()
}

/// A floating zero divisor gives NaN, never an error, whatever its sign, rank or source.
fn zero_divisor_rows(dtype: &'static str) -> Vec<Spec> {
    let dividends = Operand::new(
        dtype,
        &[9],
        &[
            -2.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    );

    vec![
        row(
            "zero_vector",
            dtype,
            (&dividends, &Operand::new(dtype, &[9], &[0.0, -0.0])),
        ),
        row(
            "zero_positive",
            dtype,
            (&dividends, &Operand::new(dtype, &[], &[0.0])),
        ),
        row(
            "zero_negative",
            dtype,
            (&dividends, &Operand::new(dtype, &[], &[-0.0])),
        ),
    ]
}

/// Row, column and splat broadcasts, and a rank-zero operand on either side. The values keep
/// every cotangent and partial sum exact.
fn broadcast_rows(dtype: &'static str) -> Vec<Spec> {
    let matrix = Operand::new(dtype, &[2, 3], &[7.0, -7.0, 5.5, -5.5, 3.0, -3.0]);
    let divisors = [
        ("row", Operand::new(dtype, &[3], &[3.0, -2.0, 2.5])),
        ("column", Operand::new(dtype, &[2, 1], &[3.0, -2.0])),
        ("splat", Operand::new(dtype, &[1], &[-4.0])),
        ("rank_zero", Operand::new(dtype, &[], &[2.0])),
    ];
    let mut rows = Vec::new();
    for (kind, divisor) in &divisors {
        rows.push(row(&format!("divisor_{kind}"), dtype, (&matrix, divisor)));
        rows.push(row(&format!("dividend_{kind}"), dtype, (divisor, &matrix)));
    }

    // Both operands broadcast against each other.
    rows.push(row(
        "both_broadcast",
        dtype,
        (
            &Operand::new(dtype, &[2, 1], &[7.5, -7.5]),
            &Operand::new(dtype, &[1, 3], &[2.0, -3.0, 4.0]),
        ),
    ));
    rows
}

/// Mixed F32/F64 pairs: the result is F64 when both are dimensioned, and the dimensioned operand's
/// dtype wins over a rank-zero operand of the other width.
fn promotion_rows() -> Vec<Spec> {
    let mut rows = Vec::new();
    for (first_dtype, second_dtype) in [("f32", "f64"), ("f64", "f32")] {
        for (first_zero, second_zero) in
            [(false, false), (true, true), (false, true), (true, false)]
        {
            let first = Operand::new(
                first_dtype,
                if first_zero { &[] } else { &[3] },
                &[5.5, -7.0, 0.1],
            );
            let second = Operand::new(
                second_dtype,
                if second_zero { &[] } else { &[3] },
                &[0.3, 2.0, -0.7],
            );
            let name = format!(
                "floor_remainder_mixed_{first_dtype}_{second_dtype}_z{first_zero}_z{second_zero}"
            );
            rows.push(Spec::of(name, first, second));
        }
    }
    rows
}

/// A dividend or divisor that is sliced at an element offset, transposed or expanded.
fn layout_rows(dtype: &'static str) -> Vec<Spec> {
    let mut rows = Vec::new();
    for slot in [0, 1] {
        for recipe in [
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: 18,
            },
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            ViewRecipe::Expand { shape: vec![2, 3] },
        ] {
            let shape: &[usize] = if matches!(recipe, ViewRecipe::Slice { .. }) {
                &[17]
            } else {
                &[2, 3]
            };

            let left = Operand::new(dtype, shape, &[7.0, -5.5, 0.1]);
            let right = Operand::new(dtype, shape, &[3.0, 0.7, -2.0]);
            let operand = ["dividend", "divisor"][slot];

            rows.push(Spec {
                name: format!("floor_remainder_{dtype}_layout_{operand}_{recipe:?}"),
                fixture: laid_out(&pair_fixture(&left, &right), slot, recipe.clone()),
                left,
                right,
            });
        }
    }
    rows
}
