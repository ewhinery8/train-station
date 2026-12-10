//! The fixtures of the F32 and F64 `div_trunc` gradient that the floor `remainder`
//! rows do not hold: a result of rank nine (above the inline rank of eight) with a size-one axis
//! on each side, empty results against a size-one operand (the divisor's gradient keeps its own
//! shape `[1]`, not the empty shape of the result), and quotients that overflow, underflow or
//! are an IEEE class (`x / 0`, `0 / 0`, `inf / inf`). The truncated quotient has a present
//! positive zero gradient for every requested float operand at its own shape whatever the
//! quotient or the seed (d06a to d06e); these rows put the nonfinite and shapeless-result
//! quotients under that rule. They feed the gradient fixtures of `div_trunc` and, with the floor
//! expectation, those of `remainder` (the divisor's `-seed * floor_quotient` at the
//! same shapes and classes).

use super::Spec;
use crate::correctness::dtype_half::equality::Operand;

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// Rank nine, 12 elements each, 72 in the result.
const RANK9_LEFT: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RANK9_RIGHT: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];

/// The largest finite value, the smallest subnormal and the smallest normal value of `dtype`.
fn limits(dtype: &str) -> (f64, f64, f64) {
    match dtype {
        "f32" => (
            f64::from(f32::MAX),
            f64::from(f32::from_bits(1)),
            f64::from(f32::MIN_POSITIVE),
        ),
        _ => (f64::MAX, f64::from_bits(1), f64::MIN_POSITIVE),
    }
}

/// The extent fixtures, F32 then F64. An empty F64 result has no seed on the worker wire, so
/// the empty rows are F32 only (the typed core test owns the F64 case).
pub(in super::super) fn specs() -> Vec<Spec> {
    let mut rows = Vec::new();
    for dtype in ["f32", "f64"] {
        let (max, tiny, normal) = limits(dtype);
        let row = |name: &str, left: Operand, right: Operand| {
            Spec::of(
                format!("floor_remainder_{dtype}_extent_{name}"),
                left,
                right,
            )
        };
        let vector = |values: &[f64]| Operand::new(dtype, &[values.len()], values);

        rows.push(row(
            "rank9",
            Operand::new(
                dtype,
                &RANK9_LEFT,
                &[
                    7.5, -7.5, 2.25, -2.25, 0.0, -0.0, 100.0, -100.0, 3.0, -3.0, 0.1, INF,
                ],
            ),
            Operand::new(
                dtype,
                &RANK9_RIGHT,
                &[
                    2.0, -2.0, 0.5, 0.0, -0.0, 3.0, -0.25, 1.0e-3, INF, -INF, 7.0, 0.0,
                ],
            ),
        ));
        rows.push(row(
            "quotient_overflow",
            vector(&[max, -max, 0.5 * max, 1.0, -1.0, 6.0, max, -max]),
            vector(&[0.5, 0.5, tiny, tiny, tiny, 3.0, -0.25, -0.25]),
        ));
        rows.push(row(
            "quotient_underflow",
            vector(&[normal, -normal, tiny, -tiny, 1.0, -1.0]),
            vector(&[2.0, 2.0, 2.0, 2.0, max, max]),
        ));
        rows.push(row(
            "quotient_classes",
            vector(&[0.0, -0.0, 1.0, -1.0, INF, -INF, INF, 1.0, NAN, 2.0]),
            vector(&[0.0, -0.0, 0.0, -0.0, INF, INF, -INF, INF, 0.0, NAN]),
        ));

        if dtype == "f32" {
            rows.push(row(
                "empty_vector_one",
                Operand::new(dtype, &[0], &[]),
                Operand::new(dtype, &[1], &[3.0]),
            ));
            rows.push(row(
                "empty_inner_one",
                Operand::new(dtype, &[2, 0], &[]),
                Operand::new(dtype, &[2, 1], &[3.0, -3.0]),
            ));
        }
    }
    rows
}
