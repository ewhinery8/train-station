//! Native `remainder` of a half with a wider float: the pairs whose result is F32 or F64, not a
//! half. A dimensioned half beside a dimensioned F32/F64 (or the other half) promotes to the
//! wider float, and a rank-zero half beside a dimensioned wider float does too; the rank-zero
//! wider float beside a dimensioned half stays a half and is observed with the shared fixtures.
//! The result is the same `fmod` and sign-corrected sum computed in the result float, with the
//! F32 vector lane's quotient-overflow defect recorded rather than assumed absent.

use std::collections::BTreeMap;

use super::super::half_div_floor::{CHUNK, dividend_row};
use super::super::half_div_floor_hypotheses::FORMATS;
use super::super::shaped;
use super::divisors;
use crate::correctness::half_floor_remainder::wider_element;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, run_typed_in};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

/// Dtypes of an operand pair.
const DTYPES: [&str; 4] = ["f16", "bf16", "f32", "f64"];

/// Elements of a vector operand: two vector chunks and a tail.
const COUNT: usize = 2 * CHUNK + 6;

/// How the operands are shaped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Shapes {
    VectorVector,
    ZeroVector,
    VectorZero,
}

/// An operand of `dtype` over `values`: its packed bytes and the exact values it holds.
fn operand(dtype: &str, dimensioned: bool, values: &[f32]) -> (Packed, Vec<f64>) {
    let values = if dimensioned { values } else { &values[..1] };
    let shape: Vec<i64> = if dimensioned {
        vec![values.len() as i64]
    } else {
        Vec::new()
    };

    let (bytes, exact): (Vec<u8>, Vec<f64>) = match dtype {
        "f16" | "bf16" => {
            let format = FORMATS[usize::from(dtype == "bf16")];
            (
                format.bytes(values),
                values
                    .iter()
                    .map(|&value| f64::from(format.widen(format.narrow(value))))
                    .collect(),
            )
        }
        "f32" => (
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            values.iter().map(|&value| f64::from(value)).collect(),
        ),
        _ => (
            values
                .iter()
                .flat_map(|&value| f64::from(value).to_le_bytes())
                .collect(),
            values.iter().map(|&value| f64::from(value)).collect(),
        ),
    };

    (shaped(dtype, &shape, bytes), exact)
}

/// Whether a native element equals the independent `wider_element` (bit 0), or is NaN where it is not
/// (bit 2), as a mask.
fn mask(result: &str, (dividend, divisor): (f64, f64), native: &[u8]) -> usize {
    let expected = wider_element(result, dividend, divisor);
    let value = if result == "f32" {
        f64::from(f32::from_le_bytes(native.try_into().unwrap()))
    } else {
        f64::from_le_bytes(native.try_into().unwrap())
    };
    let equal = expected.to_bits() == value.to_bits() || (expected.is_nan() && value.is_nan());

    usize::from(equal) | usize::from(value.is_nan() && !expected.is_nan()) << 2
}

type Table = BTreeMap<(&'static str, &'static str, Shapes), (&'static str, [usize; 8])>;

#[allow(clippy::print_stdout)]
fn observe(workers: u32) -> Table {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut table = Table::new();
    let dividends = dividend_row(FORMATS[1], (COUNT, 0));
    let divisor_values: Vec<f32> = divisors(FORMATS[0])
        .into_iter()
        .chain([0.1, 1.0e-30, 3.0e38, -0.7])
        .cycle()
        .take(COUNT)
        .collect();

    for left in DTYPES {
        for right in DTYPES {
            let halves = [left, right]
                .iter()
                .filter(|dtype| dtype.ends_with("16"))
                .count();

            if left == right || halves == 0 {
                continue;
            }
            let result = if left == "f64" || right == "f64" {
                "f64"
            } else {
                "f32"
            };

            for shapes in [Shapes::VectorVector, Shapes::ZeroVector, Shapes::VectorZero] {
                // A rank-zero operand only keeps the result float when it is the half.
                let zero_is_half = |dtype: &str| dtype.ends_with("16");

                match shapes {
                    Shapes::ZeroVector if !zero_is_half(left) || zero_is_half(right) => continue,
                    Shapes::VectorZero if !zero_is_half(right) || zero_is_half(left) => continue,
                    _ => {}
                }

                let (first, first_values) = operand(left, shapes != Shapes::ZeroVector, &dividends);
                let (second, second_values) =
                    operand(right, shapes != Shapes::VectorZero, &divisor_values);
                let (code, bytes) =
                    run_typed_in(&context, (RecipeId::Remainder, &[first, second], &[])).unwrap();
                assert_eq!(
                    code,
                    code_of(result),
                    "{left} {right} {shapes:?} result dtype"
                );

                let width = if result == "f32" { 4 } else { 8 };
                let mut counts = [0; 8];
                for (index, native) in bytes.chunks_exact(width).enumerate() {
                    let operands = (
                        first_values[index % first_values.len()],
                        second_values[index % second_values.len()],
                    );
                    let mask = mask(result, operands, native);

                    if mask & 4 != 0 {
                        // The defect is confined to finite pairs whose F32 quotient overflows.
                        let (dividend, divisor) = (operands.0 as f32, operands.1 as f32);
                        assert!(
                            dividend.is_finite()
                                && divisor.is_finite()
                                && (dividend / divisor).is_infinite(),
                            "{left} {right} {dividend:?} % {divisor:?}"
                        );
                    }
                    counts[mask] += 1;
                }

                assert_eq!(
                    bytes.len(),
                    COUNT * width,
                    "{left} {right} {shapes:?} length"
                );

                println!(
                    "half remainder wider workers={workers} {left} {right} {shapes:?} {result} mask 0..7 {counts:?}"
                );
                table.insert((left, right, shapes), (result, counts));
            }
        }
    }

    table
}

/// Every wider-result element equals the independent `wider_element` in the result float except the
/// F32 vector lane's quotient-overflow NaNs, which only a BF16 operand produces; the table is the
/// same at one and four workers.
#[test]
fn half_remainder_native_wider_result_pairs() {
    let tables = [1, 4].map(observe);

    assert_eq!(tables[0], tables[1]);
    let defects: usize = tables[0]
        .values()
        .map(|(_, counts)| counts[4..].iter().sum::<usize>())
        .sum();
    let unexplained: usize = tables[0]
        .values()
        .map(|(_, counts)| counts[0] + counts[2] + counts[6])
        .sum();

    assert_eq!(tables[0].len(), EXPECTED_ROWS);
    assert_eq!((defects, unexplained), EXPECTED_DEFECTS);
}

/// Pairs observed: ten dimensioned-vector pairs of different dtypes with a half, plus the
/// rank-zero half beside a dimensioned F32 or F64 in both orders (four cells each).
const EXPECTED_ROWS: usize = 18;

/// Native-NaN elements where the independent value is not NaN (BF16 beside F16 or F32, both
/// orders, result F32: 1 + 2 + 1 + 2) and elements that equal neither (none).
const EXPECTED_DEFECTS: (usize, usize) = (6, 0);
