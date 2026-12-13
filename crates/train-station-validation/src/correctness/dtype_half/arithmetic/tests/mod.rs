//! The independent `add`/`sub`/`mul`/`div` expectations are internally consistent and reject their
//! faults. The incumbent behaviour is pinned: an integer/Bool-half pair of one rank keeps its F32
//! promotion, a pair whose rank rule selects the half returns the half, and `sub` refuses Bool.

#![allow(clippy::print_stdout)]

pub(super) mod fault;

use super::super::encode;
use super::{
    Arithmetic, Cotangent, Incumbent, Operand, Rounding, Scenario, Spec, decode, matches,
    matches_cotangent, matches_float32, scenario, scenarios, specs,
};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

const INTEGERS: [&str; 11] = [
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

fn values(half: &str, tensor: &EncodedTensor) -> Vec<f64> {
    let (pairs, _) = tensor.bytes().as_chunks::<2>();

    pairs
        .iter()
        .map(|pair| decode(u16::from_le_bytes(*pair), half == "bf16"))
        .collect()
}

fn literal(operation: Arithmetic, left: Operand, right: Operand) -> Scenario {
    let half = [left.dtype, right.dtype]
        .into_iter()
        .find(|dtype| matches!(*dtype, "f16" | "bf16"))
        .unwrap();

    scenario(
        operation,
        &Spec::of(format!("half_quotient_{half}_literal"), left, right),
    )
}

fn expected(row: &Scenario) -> &EncodedTensor {
    row.expected.as_ref().unwrap()
}

#[test]
fn half_arithmetic_fixture_matrix() {
    for (operation, (fixtures, refused, independent_only, views)) in
        Arithmetic::ALL.into_iter().zip(EXPECTED_MATRIX)
    {
        let rows = scenarios(operation);
        let prefix = format!("half_{}_", operation.name());
        let integer_cells = rows
            .iter()
            .filter(|row| {
                INTEGERS.iter().any(|integer| {
                    row.name
                        .starts_with(&format!("{prefix}{integer}_{}_z", row.half))
                })
            })
            .count();
        let names: std::collections::BTreeSet<_> = rows.iter().map(|row| &row.name).collect();
        let counts = (
            rows.len(),
            rows.iter().filter(|row| row.expected.is_none()).count(),
            rows.iter().filter(|row| row.native.is_none()).count(),
            rows.iter().filter(|row| row.vjps.is_empty()).count(),
        );
        println!("{prefix} fixtures/refused/independent_only/no_vjp={counts:?}");

        assert_eq!(names.len(), rows.len(), "unique fixture names");
        assert!(names.iter().all(|name| name.starts_with(&prefix)));
        assert_eq!(integer_cells, 176);
        assert_eq!(counts, (fixtures, refused, independent_only, views));
    }
}

/// Per operation: fixtures, refused pairs, rows without a native expectation and rows without a
/// VJP. `sub` refuses the 16 Bool cells and six other Bool rows; its refused rows have no VJP.
const EXPECTED_MATRIX: [(usize, usize, usize, usize); 4] = [
    (342, 0, 36, 0),
    (342, 22, 58, 22),
    (342, 0, 42, 0),
    (344, 0, 42, 0),
];

#[test]
fn half_arithmetic_literals_convert_each_operand_to_the_half_before_combining() {
    // 2049 is a tie between the F16 values 2048 and 2050: it converts to 2048 (round to even).
    for (operation, result) in [
        (Arithmetic::Add, 2048.0),
        (Arithmetic::Sub, 2047.0),
        (Arithmetic::Mul, 2048.0),
        (Arithmetic::Div, 2048.0),
    ] {
        let row = literal(
            operation,
            Operand::new("i16", &[1], &[2049.0]),
            Operand::new("f16", &[1], &[1.0]),
        );

        assert_eq!(values("f16", expected(&row)), [result], "{operation:?}");
    }

    // BF16 257 converts to 256; an F16 overflow converts to infinity.
    let row = literal(
        Arithmetic::Add,
        Operand::new("i16", &[1], &[257.0]),
        Operand::new("bf16", &[1], &[0.0]),
    );
    assert_eq!(values("bf16", expected(&row)), [256.0]);

    let row = literal(
        Arithmetic::Add,
        Operand::new("i32", &[1], &[70000.0]),
        Operand::new("f16", &[1], &[0.0]),
    );
    assert_eq!(values("f16", expected(&row)), [f64::INFINITY]);

    // A true division converts the integer straight to the half: 70000 / 2 is infinite in F16.
    let row = literal(
        Arithmetic::Div,
        Operand::new("i32", &[1], &[70000.0]),
        Operand::new("f16", &[1], &[2.0]),
    );
    assert_eq!(values("f16", expected(&row)), [f64::INFINITY]);
}

#[test]
fn half_arithmetic_mul_and_div_read_the_original_single_element_operand() {
    // The rank-zero integer 2049 reaches ATen's `mul`/`div` as f32(2049), not as the half 2048;
    // `add` and `sub` read the converted 2048.
    let half = Operand::new("f16", &[3], &[1.0, 3.0, 5.0]);
    let scalar = Operand::new("i16", &[], &[2049.0]);
    let outcome = |operation| {
        let row = literal(operation, half.clone(), scalar.clone());
        (row.rounding, values("f16", expected(&row)))
    };

    assert_eq!(outcome(Arithmetic::Add).0, Rounding::General);
    // 2048 + [1, 3, 5] rounds to the F16 grid of spacing 2 (ties to even).
    assert_eq!(outcome(Arithmetic::Add).1, [2048.0, 2052.0, 2052.0]);
    assert_eq!(outcome(Arithmetic::Sub).1, [-2047.0, -2045.0, -2043.0]);

    let (class, mul) = outcome(Arithmetic::Mul);
    assert_eq!(class, Rounding::SingleElement);
    let direct: Vec<f64> = [1.0, 3.0, 5.0]
        .iter()
        .map(|&value| decode(encode(value * 2049.0, false), false))
        .collect();
    assert_eq!(mul, direct);
    let converted: Vec<f64> = [1.0, 3.0, 5.0]
        .iter()
        .map(|&value| decode(encode(value * 2048.0, false), false))
        .collect();
    assert_ne!(mul, converted, "the original and converted operands differ");

    let (class, div) = outcome(Arithmetic::Div);
    assert_eq!(class, Rounding::SingleElement);
    // A native single-element divisor on the right; the operands are not reversed here.
    assert!(div.iter().all(|value| *value < 1.0));

    // As a first operand the same integer is converted like any other operand.
    let row = literal(Arithmetic::Mul, scalar.clone(), half.clone());
    assert_eq!(row.rounding, Rounding::General);
    assert_eq!(values("f16", expected(&row)), converted);
}

#[test]
fn half_arithmetic_bool_subtraction_is_refused_and_every_other_operation_accepts_bool() {
    let all = specs();
    let mut refused = 0;
    for operation in Arithmetic::ALL {
        for (row, spec) in scenarios(operation).iter().zip(&all) {
            let bool_operand = [spec.left.dtype, spec.right.dtype].contains(&"bool");
            let refuses = operation == Arithmetic::Sub && bool_operand;
            assert_eq!(row.expected.is_none(), refuses, "{}", row.name);
            assert!(!refuses || row.native.is_none(), "{}", row.name);
            assert_eq!(matches!(row.incumbent, Incumbent::Refused), refuses);
            assert!(!refuses || row.vjps.is_empty(), "{}", row.name);
            refused += usize::from(refuses);
        }
    }
    assert_eq!(refused, 22);
}

#[test]
fn half_arithmetic_vjp_literals_follow_the_autograd_formulas() {
    for half in ["f16", "bf16"] {
        // Seed [1.5, -2, 0.5]; first [4, -3, 0.5], second [2, 2, 2].
        let first = Operand::new(half, &[3], &[4.0, -3.0, 0.5]);
        let second = Operand::new(half, &[3], &[2.0, 2.0, 2.0]);
        let seed = [1.5, -2.0, 0.5];
        let check = |operation, left: &[f64], right: &[f64]| {
            let row = literal(operation, first.clone(), second.clone());
            let vjp = &row.vjps[0];
            let got =
                |cotangent: &Option<Cotangent>| values(half, &cotangent.as_ref().unwrap().expected);
            assert_eq!(got(&vjp.first), left, "{operation:?} first");
            assert_eq!(got(&vjp.second), right, "{operation:?} second");
        };

        check(Arithmetic::Add, &seed, &seed);
        check(Arithmetic::Sub, &seed, &[-1.5, 2.0, -0.5]);
        // mul: grad * other and grad * self.
        check(Arithmetic::Mul, &[3.0, -4.0, 1.0], &[6.0, 6.0, 0.25]);
        // div: grad / other and -grad * ((self / other) / other).
        check(Arithmetic::Div, &[0.75, -1.0, 0.25], &[-1.5, -1.5, -0.0625]);
    }
}

#[test]
fn half_arithmetic_broadcast_operand_sums_in_half_and_keeps_its_dtype() {
    // A rank-zero F32 operand against a half vector: the result is half, the F32 operand's
    // gradient is the half sum of the contributions cast to F32.
    let row = literal(
        Arithmetic::Mul,
        Operand::new("f16", &[3], &[1.0, 2.0, 3.0]),
        Operand::new("f32", &[], &[1.0]),
    );
    let signed = &row.vjps[0];
    let second = signed.second.as_ref().unwrap();

    assert_eq!(second.dtype, "f32");
    assert_eq!(second.expected.shape(), &[] as &[u64]);
    // seed [1.5, -2, 0.5] times first [1, 2, 3] = [1.5, -4, 1.5], summed: -1.
    assert_eq!(second.expected.bytes(), (-1.0f32).to_le_bytes());
    assert_eq!(signed.first.as_ref().unwrap().dtype, "f16");
    assert_eq!(row.gradient_slots(), 3);
}

/// The cotangent of a tracked F32 factor is the half sum of half-rounded products (ATen's
/// `mul_tensor_backward`), which an F32 sum of F32 products does not equal. The vector
/// is the one the core defect was observed on; the F32 route's sum is not a half value.
#[test]
fn half_arithmetic_factor_cotangent_rounds_each_product_to_the_half() {
    let first = Operand::new("f16", &[6], &[1.1, 2.3, 3.7, 4.9, -5.3, 6.1]);
    let firsts = first.values("f16", false);
    let row = literal(Arithmetic::Mul, first, Operand::new("f32", &[], &[3.3]));
    let signed = &row.vjps[0];
    let wanted = signed.second.as_ref().unwrap();
    assert_eq!(wanted.dtype, "f32");

    let seeds = values("f16", &signed.seed);
    let unrounded: f32 = seeds
        .iter()
        .zip(&firsts)
        .map(|(seed, first)| *seed as f32 * *first as f32)
        .sum();
    let got = f32::from_le_bytes(wanted.expected.bytes().try_into().unwrap());

    assert_ne!(got, unrounded, "{got} {unrounded}");
    // The half sum is itself a half value, widened to the factor's dtype.
    assert_eq!(f64::from(got), decode(encode(f64::from(got), false), false));
    assert_ne!(
        f64::from(unrounded),
        decode(encode(f64::from(unrounded), false), false)
    );
}

#[test]
fn half_arithmetic_integer_operands_have_no_gradient() {
    for operation in Arithmetic::ALL {
        let rows = scenarios(operation);
        let name = |reverse| {
            format!(
                "half_{}_i32_f16_zfalse_zfalse_reverse{reverse}",
                operation.name()
            )
        };
        let row = named(&rows, &name(false));
        assert_eq!(row.gradient_slots(), 2);
        assert!(row.vjps.iter().all(|vjp| vjp.first.is_none()));

        let row = named(&rows, &name(true));
        assert_eq!(row.gradient_slots(), 1);
        assert!(row.vjps.iter().all(|vjp| vjp.second.is_none()));
    }
}

#[test]
fn half_arithmetic_gradient_dtypes_follow_the_operands() {
    let mut widened = 0;
    for operation in Arithmetic::ALL {
        for row in &scenarios(operation) {
            for vjp in &row.vjps {
                for (cotangent, slot) in [(&vjp.first, 0), (&vjp.second, 1)] {
                    let Some(cotangent) = cotangent else { continue };
                    let operand = &row.fixture.bases()[slot];
                    assert_eq!(cotangent.dtype, operand.dtype(), "{}", row.name);
                    assert_eq!(
                        cotangent.expected.shape(),
                        operand
                            .shape()
                            .iter()
                            .map(|&dim| dim as u64)
                            .collect::<Vec<_>>(),
                        "{}",
                        row.name
                    );
                    widened += usize::from(matches!(cotangent.dtype, "f32" | "f64"));
                }
            }
        }
    }
    assert!(widened > 0);
}

fn apply(
    operation: Arithmetic,
    first: &train_station::Tensor,
    second: &train_station::Tensor,
) -> Result<train_station::Tensor, train_station::TensorError> {
    match operation {
        Arithmetic::Add => first.add(second),
        Arithmetic::Sub => first.sub(second),
        Arithmetic::Mul => first.mul(second),
        Arithmetic::Div => first.div(second),
    }
}

/// The switched core: every integer/Bool-half pair returns the half the independent rule gives
/// (the 154 or 140 cells that were F32-promoted, and the single-element `mul`/`div` cells that
/// read a half-converted operand now read the original), a pair whose rank rule already selected
/// the half is unchanged, and a Bool subtraction is still refused.
#[test]
fn half_arithmetic_switched_pairs_return_the_half_on_the_core() {
    for (operation, expected_counts) in Arithmetic::ALL.into_iter().zip(EXPECTED_PINS) {
        let (mut switched, mut halves, mut flipped, mut refused) = (0, 0, 0, 0);
        let mut double_rounded = 0;
        for row in scenarios(operation) {
            let inputs = row.fixture.import().unwrap();
            let before: Vec<_> = inputs
                .iter()
                .map(|input| encode_tensor_bytes(input).unwrap())
                .collect();

            let result = apply(operation, &inputs[0], &inputs[1]);
            let tensor = |result: &train_station::Tensor| {
                EncodedTensor::new(
                    result.shape().iter().map(|&dim| dim as u64).collect(),
                    encode_tensor_bytes(result).unwrap(),
                )
            };

            match (&row.incumbent, result) {
                (Incumbent::Refused, Err(error)) => {
                    assert_eq!(
                        error.kind(),
                        train_station::ErrorKind::Dtype,
                        "{}",
                        row.name
                    );
                    refused += 1;
                }
                (incumbent, Ok(result)) => {
                    // The core converts each integer to the half in one rounding, which is the
                    // independent expectation; the native F32-staged conversion differs on the
                    // exact-midpoint cells counted below (a workspace divergence).
                    let want = row.expected.as_ref().unwrap();
                    assert!(
                        matches(want, row.half, result.dtype().name(), &tensor(&result)),
                        "{}",
                        row.name
                    );

                    if let Some(native) = &row.native {
                        double_rounded += usize::from(native.bytes() != want.bytes());
                    }

                    match incumbent {
                        Incumbent::Float32(pin) => {
                            assert!(
                                !matches_float32(pin, result.dtype().name(), &tensor(&result)),
                                "{} still F32",
                                row.name
                            );
                            switched += 1;
                        }
                        Incumbent::ConvertedScalar(pin) => {
                            assert!(
                                !matches(pin, row.half, result.dtype().name(), &tensor(&result)),
                                "{} still half-converted",
                                row.name
                            );
                            flipped += 1;
                        }
                        Incumbent::Half => halves += 1,
                        Incumbent::Refused => panic!("{}: refused pin but core accepts", row.name),
                    }
                }
                (pin, Err(error)) => panic!("{}: pin {pin:?} but core error {error}", row.name),
            }

            for (input, bytes) in inputs.iter().zip(before) {
                assert_eq!(encode_tensor_bytes(input).unwrap(), bytes, "{}", row.name);
            }
        }

        println!(
            "half_{} switched: f32_to_half={switched} half={halves} original_scalar={flipped} refused={refused} native_double_rounded={double_rounded}",
            operation.name()
        );

        assert_eq!(
            (switched, halves, flipped, refused),
            expected_counts,
            "{operation:?}"
        );
        assert_eq!(double_rounded, 2, "{operation:?}");
    }
}

/// Per operation: switched from F32, already-half, flipped to the original scalar (the
/// incumbent's `mul`/`div` divergence from ATen) and refused cells.
const EXPECTED_PINS: [(usize, usize, usize, usize); 4] = [
    (154, 188, 0, 0),
    (140, 180, 0, 22),
    (154, 163, 25, 0),
    (154, 163, 27, 0),
];

#[test]
fn half_arithmetic_checker_rejects_structure_and_value_faults() {
    for row in scenarios(Arithmetic::Mul) {
        let expected = expected(&row);
        assert!(matches(expected, row.half, row.half, expected));
        assert!(!matches(expected, row.half, "f32", expected));

        let mut shape = expected.shape().to_vec();
        shape.push(1);
        assert!(!matches(
            expected,
            row.half,
            row.half,
            &EncodedTensor::new(shape, expected.bytes().to_vec())
        ));

        for cotangent in row
            .vjps
            .iter()
            .flat_map(|vjp| [&vjp.first, &vjp.second])
            .flatten()
        {
            assert!(matches_cotangent(
                cotangent,
                cotangent.dtype,
                &cotangent.expected
            ));
            let other = if cotangent.dtype == "f64" {
                "f32"
            } else {
                "f64"
            };
            assert!(!matches_cotangent(cotangent, other, &cotangent.expected));
        }
    }
}

/// The edge fixtures reach what they are for: a sum at or above half a unit past the largest half
/// overflows to infinity while one just under rounds back to it, a product overflows, equal values
/// cancel to a signed zero and a subnormal product underflows, the broadcast has rank nine on both
/// sides and every empty fixture has an empty result with a gradient the shape of each operand.
#[test]
fn half_arithmetic_edge_fixtures_reach_overflow_cancellation_rank_and_empty_cases() {
    for operation in [Arithmetic::Add, Arithmetic::Sub, Arithmetic::Mul] {
        let rows = scenarios(operation);
        for half in ["f16", "bf16"] {
            let prefix = format!("half_{}_{half}_edge_", operation.name());
            let result =
                |name: &str| values(half, expected(named(&rows, &format!("{prefix}{name}"))));

            let overflow = result("overflow");
            assert_eq!(overflow.len(), 30);
            assert!(
                overflow.iter().any(|value| value.is_infinite()),
                "{operation:?}/{half}"
            );
            assert!(
                overflow.iter().any(|value| value.is_finite()),
                "{operation:?}/{half}"
            );

            let (max, _) = super::edges::largest(half);
            if operation != Arithmetic::Mul {
                // `max` and `max` plus a unit's half: the tie goes to the even neighbour, infinity;
                // the lane just under rounds back to `max`.
                assert!(overflow.contains(&f64::INFINITY) || overflow.contains(&f64::NEG_INFINITY));
                assert!(overflow.iter().any(|&value| value.abs() == max));
            }

            let subnormal = result("subnormal");
            assert_eq!(subnormal.len(), 42);
            assert!(
                subnormal
                    .iter()
                    .any(|value| *value == 0.0 && value.is_sign_negative())
            );
            assert!(
                subnormal
                    .iter()
                    .any(|value| *value == 0.0 && value.is_sign_positive())
            );

            let rank = named(&rows, &format!("{prefix}rank9_both"));
            assert_eq!(expected(rank).shape(), [3, 2, 2, 1, 1, 1, 1, 1, 2]);
            assert_eq!(rank.fixture.tensors()[0].shape().len(), 9);
            assert_eq!(rank.fixture.tensors()[1].shape().len(), 9);
            assert!(rank.vjps.iter().all(|vjp| {
                vjp.first
                    .as_ref()
                    .is_some_and(|c| c.expected.shape() == [3, 1, 2, 1, 1, 1, 1, 1, 1])
                    && vjp
                        .second
                        .as_ref()
                        .is_some_and(|c| c.expected.shape() == [1, 2, 1, 1, 1, 1, 1, 1, 2])
            }));

            for name in ["inner_left", "inner_right", "outer", "rank_zero"] {
                let row = named(&rows, &format!("{prefix}empty_{name}"));
                assert_eq!(expected(row).shape().iter().product::<u64>(), 0, "{name}");
                assert_eq!(row.vjps.len(), 2, "{name}");
            }
        }
    }

    // The saturating seed overflows a `mul` gradient and leaves an `add` gradient the seed.
    let mul = scenarios(Arithmetic::Mul);
    let saturating = named(&mul, "half_mul_f16_edge_overflow")
        .vjps
        .iter()
        .find(|vjp| vjp.seed_name == "saturating")
        .expect("a saturating seed");
    let gradient = values("f16", &saturating.first.as_ref().unwrap().expected);
    assert!(gradient.iter().any(|value| value.is_infinite()));
}

/// The quotient fixtures reach what they are for: the largest half over one half overflows to a
/// signed infinity while over one stays finite, a divisor of zero gives infinities and NaN, the
/// smallest subnormal over two ties to the even neighbour (a signed zero), over a half stays a
/// subnormal, and the rank-nine and empty fixtures match the other operations'; a saturating seed
/// overflows the first-operand gradient (`seed / divisor` with a divisor below one).
#[test]
fn half_div_edge_fixtures_reach_overflow_underflow_zero_divisor_rank_and_empty_cases() {
    let rows = scenarios(Arithmetic::Div);
    for half in ["f16", "bf16"] {
        let brain = half == "bf16";
        let prefix = format!("half_div_{half}_edge_");
        let result = |name: &str| values(half, expected(named(&rows, &format!("{prefix}{name}"))));
        let (max, _) = super::edges::largest(half);
        let tiny = decode(1, brain);

        let overflow = result("overflow");
        assert_eq!(overflow.len(), 30);
        assert!(overflow.contains(&f64::INFINITY) && overflow.contains(&f64::NEG_INFINITY));
        assert!(overflow.iter().any(|value| value.abs() == max), "{half}");
        // Lane `i` pairs `left[i % 5]` with `right[i % 6]`: `max / 0.5` overflows, `max / 1` is `max`.
        assert_eq!(overflow[0], f64::INFINITY, "{half}");
        assert_eq!(overflow[15], max, "{half}");

        let underflow = result("underflow");
        assert_eq!(underflow.len(), 30);
        // `tiny / 2` is a tie, and the even neighbour is zero; `-tiny / 2` is a negative zero;
        // `3 tiny / 2` goes to `2 tiny`.
        assert!(
            underflow[0] == 0.0 && underflow[0].is_sign_positive(),
            "{half}"
        );
        assert!(
            underflow[12] == 0.0 && underflow[12].is_sign_negative(),
            "{half}"
        );
        assert_eq!(underflow[6], 2.0 * tiny, "{half}");
        assert!(underflow.contains(&(2.0 * tiny)), "{half}");
        assert!(underflow.iter().any(|value| value.abs() == tiny), "{half}");

        let zero = result("subnormal");
        assert_eq!(zero.len(), 42);
        assert!(zero.iter().any(|value| value.is_nan()), "0 / 0");
        assert!(zero.contains(&f64::INFINITY) && zero.contains(&f64::NEG_INFINITY));
        assert!(
            zero.iter()
                .any(|value| *value == 0.0 && value.is_sign_negative())
        );
        assert!(
            zero.iter()
                .any(|value| *value == 0.0 && value.is_sign_positive())
        );

        let rank = named(&rows, &format!("{prefix}rank9_both"));
        assert_eq!(expected(rank).shape(), [3, 2, 2, 1, 1, 1, 1, 1, 2]);

        for name in ["inner_left", "inner_right", "outer", "rank_zero"] {
            let row = named(&rows, &format!("{prefix}empty_{name}"));
            assert_eq!(expected(row).shape().iter().product::<u64>(), 0, "{name}");
            assert_eq!(row.vjps.len(), 2, "{name}");
        }

        let saturating = named(&rows, &format!("{prefix}overflow"))
            .vjps
            .iter()
            .find(|vjp| vjp.seed_name == "saturating")
            .expect("a saturating seed");
        let gradient = values(half, &saturating.first.as_ref().unwrap().expected);
        assert!(gradient.iter().any(|value| value.is_infinite()), "{half}");
    }
}
