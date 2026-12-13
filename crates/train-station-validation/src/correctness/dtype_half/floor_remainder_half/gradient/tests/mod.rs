//! The half floor `remainder` gradient expectations: hand-derived literal cells, state, dtype and
//! shape accounting per operand, the independent accumulation, and fault sensitivity of the
//! composition (quotient class and rounding mode, negation, product rounding, unbroadcast order,
//! operand slot) and of the cotangent matcher.

use super::super::super::equality::{Operand, number};
use super::super::super::fmod::{Cotangent, SIGNED_SEED, half_values, matches_cotangent, reduced};
use super::super::super::quotient::{Rounding, Spec};
use super::super::super::quotient_floor::element as quotient_element;
use super::super::specs;
use super::{GradientScenario, accumulated, composed, gradient_scenarios, row};
use crate::correctness::oracle::for_each_broadcast;
use crate::worker::EncodedTensor;

mod observe;
use observe::observe;

const HALVES: [&str; 2] = ["f16", "bf16"];

fn literal(half: &'static str, dividends: &[f64], divisors: &[f64]) -> GradientScenario {
    let name = format!("half_quotient_{half}_gradient_literal");
    let spec = Spec::of(
        name,
        Operand::new(half, &[dividends.len()], dividends),
        Operand::new(half, &[divisors.len()], divisors),
    );

    row(&spec).expect("a contiguous pair has gradients")
}

fn values(half: &str, tensor: &EncodedTensor) -> Vec<f64> {
    half_values(half, tensor)
}

#[test]
fn half_remainder_vjp_literals_compose_the_floor_quotient() {
    for half in HALVES {
        // floor([7, -7.5, 0.5, 7] / 3) = [2, -3, 0, 2] (a truncating quotient would give -2 for
        // the second); the seed [1.5, -2, 0.5, -0.25] gives -seed * quotient = [-3, -6, -0, 0.5].
        let row = literal(half, &[7.0, -7.5, 0.5, 7.0], &[3.0; 4]);
        let signed = &row.vjps[0];
        let divisor = values(half, &signed.divisor.as_ref().unwrap().expected);
        assert_eq!(&divisor[..2], [-3.0, -6.0]);
        assert!(divisor[2] == 0.0 && divisor[2].is_sign_negative());
        assert_eq!(divisor[3], 0.5);

        // The dividend receives the seed unchanged.
        let dividend = signed.dividend.as_ref().unwrap();
        assert_eq!(dividend.expected.bytes(), signed.seed.bytes());
    }
}

#[test]
fn half_remainder_broadcast_divisor_sums_in_half_and_keeps_its_dtype() {
    // A rank-zero F32 divisor over a half vector: the quotient is the single-element class, the
    // divisor gradient is the half sum of the products (-3 - 6 - 0) and the engine casts it to F32.
    let spec = Spec::of(
        "half_quotient_f16_gradient_sum_to".to_string(),
        Operand::new("f16", &[3], &[7.0, -7.5, 0.5]),
        Operand::new("f32", &[], &[3.0]),
    );
    let row = row(&spec).unwrap();
    let signed = &row.vjps[0];
    let divisor = signed.divisor.as_ref().unwrap();

    assert_eq!(row.division.rounding, Rounding::SingleElement);
    assert_eq!(divisor.dtype, "f32");
    assert_eq!(divisor.expected.shape(), &[] as &[u64]);
    assert_eq!(divisor.expected.bytes(), (-9.0f32).to_le_bytes());

    let dividend = signed.dividend.as_ref().unwrap();
    assert_eq!(dividend.dtype, "f16");
    assert_eq!(dividend.expected.shape(), &[3]);
    assert_eq!(row.gradient_slots(), 3);
}

#[test]
fn half_remainder_zero_divisor_gradient_follows_ieee() {
    for half in HALVES {
        // quotient [1/0, -1/0, 0/0] = [inf, -inf, NaN]; -seed * quotient for the seed
        // [1.5, -2, 0.5] is [-inf, -inf, NaN]: a zero divisor is data, not an error.
        let row = literal(half, &[1.0, -1.0, 0.0], &[0.0; 3]);
        let divisor = values(half, &row.vjps[0].divisor.as_ref().unwrap().expected);

        assert_eq!(&divisor[..2], [f64::NEG_INFINITY; 2]);
        assert!(divisor[2].is_nan());
        // The nonfinite seed row: [1, -1, 0] gives -1 * inf, +1 * -inf, -0 * NaN.
        let special = values(half, &row.vjps[1].divisor.as_ref().unwrap().expected);
        assert_eq!(&special[..2], [f64::NEG_INFINITY; 2]);
        assert!(special[2].is_nan());
    }
}

#[test]
fn half_remainder_integer_operands_have_no_gradient() {
    let rows = gradient_scenarios();
    let integer_dividend = rows
        .iter()
        .find(|row| row.forward.name == "half_remainder_i32_f16_zfalse_zfalse_reversefalse")
        .expect("integer dividend row");
    assert_eq!(integer_dividend.gradient_slots(), 2);
    assert!(
        integer_dividend
            .vjps
            .iter()
            .all(|vjp| vjp.dividend.is_none() && vjp.divisor.is_some())
    );

    let integer_divisor = rows
        .iter()
        .find(|row| row.forward.name == "half_remainder_i32_f16_zfalse_zfalse_reversetrue")
        .expect("integer divisor row");
    assert_eq!(integer_divisor.gradient_slots(), 1);
    assert!(
        integer_divisor
            .vjps
            .iter()
            .all(|vjp| vjp.dividend.is_some() && vjp.divisor.is_none())
    );
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_gradient_rows_cover_each_half_seed_and_operand_dtype() {
    let rows = gradient_scenarios();
    let (mut halves, mut widened, mut independent_only) = ([0; 2], 0, 0);

    for row in &rows {
        halves[usize::from(row.forward.half == "bf16")] += 1;
        let names: Vec<_> = row.vjps.iter().map(|vjp| vjp.seed_name).collect();
        assert_eq!(names, ["signed", "special"], "{}", row.forward.name);

        for vjp in &row.vjps {
            assert_eq!(vjp.seed.shape(), row.forward.expected.shape());
            for (slot, cotangent) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
                let operand = &row.fixture().bases()[slot];

                // Each gradient is in its operand's dtype and shape, present exactly when that
                // operand is floating.
                let floating = matches!(operand.dtype(), "f16" | "bf16" | "f32" | "f64");
                assert_eq!(cotangent.is_some(), floating, "{}", row.forward.name);
                let Some(cotangent) = cotangent else { continue };
                assert_eq!(cotangent.dtype, operand.dtype(), "{}", row.forward.name);
                let shape: Vec<u64> = row.fixture().tensors()[slot]
                    .shape()
                    .iter()
                    .map(|&dim| dim as u64)
                    .collect();
                assert_eq!(cotangent.expected.shape(), shape, "{}", row.forward.name);
                widened += usize::from(matches!(cotangent.dtype, "f32" | "f64"));
                independent_only += usize::from(cotangent.native.is_none());
            }
        }
    }

    println!(
        "half remainder gradient rows f16/bf16={halves:?} widened={widened} \
         independent-only={independent_only}"
    );

    assert!(halves.iter().all(|&count| count > 100), "{halves:?}");
    assert!(widened > 0 && independent_only > 0);
}

#[test]
fn half_remainder_accumulation_adds_in_the_operand_dtype() {
    for half in HALVES {
        let row = literal(half, &[7.0, -7.5, 0.5, 7.0], &[3.0; 4]);
        let divisor = row.vjps[0].divisor.as_ref().unwrap();

        // existing [0.25, -1.5, 3, 2] + [-3, -6, -0, 0.5].
        let sums = values(half, &accumulated(divisor));
        assert_eq!(sums, [-2.75, -7.5, 3.0, 2.5]);
    }

    let spec = Spec::of(
        "half_quotient_f16_gradient_accumulate".to_string(),
        Operand::new("f16", &[3], &[7.0, -7.5, 0.5]),
        Operand::new("f32", &[], &[3.0]),
    );
    let row = row(&spec).unwrap();
    let divisor = row.vjps[0].divisor.as_ref().unwrap();
    let sum = accumulated(divisor);

    // The F32 gradient is -9 and the existing F32 gradient 0.25.
    assert_eq!(sum.bytes(), (-8.75f32).to_le_bytes());
    assert_eq!(number("f32", sum.bytes()), -8.75);
}

#[test]
fn half_remainder_accumulation_rounds_once_in_the_half_not_the_wider_float() {
    // 0.25 + 2048 is not representable in F16 (spacing 2) and not in BF16 (spacing 16): the sum
    // rounds to the nearest half value, not to 2048.25.
    for half in HALVES {
        let cotangent = Cotangent {
            dtype: half,
            expected: EncodedTensor::new(vec![1], Operand::new(half, &[1], &[2048.0]).bytes),
            native: None,
        };

        assert_eq!(values(half, &accumulated(&cotangent)), [2048.0]);
    }
}

/// Rows whose operands are both stored contiguously as the row's half, with their specs.
fn half_rows() -> Vec<(GradientScenario, Spec)> {
    let specs: Vec<_> = specs()
        .into_iter()
        .filter(|spec| super::super::super::fmod::is_plain(&spec.fixture))
        .collect();

    gradient_scenarios()
        .into_iter()
        .zip(specs)
        .filter(|(row, _)| {
            row.fixture()
                .bases()
                .iter()
                .all(|base| base.dtype() == row.forward.half)
        })
        .collect()
}

/// The `div_floor` quotient of `spec` with `rounding` over every broadcast pair.
fn quotient(spec: &Spec, half: &'static str, rounding: Rounding) -> Vec<f64> {
    let shapes = spec.shapes();
    let (dividends, divisors) = (
        spec.left.values(half, false),
        spec.right.values(half, false),
    );

    let mut out = Vec::new();
    for_each_broadcast(&shapes, |_, first, second| {
        let bits = quotient_element(rounding, half, dividends[first], divisors[second]);
        out.push(super::super::super::decode(bits, half == "bf16"));
    });

    out
}

/// Divisor gradients of the half rows with `contributions` instead of the honest products,
/// counting the rows whose gradient changes.
fn rejected(contributions: impl Fn(&GradientScenario, &[f64], &Spec) -> Vec<f64>) -> usize {
    half_rows()
        .iter()
        .filter(|(row, spec)| {
            let vjp = &row.vjps[0];
            let seed = values(row.forward.half, &vjp.seed);
            let faulty = reduced(
                row.forward.half,
                &spec.right,
                1,
                (&spec.shapes(), &contributions(row, &seed, spec)),
            );

            !matches_cotangent(vjp.divisor.as_ref().unwrap(), row.forward.half, &faulty)
        })
        .count()
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_gradient_composition_faults_are_rejected() {
    let honest = |row: &GradientScenario, seed: &[f64], spec: &Spec| {
        let half = row.forward.half;

        composed(half, seed, &quotient(spec, half, row.division.rounding))
    };
    // The honest recomputation reproduces every gradient, including the nonfinite seeds' rows.
    assert_eq!(rejected(honest), 0);

    let truncating = rejected(|row, seed, spec| {
        let half = row.forward.half;
        let rounding = Rounding::General;
        let trunc: Vec<f64> = {
            let shapes = spec.shapes();
            let (a, b) = (
                spec.left.values(half, false),
                spec.right.values(half, false),
            );
            let mut out = Vec::new();
            for_each_broadcast(&shapes, |_, first, second| {
                out.push(super::super::super::decode(
                    rounding.element(half, a[first], b[second]),
                    half == "bf16",
                ));
            });
            out
        };

        composed(half, seed, &trunc)
    });
    let single_element = rejected(|row, seed, spec| {
        let half = row.forward.half;

        composed(half, seed, &quotient(spec, half, Rounding::SingleElement))
    });
    let missing_negation =
        rejected(|row, seed, spec| honest(row, seed, spec).iter().map(|value| -value).collect());
    let unrounded_product = rejected(|row, seed, spec| {
        let half = row.forward.half;

        seed.iter()
            .zip(&quotient(spec, half, row.division.rounding))
            .map(|(&seed, &quotient)| f64::from(-(seed as f32) * quotient as f32))
            .collect()
    });
    let dividend_slot = rejected(|_, seed, _| seed.to_vec());
    let counts = [
        truncating,
        single_element,
        missing_negation,
        unrounded_product,
        dividend_slot,
    ];
    println!("half remainder gradient faults rejected by rows: {counts:?}");

    assert!(counts.iter().all(|&count| count > 0), "{counts:?}");
}

#[test]
fn half_remainder_unbroadcast_order_is_observable() {
    // Summing the seed and the quotient separately and multiplying afterwards differs from the
    // per-position products of a broadcast divisor.
    let spec = Spec::of(
        "half_quotient_f16_gradient_order".to_string(),
        Operand::new("f16", &[3], &[7.0, -7.5, 0.5]),
        Operand::new("f16", &[1], &[3.0]),
    );
    let row = row(&spec).unwrap();
    let divisor = row.vjps[0].divisor.as_ref().unwrap();
    let seed = values("f16", &row.vjps[0].seed);
    let honest: f64 = composed("f16", &seed, &[2.0, -3.0, 0.0]).iter().sum();
    let swapped = -seed.iter().sum::<f64>() * (2.0 - 3.0 + 0.0);

    assert_eq!(number("f16", divisor.expected.bytes()), honest);
    assert_ne!(honest, swapped);
    assert_eq!(SIGNED_SEED[0], 1.5);
}

#[test]
fn half_remainder_cotangent_matcher_rejects_structure_and_value_faults() {
    let mut faults = 0;
    for row in gradient_scenarios() {
        for vjp in &row.vjps {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                let expected = &cotangent.expected;
                assert!(matches_cotangent(cotangent, cotangent.dtype, expected));

                let other = if cotangent.dtype == "f64" {
                    "f32"
                } else {
                    "f64"
                };
                assert!(!matches_cotangent(cotangent, other, expected));

                let mut shape = expected.shape().to_vec();
                shape.push(1);
                assert!(!matches_cotangent(
                    cotangent,
                    cotangent.dtype,
                    &EncodedTensor::new(shape, expected.bytes().to_vec())
                ));
                // An absent-slot stand-in: an empty tensor is never a match.
                assert!(!matches_cotangent(
                    cotangent,
                    cotangent.dtype,
                    &EncodedTensor::new(Vec::new(), Vec::new())
                ));
                faults += 3;
            }
        }
    }

    assert!(faults > 1000, "{faults}");
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_candidate_gradients_equal_the_independent_cotangents_for_every_same_half_row() {
    let (mut rows, mut observations) = (0, 0);
    for row in gradient_scenarios().iter().filter(|row| {
        row.fixture()
            .bases()
            .iter()
            .all(|base| base.dtype() == row.forward.half)
    }) {
        rows += 1;

        for tracked in (0..=3).filter(|tracked| tracked & !row.gradient_slots() == 0) {
            for populated in [false, true] {
                observations += observe(row, tracked, populated);
            }
        }
    }

    println!("half_remainder gradient candidate same-half rows={rows} observations={observations}");
    assert_eq!((rows, observations), SAME_HALF_GRADIENTS);
}

/// Same-half rows with plain operands and the seeded observations over every mask, seed and
/// accumulation state.
const SAME_HALF_GRADIENTS: (usize, usize) = (120, 1440);

/// Every other plain row (half with an integer, Bool-free integer, rank-zero or dimensioned wider
/// float, F16 with BF16): the candidate forward and each requested cotangent equal the
/// independent expectation, so a rank-zero wider divisor is read at its original value in the
/// divisor gradient and keeps its own dtype, and an integer operand carries none.
#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_candidate_gradients_equal_the_independent_cotangents_for_every_mixed_row() {
    let (mut rows, mut observations) = (0, 0);
    for row in gradient_scenarios().iter().filter(|row| {
        !row.fixture()
            .bases()
            .iter()
            .all(|base| base.dtype() == row.forward.half)
    }) {
        rows += 1;

        for tracked in (0..=3).filter(|tracked| tracked & !row.gradient_slots() == 0) {
            for populated in [false, true] {
                observations += observe(row, tracked, populated);
            }
        }
    }

    println!("half_remainder gradient candidate mixed rows={rows} observations={observations}");
    assert_eq!((rows, observations), MIXED_GRADIENTS);
}

/// Mixed rows with plain operands and the seeded observations over every mask, seed and
/// accumulation state.
const MIXED_GRADIENTS: (usize, usize) = (254, 1224);
