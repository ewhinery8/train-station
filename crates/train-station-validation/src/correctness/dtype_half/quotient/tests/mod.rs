//! The independent expectations are internally consistent, reject their faults and match the
//! `div_trunc` capability: the half result for a common-half pair (formerly refused) and the
//! unchanged F32 promotion for an integer/Bool-half pair of one rank.

#![allow(clippy::print_stdout)]

pub(super) mod gradient;

use super::{
    Incumbent, Rounding, Scenario, contrast_dividends, matches, matches_float32, scenarios,
};
use super::{decode, encode};
use crate::correctness::oracle::for_each_broadcast;
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn words(bytes: &[u8]) -> Vec<u16> {
    let (pairs, _) = bytes.as_chunks::<2>();

    pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
}

fn bits(row: &Scenario) -> Vec<u16> {
    words(row.expected.bytes())
}

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

/// The half values of one operand base, repeated as the fixture builder cycles them.
fn base_values(row: &Scenario, slot: usize) -> Vec<f64> {
    let brain = row.half == "bf16";

    words(row.fixture.bases()[slot].bytes())
        .into_iter()
        .map(|bits| decode(bits, brain))
        .collect()
}

/// The expected tensor of `row` recomputed with `element` instead of the independent rule.
fn recomputed(row: &Scenario, element: impl Fn(Rounding, bool, f64, f64) -> u16) -> EncodedTensor {
    let shapes = [
        row.fixture.tensors()[0].shape().to_vec(),
        row.fixture.tensors()[1].shape().to_vec(),
    ];
    let (dividends, divisors) = (base_values(row, 0), base_values(row, 1));
    let brain = row.half == "bf16";
    let mut bytes = Vec::new();

    for_each_broadcast(&shapes, |_, first, second| {
        let (a, b) = (
            dividends[first % dividends.len()],
            divisors[second % divisors.len()],
        );
        bytes.extend(element(row.rounding, brain, a, b).to_le_bytes());
    });

    EncodedTensor::new(row.expected.shape().to_vec(), bytes)
}

/// Rows whose operands are both stored contiguously as the row's half.
fn recomputable(row: &Scenario) -> bool {
    let both_half = row
        .fixture
        .bases()
        .iter()
        .all(|base| base.dtype() == row.half);

    both_half
        && [
            "contrast_",
            "ieee_tail",
            "zero_vector",
            "zero_positive",
            "zero_negative",
        ]
        .iter()
        .any(|group| row.name.contains(group))
}

#[test]
fn half_quotient_fixture_matrix_and_classes() {
    let rows = scenarios();
    let integer_cells = rows
        .iter()
        .filter(|row| {
            [
                "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
            ]
            .iter()
            .any(|integer| {
                row.name
                    .starts_with(&format!("half_quotient_{integer}_{}_z", row.half))
            })
        })
        .count();
    let general = rows
        .iter()
        .filter(|row| row.rounding == Rounding::General)
        .count();
    let wide = rows.iter().filter(|row| row.native.is_none()).count();
    let views = rows
        .iter()
        .filter(|row| row.native.is_none() && row.name.ends_with("_single_expand"))
        .count();

    // 36 I128/U128 fixtures and the six zero-stride divisor views the harness materializes.
    assert_eq!((wide, views), (42, 6));
    let names: std::collections::BTreeSet<_> = rows.iter().map(|row| &row.name).collect();
    assert_eq!(names.len(), rows.len(), "unique fixture names");
    assert_eq!(integer_cells, 176);
    assert!(rows.iter().all(|row| matches!(row.half, "f16" | "bf16")));
    println!(
        "half_quotient fixtures={} integer_cells={integer_cells} general={general} single={} independent_only={wide}",
        rows.len(),
        rows.len() - general
    );
    assert_eq!(rows.len(), EXPECTED_FIXTURES);
}

const EXPECTED_FIXTURES: usize = 358;

#[test]
fn half_quotient_classes_follow_the_divisor_layout() {
    let rows = scenarios();

    for half in ["f16", "bf16"] {
        for (suffix, rounding) in [
            ("general", Rounding::General),
            ("single_rank0", Rounding::SingleElement),
            ("single_one", Rounding::SingleElement),
            ("single_expand", Rounding::SingleElement),
        ] {
            for divisor in [0.7, 3.0, 5.5] {
                let label = format!("{divisor}").replace('.', "p");
                let name = format!("half_quotient_{half}_contrast_{label}_{suffix}");
                assert_eq!(named(&rows, &name).rounding, rounding, "{name}");
            }
        }

        for (name, rounding) in [
            ("ieee_tail1", Rounding::SingleElement),
            ("ieee_tail7", Rounding::General),
            ("broadcast_one_by_one", Rounding::SingleElement),
            ("broadcast_one", Rounding::SingleElement),
            ("broadcast_one_dividend", Rounding::General),
            ("broadcast_[2, 3]", Rounding::General),
            ("zero_positive", Rounding::SingleElement),
            ("zero_vector", Rounding::General),
            ("zero_u8_scalar", Rounding::SingleElement),
            ("zero_u8_vector", Rounding::General),
            // A row-expanded divisor keeps a nonzero stride along the row: not single-element.
            ("layout_divisor_Expand { shape: [2, 3] }", Rounding::General),
            (
                "layout_divisor_Transpose { dim0: 0, dim1: 1 }",
                Rounding::General,
            ),
            (
                "layout_dividend_Expand { shape: [2, 3] }",
                Rounding::General,
            ),
        ] {
            let name = format!("half_quotient_{half}_{name}");
            assert_eq!(named(&rows, &name).rounding, rounding, "{name}");
        }
    }
}

#[test]
fn half_quotient_classes_differ_exactly_where_half_rounding_crosses_an_integer() {
    let rows = scenarios();
    let mut differing = 0;

    for half in ["f16", "bf16"] {
        for divisor in [0.7, 3.0, 5.5] {
            let dividends = contrast_dividends(half, divisor);
            assert!(
                dividends.len() >= 8,
                "{half} {divisor}: {}",
                dividends.len()
            );

            let label = format!("{divisor}").replace('.', "p");
            let prefix = format!("half_quotient_{half}_contrast_{label}");
            let general = named(&rows, &format!("{prefix}_general"));

            for single in ["single_rank0", "single_one", "single_expand"] {
                let other = named(&rows, &format!("{prefix}_{single}"));
                assert_eq!(general.expected.shape(), other.expected.shape());

                // Every selected dividend is one where the two classes disagree.
                let lanes = bits(general)
                    .iter()
                    .zip(bits(other))
                    .filter(|(left, right)| left != &right)
                    .count();
                assert_eq!(lanes, dividends.len(), "{prefix} {single}");
                differing += lanes;
            }
        }
    }

    assert!(differing > 0);
}

#[test]
fn half_quotient_literal_zero_divisor_infinity_bits() {
    let rows = scenarios();

    for (half, positive, negative) in [("f16", 0x7c00u16, 0xfc00u16), ("bf16", 0x7f80, 0xff80)] {
        let row = named(&rows, &format!("half_quotient_{half}_zero_positive"));
        let literal = bits(row);

        // -2, -1, -0, 0, 1, 2, NaN, inf, -inf over +0.
        assert_eq!(literal[0], negative);
        assert_eq!(literal[1], negative);
        assert_eq!(literal[4], positive);
        assert_eq!(literal[5], positive);
        assert_eq!(literal[7], positive);
        assert_eq!(literal[8], negative);

        for nan in [2, 3, 6] {
            assert!(
                decode(literal[nan], half == "bf16").is_nan(),
                "{half} {nan}"
            );
        }

        let row = named(&rows, &format!("half_quotient_{half}_zero_negative"));
        let literal = bits(row);
        assert_eq!([literal[0], literal[4]], [positive, negative]);
    }
}

#[test]
fn half_quotient_capability_returns_the_half_for_every_pair_including_the_switched_ones() {
    let (mut promoted, mut halves) = (0, 0);

    for row in scenarios() {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();
        let result = inputs[0].div_trunc(&inputs[1]);

        match (&row.incumbent, result) {
            // The pre-switch pair promoted to F32; the switched core returns the half the native
            // conversion computes (the independent result where the native ABI cannot carry the
            // operands), also for the common-half pair the incumbent refused.
            (incumbent @ (Incumbent::Float32(_) | Incumbent::Refused), Ok(result)) => {
                let actual = EncodedTensor::new(
                    result.shape().iter().map(|&dim| dim as u64).collect(),
                    encode_tensor_bytes(&result).unwrap(),
                );

                // One rounding of each integer, the independent result; the native F32-staged
                // conversion differs on the exact-midpoint cells.
                assert!(
                    matches(&row.expected, row.half, result.dtype().name(), &actual),
                    "{}",
                    row.name
                );

                if let Incumbent::Float32(pin) = incumbent {
                    assert!(
                        !matches_float32(pin, result.dtype().name(), &actual),
                        "{} still F32",
                        row.name
                    );
                    promoted += 1;
                } else {
                    halves += 1;
                }
            }
            (pin, result) => panic!(
                "{}: pin {pin:?} but capability {:?}",
                row.name,
                result.map(|output| output.dtype().name().to_string())
            ),
        }

        for (input, bytes) in inputs.iter().zip(before) {
            assert_eq!(encode_tensor_bytes(input).unwrap(), bytes, "{}", row.name);
        }
    }

    println!("half_quotient capability: switched_from_f32={promoted} half={halves}");
    assert_eq!((promoted, halves), EXPECTED_CAPABILITY);
}

/// Cells switched from the F32 promotion and half-result cells (formerly refused).
const EXPECTED_CAPABILITY: (usize, usize) = (154, 204);

#[test]
fn half_quotient_checker_rejects_structure_and_value_faults() {
    let mut faults = 0;

    for row in scenarios() {
        let (expected, half) = (&row.expected, row.half);
        assert!(matches(expected, half, half, expected));
        assert!(!matches(expected, half, "f32", expected));
        assert!(!matches(
            expected,
            half,
            if half == "f16" { "bf16" } else { "f16" },
            expected
        ));

        let mut shape = expected.shape().to_vec();
        shape.push(1);
        assert!(!matches(
            expected,
            half,
            half,
            &EncodedTensor::new(shape, expected.bytes().to_vec())
        ));
        faults += 3;

        if expected.bytes().is_empty() {
            continue;
        }

        // Flip the sign of the first non-NaN element: a NaN payload change is no fault.
        let brain = half == "bf16";
        let Some(index) = (0..expected.bytes().len() / 2).find(|&index| {
            let pair = &expected.bytes()[index * 2..index * 2 + 2];
            !decode(u16::from_le_bytes([pair[0], pair[1]]), brain).is_nan()
        }) else {
            continue;
        };

        let mut flipped = expected.bytes().to_vec();
        flipped[index * 2 + 1] ^= 0x80;
        assert!(!matches(
            expected,
            half,
            half,
            &EncodedTensor::new(expected.shape().to_vec(), flipped)
        ));
        faults += 1;
    }

    println!("half_quotient checker rejected faults={faults}");
}

fn rejected(faulty: impl Fn(Rounding, bool, f64, f64) -> u16) -> usize {
    scenarios()
        .iter()
        .filter(|row| recomputable(row))
        .filter(|row| !matches(&row.expected, row.half, row.half, &recomputed(row, &faulty)))
        .count()
}

#[test]
fn half_quotient_oracle_faults_are_rejected() {
    let element = |rounding: Rounding, brain: bool, a: f64, b: f64| {
        rounding.element(if brain { "bf16" } else { "f16" }, a, b)
    };

    // The unfaulted recomputation reproduces every checked fixture.
    assert_eq!(rejected(element), 0);

    let name = |brain: bool| if brain { "bf16" } else { "f16" };
    let swapped = |rounding: Rounding, brain: bool, a: f64, b: f64| {
        let other = match rounding {
            Rounding::General => Rounding::SingleElement,
            Rounding::SingleElement => Rounding::General,
        };
        other.element(name(brain), a, b)
    };
    let always_rounded =
        |_, brain: bool, a: f64, b: f64| Rounding::General.element(name(brain), a, b);
    let always_truncated_first =
        |_, brain: bool, a: f64, b: f64| Rounding::SingleElement.element(name(brain), a, b);
    let unsigned_zero = |rounding: Rounding, brain: bool, a: f64, b: f64| {
        let bits = element(rounding, brain, a, b);
        if decode(bits, brain) == 0.0 { 0 } else { bits }
    };
    let flushed_nan = |rounding: Rounding, brain: bool, a: f64, b: f64| {
        let bits = element(rounding, brain, a, b);
        if decode(bits, brain).is_nan() {
            0
        } else {
            bits
        }
    };
    let negated_infinity = |rounding: Rounding, brain: bool, a: f64, b: f64| {
        let bits = element(rounding, brain, a, b);
        if decode(bits, brain).is_infinite() {
            bits ^ 0x8000
        } else {
            bits
        }
    };
    let infinite_nan = |rounding: Rounding, brain: bool, a: f64, b: f64| {
        let bits = element(rounding, brain, a, b);
        if decode(bits, brain).is_nan() {
            if brain { 0x7f80 } else { 0x7c00 }
        } else {
            bits
        }
    };

    let counts = [
        rejected(swapped),
        rejected(always_rounded),
        rejected(always_truncated_first),
        rejected(unsigned_zero),
        rejected(flushed_nan),
        rejected(negated_infinity),
        rejected(infinite_nan),
    ];

    println!("half_quotient oracle faults rejected by fixtures: {counts:?}");
    assert!(counts.iter().all(|&count| count > 0), "{counts:?}");
    // Both single-class and general-class rows detect a wrong class choice.
    assert!(counts[1] > 0 && counts[2] > 0);
}

#[test]
fn half_quotient_midpoint_conversion_is_not_the_native_conversion_and_ties_to_even() {
    let rows = scenarios();
    let mut disagreements = 0;

    for row in rows
        .iter()
        .filter(|row| row.name.ends_with("exact_integer_midpoint"))
    {
        if let Some(native) = &row.native {
            disagreements += usize::from(native.bytes() != row.expected.bytes());
        }

        // Dividing by one returns the converted value, rounded to nearest even at the midpoint.
        let brain = row.half == "bf16";
        let element = bits(row)[1];
        let nudged = encode(decode(element, brain), brain);
        assert_eq!(element, nudged, "{}", row.name);
        assert_eq!(element & 1, 0, "{} ties to even", row.name);
    }

    assert!(
        disagreements > 0,
        "a wide integer detours through F32 natively"
    );
}
