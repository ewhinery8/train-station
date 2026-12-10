//! The independent half `remainder` expectations: literal hand-derived cells, agreement with the
//! single-rounding F32 body over a grid of half values, fixture and operand-class accounting,
//! the native-conversion contrast, and fault sensitivity at every rounding barrier, the sign
//! correction, the zero sign, the zero and infinite divisors and the narrowing of a rank-zero
//! operand.

pub(super) mod extents;

use super::{Scenario, Step, element, matches, narrowed, scenarios, specs, wider_element, with};
use super::{decode, encode, operands, overflowing_quotient, result_with, scenario};

const HALVES: [&str; 2] = ["f16", "bf16"];

fn bits(row: &Scenario) -> Vec<u16> {
    let (pairs, _) = row.expected.bytes().as_chunks::<2>();

    pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
}

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

/// Half bits of `value` through the independent codec.
fn half_bits(half: &str, value: f64) -> u16 {
    encode(value, half == "bf16")
}

fn is_nan(half: &str, bits: u16) -> bool {
    decode(bits, half == "bf16").is_nan()
}

#[test]
fn half_remainder_literal_cells_follow_the_pinned_kernel() {
    for half in HALVES {
        let remainder = |dividend: f64, divisor: f64| element(half, dividend, divisor);
        // The result takes the divisor's sign: the correction adds the divisor to a nonzero
        // modulus of the other sign.
        assert_eq!(remainder(7.0, 3.0), half_bits(half, 1.0));
        assert_eq!(remainder(-7.0, 3.0), half_bits(half, 2.0));
        assert_eq!(remainder(7.0, -3.0), half_bits(half, -2.0));
        assert_eq!(remainder(-7.0, -3.0), half_bits(half, -1.0));
        assert_eq!(remainder(-0.5, 2.0), half_bits(half, 1.5));
        // An exact multiple keeps the dividend's zero sign and is never corrected.
        assert_eq!(remainder(-4.0, 2.0), 0x8000);
        assert_eq!(remainder(4.0, -2.0), 0);
        assert_eq!(remainder(0.0, -3.0), 0);
        assert_eq!(remainder(-0.0, 3.0), 0x8000);
        // A divisor of larger magnitude leaves the dividend, or corrects it across zero.
        assert_eq!(remainder(2.0, 5.0), half_bits(half, 2.0));
        assert_eq!(remainder(-2.0, 5.0), half_bits(half, 3.0));
        assert_eq!(remainder(1.0, f64::INFINITY), half_bits(half, 1.0));
        assert_eq!(
            remainder(-1.0, f64::INFINITY),
            half_bits(half, f64::INFINITY)
        );
        assert_eq!(
            remainder(1.0, f64::NEG_INFINITY),
            half_bits(half, f64::NEG_INFINITY)
        );
        // A zero divisor, an infinite dividend and a NaN operand are NaN.
        assert!(is_nan(half, remainder(5.0, 0.0)));
        assert!(is_nan(half, remainder(0.0, 0.0)));
        assert!(is_nan(half, remainder(f64::INFINITY, 2.0)));
        assert!(is_nan(half, remainder(f64::NAN, 2.0)));
        assert!(is_nan(half, remainder(2.0, f64::NAN)));
    }
}

#[test]
fn half_remainder_sum_rounds_once_where_the_correction_leaves_exactness() {
    // `-0.001 + 3` is not a half value: the corrected sum rounds, and the divisor 3 is the
    // nearest value for a tiny modulus.
    for half in HALVES {
        let tiny = narrowed(half, 0.001);
        let sum = element(half, -tiny, 3.0);

        assert_eq!(sum, half_bits(half, 3.0 - tiny));
        assert_eq!(
            element(half, -1.0e-5, 3.0),
            half_bits(half, 3.0 - narrowed(half, 1.0e-5))
        );
    }
    assert_eq!(element("bf16", -0.001, 3.0), half_bits("bf16", 3.0));
    assert_ne!(element("f16", -0.5, 3.0), half_bits("f16", 3.0));
}

/// The F32 single-rounding body (the k01 hypothesis S): `fmod` and the sign-corrected sum in F32,
/// one narrowing. Used only to check the independent model against it.
fn single_rounding(half: &str, dividend: f32, divisor: f32) -> u16 {
    let mut modulus = dividend % divisor;
    if modulus != 0.0 && ((divisor < 0.0) != (modulus < 0.0)) {
        modulus += divisor;
    }

    half_bits(half, f64::from(modulus))
}

/// Half values every `stride` codes, plus every special.
fn grid(half: &str, stride: usize) -> Vec<f64> {
    let brain = half == "bf16";
    let mut values: Vec<f64> = (0..=u16::MAX)
        .step_by(stride)
        .map(|code| decode(code, brain))
        .filter(|value| !value.is_nan())
        .collect();
    values.extend([
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0,
        -1.0,
    ]);

    values
}

#[test]
fn half_remainder_model_equals_the_single_rounding_f32_body_over_a_grid() {
    for half in HALVES {
        let values = grid(half, 97);
        let mut compared = 0;
        for &dividend in &values {
            for &divisor in &values {
                let model = element(half, dividend, divisor);
                let body = single_rounding(half, dividend as f32, divisor as f32);

                assert!(
                    model == body || (is_nan(half, model) && is_nan(half, body)),
                    "{half} {dividend:?} % {divisor:?}: {model:#06x} against {body:#06x}"
                );
                compared += 1;
            }
        }
        assert!(compared > 400_000, "{half} compared {compared}");
    }
}

#[test]
fn half_remainder_wider_results_round_the_sum_to_the_result_float() {
    assert_eq!(wider_element("f32", 7.0, -3.0), -2.0);
    assert_eq!(wider_element("f64", -7.0, 3.0), 2.0);
    assert!(wider_element("f32", 1.0, 0.0).is_nan());
    assert_eq!(wider_element("f32", -1.0, f64::INFINITY), f64::INFINITY);
    // The sum is not an F32 value for a tiny modulus, and rounds to the divisor there.
    let tiny = f64::from(f32::MIN_POSITIVE);
    assert_eq!(wider_element("f32", -tiny, 3.0), 3.0);
    assert_eq!(wider_element("f64", -tiny, 3.0), 3.0 - tiny);
    // An F32 operand narrower in value than F64 keeps the F32 rounding of a half-width gap.
    assert_eq!(
        wider_element("f32", -0.1f32 as f64, 3.0),
        f64::from((3.0 - 0.1f32 as f64) as f32)
    );
}

#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_fixture_accounting_and_classes() {
    let rows = scenarios();
    let names: std::collections::BTreeSet<_> = rows.iter().map(|row| &row.name).collect();
    let wide_integers = rows.iter().filter(|row| row.native.is_none()).count();
    let wide_quotient = rows.iter().filter(|row| row.wide_quotient).count();

    println!(
        "half_remainder fixtures={} independent_only={wide_integers} wide_quotient={wide_quotient}",
        rows.len()
    );
    assert_eq!(names.len(), rows.len(), "fixture names are unique");
    assert_eq!(specs().len(), rows.len());
    assert!(wide_integers > 0, "I128/U128 rows are independent-only");

    // Only BF16 has a finite pair whose F32 quotient overflows.
    assert!(wide_quotient > 0);
    assert!(
        rows.iter()
            .filter(|row| row.wide_quotient)
            .all(|row| row.half == "bf16")
    );

    for half in HALVES {
        assert!(rows.iter().any(|row| row.half == half));
    }
    for row in &rows {
        assert_eq!(bits(row).len() * 2, row.expected.bytes().len());
    }
}

/// The dtype of operand `slot` of a fixture, and whether it is rank zero.
fn operand_class(row: &Scenario, slot: usize) -> (&str, bool) {
    let tensor = &row.fixture.tensors()[slot];
    let base = row
        .fixture
        .bases()
        .iter()
        .find(|base| base.id() == tensor.base_id())
        .unwrap();

    (base.dtype(), tensor.shape().is_empty())
}

#[test]
fn half_remainder_covers_every_operand_class_layout_and_value_risk() {
    let rows = scenarios();
    let classes: std::collections::BTreeSet<_> = rows
        .iter()
        .map(|row| (operand_class(row, 0), operand_class(row, 1)))
        .collect();
    let has = |left: (&str, bool), right: (&str, bool)| classes.contains(&(left, right));

    for half in HALVES {
        // Same-half pairs of both ranks, and a half with an integer or Bool in both orders.
        assert!(has((half, false), (half, false)));
        for integer in ["bool", "i32", "u8", "i64"] {
            assert!(
                classes.iter().any(|(left, right)| {
                    (left.0 == half && right.0 == integer) || (left.0 == integer && right.0 == half)
                }),
                "{half} with {integer}"
            );
        }

        // A rank-zero wider float beside a dimensioned half, in both orders.
        for wider in ["f32", "f64"] {
            assert!(
                has((half, false), (wider, true)),
                "{half} beside rank-zero {wider}"
            );
            assert!(
                has((wider, true), (half, false)),
                "rank-zero {wider} beside {half}"
            );
        }
    }

    // Offset, transposed and broadcast layouts are fixtures, and the high-magnitude rows reach the
    // corrected sum with both signs.
    assert!(
        rows.iter()
            .any(|row| row.name.contains("_layout_") && row.name.contains("Slice"))
    );
    assert!(
        rows.iter()
            .any(|row| row.name.contains("_layout_") && row.name.contains("Transpose"))
    );
    assert!(
        rows.iter()
            .any(|row| row.name.contains("correction_general"))
    );
    for half in HALVES {
        let row = named(&rows, &format!("half_remainder_{half}_correction_general"));
        let results: Vec<_> = bits(row)
            .iter()
            .map(|&bits| decode(bits, half == "bf16"))
            .collect();

        assert!(results.iter().any(|value| *value > 0.0));
        assert!(results.iter().any(|value| *value < 0.0));
        assert!(results.contains(&0.0));
    }
}

#[test]
fn half_remainder_native_conversion_differs_only_on_integer_detours() {
    let rows = scenarios();
    let mut differing = 0;
    for row in rows.iter().filter(|row| row.native.is_some()) {
        let native = row.native.as_ref().unwrap();
        if matches(&row.expected, row.half, row.half, native) {
            continue;
        }
        differing += 1;
        let integer = |slot| {
            !operand_class(row, slot).0.starts_with(['f', 'b'])
                || operand_class(row, slot).0 == "bool"
        };
        assert!(
            integer(0) || integer(1),
            "{} differs without an integer operand",
            row.name
        );
    }

    assert!(
        differing > 0,
        "the native F32 detour changes some integer cells"
    );
}

#[test]
fn half_remainder_narrows_a_rank_zero_wider_operand_before_the_remainder() {
    let rows = scenarios();
    for half in HALVES {
        let row = named(
            &rows,
            &format!("half_remainder_{half}_correction_scalar_f32_0"),
        );
        let spec = specs()
            .into_iter()
            .find(|spec| {
                spec.name
                    .ends_with(&format!("{half}_correction_scalar_f32_0"))
            })
            .unwrap();
        // The original F32 divisor, not narrowed: the fault the iterator's conversion forbids.
        let original = [
            spec.left.values(half, false),
            spec.right.values("f32", false),
        ];
        let unnarrowed = result_with(&spec, &original, |dividend, divisor| {
            element(half, dividend, divisor)
        });

        assert!(!matches(&row.expected, half, half, &unnarrowed), "{half}");
    }
}

/// Rows whose result differs from `expected` when every element is recomputed by `rule`.
fn rejected(rule: impl Fn(&str, f64, f64) -> u16) -> usize {
    specs()
        .iter()
        .filter(|spec| {
            let half = spec.half();
            let faulty = result_with(spec, &operands(spec, false), |dividend, divisor| {
                rule(half, dividend, divisor)
            });

            !matches(&scenario(spec).expected, half, half, &faulty)
        })
        .count()
}

/// Truncation toward zero to the half instead of round-to-nearest.
fn truncated(half: &str, value: f64) -> f64 {
    let rounded = narrowed(half, value);
    if rounded.abs() <= value.abs() || !value.is_finite() {
        return rounded;
    }

    let brain = half == "bf16";
    let code = encode(value, brain);

    decode(code - 1, brain)
}

#[test]
fn half_remainder_oracle_faults_are_rejected() {
    let faults: [(&str, usize); 10] = [
        (
            "sum truncated instead of rounded to nearest",
            rejected(|half, dividend, divisor| {
                with(half, (dividend, divisor), |step, value| match step {
                    Step::Sum => truncated(half, value),
                    Step::Modulus => narrowed(half, value),
                })
            }),
        ),
        (
            "sum left unrounded for a coarser half than the result",
            rejected(|half, dividend, divisor| {
                with(half, (dividend, divisor), |step, value| match step {
                    Step::Sum => narrowed(if half == "f16" { "bf16" } else { "f16" }, value),
                    Step::Modulus => narrowed(half, value),
                })
            }),
        ),
        (
            "modulus loses its last mantissa bit",
            rejected(|half, dividend, divisor| {
                with(half, (dividend, divisor), |step, value| match step {
                    Step::Modulus => {
                        let brain = half == "bf16";
                        decode(encode(value, brain) & !1, brain)
                    }
                    Step::Sum => narrowed(half, value),
                })
            }),
        ),
        (
            "no sign correction (plain fmod)",
            rejected(|half, dividend, divisor| half_bits(half, dividend % divisor)),
        ),
        (
            "correction applied for every negative divisor",
            rejected(|half, dividend, divisor| {
                let modulus = dividend % divisor;
                let corrected = if modulus != 0.0 && divisor < 0.0 {
                    modulus + divisor
                } else {
                    modulus
                };

                half_bits(half, corrected)
            }),
        ),
        (
            "exact multiple corrected as well",
            rejected(|half, dividend, divisor| {
                let modulus = dividend % divisor;
                let corrected = if (divisor < 0.0) != (modulus.is_sign_negative()) {
                    modulus + divisor
                } else {
                    modulus
                };

                half_bits(half, corrected)
            }),
        ),
        (
            "zero result forced positive",
            rejected(|half, dividend, divisor| {
                let bits = element(half, dividend, divisor);

                bits & 0x7fff
            }),
        ),
        (
            "zero divisor leaves the dividend",
            rejected(|half, dividend, divisor| {
                if divisor == 0.0 {
                    half_bits(half, dividend)
                } else {
                    element(half, dividend, divisor)
                }
            }),
        ),
        (
            "infinite divisor reads as an exact multiple",
            rejected(|half, dividend, divisor| {
                if divisor.is_infinite() {
                    0
                } else {
                    element(half, dividend, divisor)
                }
            }),
        ),
        (
            "NaN results lose their NaN",
            rejected(|half, dividend, divisor| {
                let bits = element(half, dividend, divisor);
                if is_nan(half, bits) {
                    half_bits(half, 0.0)
                } else {
                    bits
                }
            }),
        ),
    ];

    for (fault, count) in faults {
        assert!(count > 0, "{fault} is not rejected by any row");
    }
}

#[test]
fn half_remainder_flags_the_bf16_quotient_overflow_exception() {
    assert!(overflowing_quotient(3.0e38, 1.0e-30));
    assert!(!overflowing_quotient(65504.0, 1.0e-3));
    assert!(!overflowing_quotient(3.0e38, 0.0));
    assert!(!overflowing_quotient(f64::INFINITY, 2.0));
    // The independent value is defined there: fmod of two finite halves.
    assert!(!is_nan("bf16", element("bf16", 3.0e38, 1.0e-30)));
}
