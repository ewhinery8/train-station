//! The independent floor `remainder` expectations are internally consistent, state the ATen
//! results for hand-checked cells, reject their faults, and pin the incumbent: no floor operation
//! exists and `%` still truncates.

use std::path::{Path, PathBuf};

use super::{
    Ieee, Operand, Scenario, Spec, elementwise, floor_quotient, floor_remainder, matches,
    matches_cotangent, number, scenario, scenarios, specs,
};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

fn values(dtype: &str, tensor: &EncodedTensor) -> Vec<f64> {
    let width = if dtype == "f32" { 4 } else { 8 };

    tensor
        .bytes()
        .chunks_exact(width)
        .map(|bytes| number(dtype, bytes))
        .collect()
}

fn literal(dtype: &'static str, dividends: &[f64], divisors: &[f64]) -> Scenario {
    scenario(&Spec::of(
        "floor_remainder_literal".into(),
        Operand::new(dtype, &[dividends.len()], dividends),
        Operand::new(dtype, &[divisors.len()], divisors),
    ))
}

/// Whether two results are the same bit for bit, with any NaN equal to any NaN.
fn same(want: &[f64], got: &[f64]) -> bool {
    want.len() == got.len()
        && want
            .iter()
            .zip(got)
            .all(|(want, got)| want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan()))
}

#[test]
#[allow(clippy::print_stdout)]
fn floor_remainder_fixture_matrix() {
    let rows = scenarios();
    let names: std::collections::BTreeSet<_> = rows.iter().map(|row| &row.name).collect();
    let wide_quotient = rows.iter().filter(|row| row.wide_quotient).count();
    let views = rows.iter().filter(|row| row.vjps.is_empty()).count();
    let vjps: usize = rows.iter().map(|row| row.vjps.len()).sum();
    let f64_rows = rows.iter().filter(|row| row.dtype == "f64").count();
    println!(
        "floor_remainder fixtures={} f64={f64_rows} wide_quotient={wide_quotient} view_rows={views} seeds={vjps}",
        rows.len()
    );

    assert_eq!(names.len(), rows.len(), "unique fixture names");
    assert!(
        names
            .iter()
            .all(|name| name.starts_with("floor_remainder_"))
    );
    assert_eq!(rows.len(), EXPECTED_FIXTURES);
    assert_eq!(f64_rows, EXPECTED_F64);
    assert_eq!(wide_quotient, EXPECTED_WIDE);
    assert_eq!(views, EXPECTED_VIEWS);
    assert_eq!(vjps, (rows.len() - views) * 2);
}

/// 41 fixtures per dtype (sign 5, IEEE tails 11, extreme 7, zero divisors 3, broadcast 9, layouts
/// 6), eight mixed-width pairs, of which six have an F64 result, and the ten extent fixtures:
/// rank nine, overflow, underflow and classes per dtype, and two empty F32 results.
const EXPECTED_FIXTURES: usize = 100;
const EXPECTED_F64: usize = 51;

/// The `extreme` rows (seven counts per dtype) and the two extent overflow rows are the only ones
/// with an overflowing quotient.
const EXPECTED_WIDE: usize = 16;

/// Fixtures with a view operand: their storage-shaped gradients belong to the view family, so
/// they keep forward expectations only (slice, transpose and expand of either operand, per dtype).
const EXPECTED_VIEWS: usize = 12;

#[test]
fn floor_remainder_keeps_the_divisor_sign_for_every_sign_combination() {
    for dtype in ["f32", "f64"] {
        let rows = scenarios();
        let row = named(&rows, &format!("floor_remainder_{dtype}_signs"));
        let actual = values(dtype, &row.expected);
        let truncating = values(dtype, &row.truncating);

        // (7.5, 3), (-7.5, 3), (7.5, -3), (-7.5, -3), then (0.5, 3) and so on.
        assert_eq!(
            actual,
            [1.5, 1.5, -1.5, -1.5, 0.5, 2.5, -2.5, -0.5, 0.25, 0.25]
        );
        assert_eq!(
            truncating,
            [1.5, -1.5, 1.5, -1.5, 0.5, -0.5, 0.5, -0.5, 0.25, -0.25]
        );
    }
}

#[test]
fn floor_remainder_exact_multiples_keep_the_dividends_zero_sign() {
    for dtype in ["f32", "f64"] {
        let row = literal(
            dtype,
            &[6.0, -6.0, 6.0, -6.0, 0.0, -0.0],
            &[3.0, 3.0, -3.0, -3.0, 5.0, -5.0],
        );

        // fmod keeps the dividend's sign; the correction runs only for a nonzero modulus.
        let want = [0.0, -0.0, 0.0, -0.0, 0.0, -0.0];
        assert!(same(&want, &values(dtype, &row.expected)), "{dtype}");
    }
}

#[test]
fn floor_remainder_rounds_onto_the_divisor_and_special_values_follow_aten() {
    for dtype in ["f32", "f64"] {
        let tiny = if dtype == "f32" {
            f64::from(f32::from_bits(1))
        } else {
            f64::from_bits(1)
        };
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        let row = literal(
            dtype,
            &[
                -1.0e-30, -tiny, 1.0e-30, 1.0, -1.0, 1.0, -1.0, 3.0, inf, nan, 2.0, -0.0,
            ],
            &[
                1.0, 3.0, -1.0, inf, inf, -inf, -inf, 0.0, 3.0, 2.0, nan, -inf,
            ],
        );

        // The addition of the divisor rounds a tiny modulus onto it (the result equals the
        // divisor); a finite dividend over the infinite divisor of the other sign is that
        // infinity; a zero divisor, an infinite dividend and a NaN give NaN.
        let want = [
            1.0, 3.0, -1.0, 1.0, inf, -inf, -1.0, nan, nan, nan, nan, -0.0,
        ];
        let got = values(dtype, &row.expected);
        assert!(same(&want, &got), "{dtype}: {got:?}");
    }
}

#[test]
fn floor_remainder_is_not_the_reconstruction_of_a_rounded_quotient() {
    // 6 / 0.3f32 rounds to exactly 20 and 0.3f32 * 20 rounds to exactly 6, so
    // `a - b * floor(a / b)` is zero where the true remainder is almost the divisor.
    let quotient = 6.0f32 / 0.3f32;
    assert_eq!(quotient, 20.0);
    assert_eq!(6.0f32 - 0.3f32 * quotient.floor(), 0.0);

    let row = literal("f32", &[6.0], &[0.3]);
    let actual = values("f32", &row.expected)[0];
    assert!((0.29..f64::from(0.3f32)).contains(&actual), "{actual}");
    assert_eq!(actual, f64::from(6.0f32 % 0.3f32));
}

#[test]
fn floor_remainder_zero_divisors_are_nan_not_execution_errors() {
    let rows = scenarios();
    for dtype in ["f32", "f64"] {
        for kind in ["vector", "positive", "negative"] {
            let row = named(&rows, &format!("floor_remainder_{dtype}_zero_{kind}"));
            let actual = values(dtype, &row.expected);

            assert_eq!(actual.len(), 9);
            assert!(actual.iter().all(|value| value.is_nan()), "{dtype} {kind}");
        }
    }
}

#[test]
fn floor_remainder_converts_to_the_common_dtype_before_the_kernel() {
    let rows = scenarios();
    let mixed = |first: &str, second: &str, first_zero: bool, second_zero: bool| {
        named(
            &rows,
            &format!("floor_remainder_mixed_{first}_{second}_z{first_zero}_z{second_zero}"),
        )
    };

    // The dimensioned operand wins inside the category; two dimensioned operands give F64.
    assert_eq!(mixed("f32", "f64", false, false).dtype, "f64");
    assert_eq!(mixed("f64", "f32", false, false).dtype, "f64");
    assert_eq!(mixed("f32", "f64", false, true).dtype, "f32");
    assert_eq!(mixed("f64", "f32", true, false).dtype, "f32");
    assert_eq!(mixed("f64", "f32", false, true).dtype, "f64");
    assert_eq!(mixed("f32", "f64", true, true).dtype, "f64");

    // A rank-zero F64 divisor is rounded to F32 and the kernel has no single-element path:
    // 5.5 % f32(0.3), not 5.5 % 0.3.
    let row = mixed("f32", "f64", false, true);
    let divisor = f64::from(0.3f32);
    let want = floor_remainder(5.5f32, divisor as f32);
    assert_eq!(values("f32", &row.expected)[0], f64::from(want));
    assert_ne!(f64::from(want), 5.5 % 0.3);
}

#[test]
fn floor_remainder_signed_quotient_zero_and_infinite_divisors() {
    let zero = |dividend: f32, divisor: f32| floor_quotient(dividend, divisor);

    assert_eq!(zero(0.5, 3.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(zero(-0.0, 3.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(zero(0.0, -3.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(zero(-0.5, 3.0), -1.0);
    assert_eq!(zero(1.0, f32::INFINITY).to_bits(), 0.0f32.to_bits());
    assert_eq!(zero(-1.0, f32::INFINITY), -1.0);
    assert_eq!(zero(7.5, -3.0), -3.0);
    assert_eq!(zero(-7.5, -3.0), 2.0);
    assert!(zero(1.0, 0.0).is_infinite());
    assert!(zero(0.0, 0.0).is_nan());
    // The c10 sequence floors the rounded quotient with its 0.5 adjustment; a plain
    // `floor(a / b)` gives 20 where the sequence gives 19 for 6 / 0.3f32.
    assert_eq!(zero(6.0, 0.3), 19.0);
    assert_eq!((6.0f32 / 0.3f32).floor(), 20.0);
}

#[test]
fn floor_remainder_vjp_literals_use_the_floor_quotient() {
    let rows = scenarios();
    for dtype in ["f32", "f64"] {
        let row = named(&rows, &format!("floor_remainder_{dtype}_signs"));
        let signed = &row.vjps[0];
        let dividend = signed.dividend.as_ref().unwrap();
        let divisor = signed.divisor.as_ref().unwrap();

        // `self: grad`; `other: -grad * floor(self / other)` with seeds 1.5, -2, 0.5, -0.25, 3, -1.
        assert_eq!(signed.seed_name, "signed");
        assert_eq!(
            values(dtype, &dividend.expected)[..4],
            [1.5, -2.0, 0.5, -0.25]
        );
        // The quotients 2, -3, -3, 2, +0, -1, -1, +0, 200 and -201 give a negative zero where the
        // quotient is zero and the seed is positive.
        let want = [-3.0, -6.0, 1.5, 0.5, -0.0, -1.0, 0.75, -0.0, 400.0, 100.5];
        assert!(same(&want, &values(dtype, &divisor.expected)), "{dtype}");
    }
}

#[test]
fn floor_remainder_broadcast_divisor_sums_and_keeps_its_dtype() {
    let rows = scenarios();
    let row = named(&rows, "floor_remainder_f32_divisor_rank_zero");
    let divisor = row.vjps[0].divisor.as_ref().unwrap();

    // floor([7, -7, 5.5, -5.5, 3, -3] / 2) = [3, -4, 2, -3, 1, -2] against the cycled seed.
    assert_eq!(divisor.dtype, "f32");
    assert!(divisor.expected.shape().is_empty());
    assert_eq!(values("f32", &divisor.expected), [-19.25]);

    let mixed = named(&rows, "floor_remainder_mixed_f32_f64_zfalse_zfalse");
    let vjp = &mixed.vjps[0];
    assert_eq!(mixed.dtype, "f64");
    assert_eq!(vjp.dividend.as_ref().unwrap().dtype, "f32");
    assert_eq!(vjp.divisor.as_ref().unwrap().dtype, "f64");
}

/// The path of the core source tree.
fn core_source() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../train-station/src")
}

fn mentions(directory: &Path, needle: &str) -> bool {
    std::fs::read_dir(directory).unwrap().any(|entry| {
        let path = entry.unwrap().path();
        if path.is_dir() {
            mentions(&path, needle)
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            std::fs::read_to_string(&path).unwrap().contains(needle)
        } else {
            false
        }
    })
}

/// The core capability (d02c): `%` and `remainder` are the floor operation on every fixture, and
/// the core owns the operation and its method.
#[test]
#[allow(clippy::print_stdout)]
fn floor_remainder_percent_and_the_method_equal_the_independent_rule_on_every_row() {
    let mut checked = 0;
    for row in scenarios() {
        let inputs = row.fixture.import().unwrap();
        let encode = |result: &train_station::Tensor| {
            EncodedTensor::new(
                result.shape().iter().map(|&dim| dim as u64).collect(),
                encode_tensor_bytes(result).unwrap(),
            )
        };
        let by_operator = encode(&(&inputs[0] % &inputs[1]));
        let by_method = encode(&inputs[0].remainder(&inputs[1]).unwrap());

        assert!(
            matches(&row.expected, (row.dtype, row.dtype), &by_operator),
            "{}",
            row.name
        );
        assert_eq!(by_operator.bytes(), by_method.bytes(), "{}", row.name);

        // The truncating `fmod` stays the incumbent control.
        let control = inputs[0].fmod(&inputs[1]).unwrap();
        let truncating_dtype = control.dtype().name();
        let truncating = encode(&control);
        assert!(
            matches(&row.truncating, (row.dtype, truncating_dtype), &truncating),
            "{}",
            row.name
        );
        checked += 1;
    }

    println!("floor_remainder core: rows={checked}");
    assert_eq!(checked, EXPECTED_ROWS);

    let source = core_source();
    assert!(source.join("ops/remainder").exists());
    assert!(mentions(&source, "fn remainder("));
    assert!(mentions(&source, "fn remainder_("));
}

/// The fixtures the core is checked on.
const EXPECTED_ROWS: usize = 100;

#[test]
#[allow(clippy::print_stdout)]
fn floor_remainder_checker_rejects_structure_and_value_faults() {
    let mut faults = 0;
    for row in scenarios() {
        let (expected, dtype) = (&row.expected, row.dtype);
        assert!(matches(expected, (dtype, dtype), expected));
        let other = if dtype == "f32" { "f64" } else { "f32" };
        assert!(!matches(expected, (dtype, other), expected));
        let mut shape = expected.shape().to_vec();
        shape.push(1);
        assert!(!matches(
            expected,
            (dtype, dtype),
            &EncodedTensor::new(shape, expected.bytes().to_vec())
        ));
        faults += 2;

        for vjp in &row.vjps {
            for cotangent in [&vjp.dividend, &vjp.divisor].into_iter().flatten() {
                assert!(matches_cotangent(
                    cotangent,
                    cotangent.dtype,
                    &cotangent.expected
                ));
                let wrong = if cotangent.dtype == "f32" {
                    "f64"
                } else {
                    "f32"
                };
                assert!(!matches_cotangent(cotangent, wrong, &cotangent.expected));
                faults += 1;
            }
        }
    }

    println!("floor_remainder checker rejected faults={faults}");
    assert_eq!(faults, EXPECTED_CHECKER_FAULTS);
}

const EXPECTED_CHECKER_FAULTS: usize = 552;

/// The rows whose expectation a fault `element` changes, over the dtype-generic recomputation.
fn rejected<T: Ieee>(dtype: &'static str, element: impl Fn(T, T) -> T + Copy) -> usize {
    specs()
        .iter()
        .filter(|spec| spec.dtype() == dtype)
        .filter(|spec| {
            let row = scenario(spec);
            let shapes = spec.shapes();
            let faulty = elementwise::<T>(&shapes, &spec.values(dtype), element);
            let bytes = super::encode_all(dtype, &faulty);

            !matches(
                &EncodedTensor::new(row.expected.shape().to_vec(), bytes),
                (dtype, dtype),
                &row.expected,
            )
        })
        .count()
}

/// Forward oracle faults, each rejected by at least the listed number of fixtures.
#[test]
#[allow(clippy::print_stdout)]
fn floor_remainder_forward_oracle_faults_are_rejected() {
    fn counts<T: Ieee>(dtype: &'static str) -> [usize; 6] {
        let zero = T::ZERO;
        [
            // The truncating `fmod`, the sign of the dividend.
            rejected::<T>(dtype, |a, b| a % b),
            // The reconstruction `a - b * floor(a / b)`.
            rejected::<T>(dtype, |a, b| a - b * (a / b).floor()),
            // The correction without the nonzero test: an exact multiple becomes the divisor.
            rejected::<T>(dtype, |a, b| {
                let modulus = a % b;
                if (b < zero) != (modulus < zero) {
                    modulus + b
                } else {
                    modulus
                }
            }),
            // An exact multiple's zero loses its sign.
            rejected::<T>(dtype, |a, b| {
                let result = floor_remainder(a, b);
                if result == zero { zero } else { result }
            }),
            // NaN flushed to zero.
            rejected::<T>(dtype, |a, b| {
                let result = floor_remainder(a, b);
                if result != result { zero } else { result }
            }),
            // An infinite divisor of the other sign answers the dividend.
            rejected::<T>(dtype, |a, b| {
                if b.to_f64().is_infinite() {
                    a % b
                } else {
                    floor_remainder(a, b)
                }
            }),
        ]
    }

    let (single, double) = (counts::<f32>("f32"), counts::<f64>("f64"));
    println!("floor_remainder forward faults rejected: f32={single:?} f64={double:?}");

    assert_eq!(single, EXPECTED_FORWARD_FAULTS_F32);
    assert_eq!(double, EXPECTED_FORWARD_FAULTS_F64);
}

const EXPECTED_FORWARD_FAULTS_F32: [usize; 6] = [37, 21, 4, 13, 13, 3];
const EXPECTED_FORWARD_FAULTS_F64: [usize; 6] = [39, 22, 4, 13, 13, 3];

/// Gradient oracle faults: each changes the divisor cotangent bytes of at least one fixture.
#[test]
#[allow(clippy::print_stdout)]
fn floor_remainder_gradient_oracle_faults_are_rejected() {
    fn counts<T: Ieee>(dtype: &'static str) -> [usize; 4] {
        let rejected = |quotient: fn(T, T) -> T, negate: bool| {
            specs()
                .iter()
                .filter(|spec| spec.dtype() == dtype)
                .filter(|spec| {
                    let row = scenario(spec);
                    let shapes = spec.shapes();
                    let values = spec.values(dtype);
                    let quotients = elementwise::<T>(&shapes, &values, quotient);
                    let vjp = &row.vjps.first();
                    let Some(vjp) = vjp else { return false };

                    let seeds: Vec<T> = vjp
                        .seed
                        .bytes()
                        .chunks_exact(if dtype == "f32" { 4 } else { 8 })
                        .map(|bytes| T::from_f64(number(dtype, bytes)))
                        .collect();
                    let products: Vec<f64> = seeds
                        .iter()
                        .zip(&quotients)
                        .map(|(&seed, &quotient)| {
                            let seed = if negate { -seed } else { seed };
                            (seed * quotient).to_f64()
                        })
                        .collect();
                    let faulty = super::reduced(&spec.right, 1, (&shapes, &products));
                    let cotangent = vjp.divisor.as_ref().unwrap();

                    !matches_cotangent(cotangent, cotangent.dtype, &faulty)
                })
                .count()
        };

        [
            // The truncating quotient.
            rejected(|a, b| (a / b).trunc(), true),
            // A missing negation.
            rejected(floor_quotient, false),
            // A plain floor of the rounded quotient.
            rejected(|a, b| (a / b).floor(), true),
            // The quotient of the swapped operands.
            rejected(|a, b| floor_quotient(b, a), true),
        ]
    }

    let (single, double) = (counts::<f32>("f32"), counts::<f64>("f64"));
    println!("floor_remainder gradient faults rejected: f32={single:?} f64={double:?}");

    assert_eq!(single, EXPECTED_GRADIENT_FAULTS_F32);
    assert_eq!(double, EXPECTED_GRADIENT_FAULTS_F64);
}

const EXPECTED_GRADIENT_FAULTS_F32: [usize; 4] = [24, 33, 11, 33];
const EXPECTED_GRADIENT_FAULTS_F64: [usize; 4] = [26, 37, 11, 37];
