//! The independent `div_floor` expectations are internally consistent, state the ATen results for
//! hand-checked cells, reject their faults, and pin the incumbents: the public floor division
//! replaces the private `floor_quotient` and `div_trunc` still truncates with no
//! gradient edge.

use std::path::{Path, PathBuf};

use super::super::{Ieee, Operand, Spec, elementwise, floor_quotient, specs};
use super::{Scenario, matches, matches_cotangent, scenario, scenarios};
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
        .map(|bytes| super::super::number(dtype, bytes))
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
fn div_floor_fixture_matrix() {
    let rows = scenarios();
    let names: std::collections::BTreeSet<_> = rows.iter().map(|row| &row.name).collect();
    let wide_quotient = rows.iter().filter(|row| row.wide_quotient).count();
    let views = rows.iter().filter(|row| row.vjps.is_empty()).count();
    let vjps: usize = rows.iter().map(|row| row.vjps.len()).sum();
    let f64_rows = rows.iter().filter(|row| row.dtype == "f64").count();
    println!(
        "div_floor fixtures={} f64={f64_rows} wide_quotient={wide_quotient} view_rows={views} seeds={vjps}",
        rows.len()
    );

    assert_eq!(names.len(), rows.len(), "unique fixture names");
    assert!(names.iter().all(|name| name.starts_with("div_floor_")));
    assert_eq!(rows.len(), EXPECTED_FIXTURES);
    assert_eq!(f64_rows, EXPECTED_F64);
    assert_eq!(wide_quotient, EXPECTED_WIDE);
    assert_eq!(views, EXPECTED_VIEWS);
    assert_eq!(vjps, (rows.len() - views) * 2);
}

/// The 100 operand rows: the 90 shared with the floor `remainder` oracle (41 per dtype and eight
/// mixed pairs, 14 `extreme` rows, 12 view rows) and the ten rank-nine, empty and quotient-class
/// extent rows (six F32, four F64).
const EXPECTED_FIXTURES: usize = 100;
const EXPECTED_F64: usize = 51;
const EXPECTED_WIDE: usize = 16;
const EXPECTED_VIEWS: usize = 12;

#[test]
fn div_floor_rounds_toward_negative_infinity_where_div_trunc_rounds_toward_zero() {
    for dtype in ["f32", "f64"] {
        let rows = scenarios();
        let row = named(&rows, &format!("div_floor_{dtype}_signs"));

        // 7.5 / 3, -7.5 / 3, 7.5 / -3, -7.5 / -3, then 0.5 / 3 and so on, and 100.25 / 0.5.
        let floor = [2.0, -3.0, -3.0, 2.0, 0.0, -1.0, -1.0, 0.0, 200.0, -201.0];
        let trunc = [2.0, -2.0, -2.0, 2.0, 0.0, -0.0, -0.0, 0.0, 200.0, -200.0];
        assert!(same(&floor, &values(dtype, &row.expected)), "{dtype}");
        assert!(same(&trunc, &values(dtype, &row.truncating)), "{dtype}");
    }
}

#[test]
fn div_floor_exact_multiples_and_zero_quotients_keep_the_sign_of_the_true_quotient() {
    for dtype in ["f32", "f64"] {
        let row = literal(
            dtype,
            &[6.0, -6.0, 6.0, -6.0, 0.0, -0.0, 0.0, -0.0, 0.5, -0.5],
            &[3.0, 3.0, -3.0, -3.0, 5.0, 5.0, -5.0, -5.0, 3.0, 3.0],
        );

        // A zero quotient is signed like `a / b`; a negative quotient that rounds toward zero
        // floors to -1, not -0.
        let want = [2.0, -2.0, -2.0, 2.0, 0.0, -0.0, -0.0, 0.0, 0.0, -1.0];
        assert!(same(&want, &values(dtype, &row.expected)), "{dtype}");
    }
}

#[test]
fn div_floor_special_values_and_zero_divisors_follow_ieee() {
    for dtype in ["f32", "f64"] {
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        let row = literal(
            dtype,
            &[
                1.0, -1.0, 0.0, -0.0, 1.0, -1.0, 1.0, -1.0, inf, -inf, nan, 2.0, 1.0,
            ],
            &[
                0.0, 0.0, 0.0, 0.0, -0.0, -0.0, inf, inf, 3.0, 3.0, 2.0, nan, -inf,
            ],
        );

        // `a / 0` is +-inf by the sign of both zeros, 0 / 0 is NaN, a finite dividend over an
        // infinity floors to 0 or -1, and an infinite dividend gives NaN (the sequence's
        // `fmod(inf, b)` is NaN, unlike the IEEE quotient `inf / b`), as does a NaN operand.
        let want = [
            inf, -inf, nan, nan, -inf, inf, 0.0, -1.0, nan, nan, nan, nan, -1.0,
        ];
        let got = values(dtype, &row.expected);
        assert!(same(&want, &got), "{dtype}: {got:?}");
    }
}

#[test]
fn div_floor_is_not_a_single_rounding_floor_of_the_quotient() {
    // 6 / 0.3f32 rounds to exactly 20, but the sequence floors the rebuilt quotient to 19.
    assert_eq!((6.0f32 / 0.3f32).floor(), 20.0);
    assert_eq!(floor_quotient(6.0f32, 0.3f32), 19.0);

    let row = literal("f32", &[6.0], &[0.3]);
    assert_eq!(values("f32", &row.expected), [19.0]);
    assert_eq!(values("f32", &row.truncating), [20.0]);
}

#[test]
fn div_floor_converts_to_the_common_dtype_before_the_kernel() {
    let rows = scenarios();
    let mixed = |first: &str, second: &str, first_zero: bool, second_zero: bool| {
        named(
            &rows,
            &format!("div_floor_mixed_{first}_{second}_z{first_zero}_z{second_zero}"),
        )
    };

    assert_eq!(mixed("f32", "f64", false, false).dtype, "f64");
    assert_eq!(mixed("f32", "f64", false, true).dtype, "f32");
    assert_eq!(mixed("f64", "f32", false, true).dtype, "f64");

    // A rank-zero F64 divisor is rounded to F32 first: 5.5 / f32(0.3), not 5.5 / 0.3.
    let row = mixed("f32", "f64", false, true);
    let want = floor_quotient(5.5f32, f64::from(0.3f32) as f32);
    assert_eq!(values("f32", &row.expected)[0], f64::from(want));
}

#[test]
fn div_floor_gradient_is_a_present_zero_of_each_operands_dtype_and_shape() {
    let rows = scenarios();
    let mut cotangents = 0;

    for row in rows.iter().filter(|row| !row.vjps.is_empty()) {
        for vjp in &row.vjps {
            // The expectation does not depend on the seed, the quotient or a NaN seed.
            for cotangent in [&vjp.dividend, &vjp.divisor] {
                let cotangent = cotangent
                    .as_ref()
                    .expect("every fixture operand is floating");
                let width = if cotangent.dtype == "f32" { 4 } else { 8 };
                let zeros = values(cotangent.dtype, &cotangent.expected);

                assert_eq!(zeros.len() * width, cotangent.expected.bytes().len());
                assert!(zeros.iter().all(|zero| zero.to_bits() == 0), "{}", row.name);
                assert_eq!(cotangent.native.as_ref(), Some(&cotangent.expected));
                cotangents += 1;
            }
        }
    }

    assert_eq!(cotangents, EXPECTED_COTANGENTS);

    // A broadcast operand receives a zero of its own shape, not of the result's.
    let row = named(&rows, "div_floor_f32_divisor_row");
    let vjp = &row.vjps[0];
    assert_eq!(vjp.seed.shape(), [2, 3]);
    assert_eq!(vjp.dividend.as_ref().unwrap().expected.shape(), [2, 3]);
    assert_eq!(vjp.divisor.as_ref().unwrap().expected.shape(), [3]);

    let mixed = named(&rows, "div_floor_mixed_f32_f64_zfalse_zfalse");
    let vjp = &mixed.vjps[0];
    assert_eq!(vjp.dividend.as_ref().unwrap().dtype, "f32");
    assert_eq!(vjp.divisor.as_ref().unwrap().dtype, "f64");
}

/// 78 plain rows with two seeds and two floating operands.
const EXPECTED_COTANGENTS: usize = 352;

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

fn encode(result: &train_station::Tensor) -> EncodedTensor {
    EncodedTensor::new(
        result.shape().iter().map(|&dim| dim as u64).collect(),
        encode_tensor_bytes(result).unwrap(),
    )
}

/// The public capability replaces the private quotient and answers the independent oracle;
/// `div_trunc` remains the truncating control with no
/// gradient edge on every plain fixture.
#[test]
#[allow(clippy::print_stdout)]
fn div_floor_answers_the_oracle_and_div_trunc_gives_present_zero_gradients() {
    let source = core_source();
    assert!(mentions(&source, "fn div_floor("));
    assert!(mentions(&source, "fn div_floor_("));
    assert!(mentions(&source, "name: \"div_floor\""));
    assert!(!mentions(&source, "name: \"floor_quotient\""));
    assert!(mentions(&source, "name: \"div_trunc\""));

    let (mut forward, mut present_zero) = (0, 0);
    for row in scenarios() {
        let inputs = row.fixture.import().unwrap();
        let floor = inputs[0].div_floor(&inputs[1]).unwrap();

        assert!(
            matches(
                &row.expected,
                (row.dtype, floor.dtype().name()),
                &encode(&floor)
            ),
            "{}",
            row.name
        );

        let truncated = inputs[0].div_trunc(&inputs[1]).unwrap();
        let dtype = truncated.dtype().name();

        assert!(
            matches(&row.truncating, (row.dtype, dtype), &encode(&truncated)),
            "{}",
            row.name
        );
        forward += 1;
        if row.vjps.is_empty() {
            continue;
        }

        let tracked: Vec<_> = inputs
            .iter()
            .map(|input| input.detach().requires_grad(true).unwrap())
            .collect();
        let output = tracked[0].div_trunc(&tracked[1]).unwrap();
        let seed = row.vjps[0]
            .seed_fixture(row.dtype)
            .import()
            .unwrap()
            .remove(0);

        // The corrected `div_trunc` gives every tracked input a present positive zero.
        output
            .backward_with(train_station::BackwardOptions::new().with_seed(seed))
            .unwrap();

        if tracked.iter().all(|input| {
            input.grad().is_some_and(|gradient| {
                gradient.shape() == input.shape()
                    && encode(&gradient).bytes().iter().all(|&byte| byte == 0)
            })
        }) {
            present_zero += 1;
        }
    }

    println!(
        "div_floor controls: div_trunc forward={forward} present-zero gradients={present_zero}"
    );

    assert_eq!(forward, EXPECTED_FIXTURES);
    assert_eq!(present_zero, EXPECTED_FIXTURES - EXPECTED_VIEWS);
}

#[test]
#[allow(clippy::print_stdout)]
fn div_floor_checker_rejects_structure_and_value_faults() {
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

    println!("div_floor checker rejected faults={faults}");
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
            let faulty = elementwise::<T>(&spec.shapes(), &spec.values(dtype), element);
            let bytes = super::super::encode_all(dtype, &faulty);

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
fn div_floor_forward_oracle_faults_are_rejected() {
    fn counts<T: Ieee>(dtype: &'static str) -> [usize; 6] {
        let zero = T::ZERO;
        [
            // The truncating quotient of `div_trunc`.
            rejected::<T>(dtype, |a, b| (a / b).trunc()),
            // One rounding: the plain floor of the quotient.
            rejected::<T>(dtype, |a, b| (a / b).floor()),
            // A zero quotient loses its sign.
            rejected::<T>(dtype, |a, b| {
                let result = floor_quotient(a, b);
                if result == zero { zero } else { result }
            }),
            // A zero divisor is swallowed into zero instead of the IEEE quotient.
            rejected::<T>(dtype, |a, b| {
                if b == zero {
                    zero
                } else {
                    floor_quotient(a, b)
                }
            }),
            // NaN flushed to zero.
            rejected::<T>(dtype, |a, b| {
                let result = floor_quotient(a, b);
                if result != result { zero } else { result }
            }),
            // The quotient of the swapped operands.
            rejected::<T>(dtype, |a, b| floor_quotient(b, a)),
        ]
    }

    let (single, double) = (counts::<f32>("f32"), counts::<f64>("f64"));
    println!("div_floor forward faults rejected: f32={single:?} f64={double:?}");

    assert_eq!(single, EXPECTED_FORWARD_FAULTS_F32);
    assert_eq!(double, EXPECTED_FORWARD_FAULTS_F64);
}

const EXPECTED_FORWARD_FAULTS_F32: [usize; 6] = [30, 11, 6, 12, 13, 41];
const EXPECTED_FORWARD_FAULTS_F64: [usize; 6] = [32, 11, 6, 12, 13, 45];

/// Gradient state faults: each differs from the present-zero expectation on some fixture.
#[test]
#[allow(clippy::print_stdout)]
fn div_floor_gradient_state_faults_are_rejected() {
    let mut counts = [0usize; 4];

    // An empty result has an empty seed: its gradient state is core-tested (`float_div_floor`).
    for row in scenarios()
        .iter()
        .filter(|row| !row.vjps.is_empty() && !row.vjps[0].seed.bytes().is_empty())
    {
        let vjp = &row.vjps[0];
        let cotangent = vjp.divisor.as_ref().unwrap();
        let width = if cotangent.dtype == "f32" { 4 } else { 8 };
        let count = cotangent.expected.bytes().len() / width;
        let build = |bytes: Vec<u8>, shape: Vec<u64>| EncodedTensor::new(shape, bytes);
        let shape = cotangent.expected.shape().to_vec();

        let mut negative = vec![0u8; count * width];
        for element in negative.chunks_exact_mut(width) {
            element[width - 1] = 0x80;
        }

        // The `remainder` divisor cotangent `-seed * quotient`, which is not zero.
        let seeded = {
            let seed = values(row.dtype, &vjp.seed);
            let encoded: Vec<u8> = (0..count)
                .flat_map(|index| {
                    super::super::encoding(cotangent.dtype, -seed[index % seed.len()] * 3.0)
                })
                .collect();
            build(encoded, shape.clone())
        };

        let mut result_shaped = shape.clone();
        result_shaped.push(1);

        let faults = [
            seeded,
            build(negative, shape.clone()),
            build(cotangent.expected.bytes().to_vec(), result_shaped),
            build(vec![0u8; (count + 1) * width], vec![count as u64 + 1]),
        ];

        for (index, fault) in faults.iter().enumerate() {
            counts[index] += usize::from(!matches_cotangent(cotangent, cotangent.dtype, fault));
        }
    }

    println!("div_floor gradient faults rejected: {counts:?}");

    assert_eq!(counts, EXPECTED_GRADIENT_FAULTS);
}

/// Every plain row with a nonempty seed rejects every fault: 76 of the original 78 plain rows
/// (the two empty `ieee_tail0` rows have no element to differ in and are skipped) and the eight
/// nonempty extent rows. The empty extent rows are core-tested.
const EXPECTED_GRADIENT_FAULTS: [usize; 4] = [84, 84, 84, 84];
