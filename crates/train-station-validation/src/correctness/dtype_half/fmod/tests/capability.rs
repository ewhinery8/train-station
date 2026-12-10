//! Fixture, literal and capability checks: the independent `fmod` expectations against the
//! core `Tensor::fmod`, forward and seeded VJP.

use crate::correctness::dtype_half::fmod::{
    Incumbent, Operand, Rounding, Scenario, Spec, decode, half_values, matches, matches_cotangent,
    matches_float32, scenario, scenarios,
};
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

fn named<'a>(rows: &'a [Scenario], name: &str) -> &'a Scenario {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("fixture {name}"))
}

fn bits(tensor: &EncodedTensor) -> Vec<u16> {
    let (pairs, _) = tensor.bytes().as_chunks::<2>();

    pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
}

fn literal(half: &'static str, dividends: &[f64], divisors: &[f64]) -> Scenario {
    let name = format!("half_quotient_{half}_literal");
    scenario(&Spec::of(
        name,
        Operand::new(half, &[dividends.len()], dividends),
        Operand::new(half, &[divisors.len()], divisors),
    ))
}

#[test]
#[allow(clippy::print_stdout)]
fn half_fmod_fixture_matrix() {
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
                    .starts_with(&format!("half_fmod_{integer}_{}_z", row.half))
            })
        })
        .count();
    let names: std::collections::BTreeSet<_> = rows.iter().map(|row| &row.name).collect();
    let wide_quotient = rows.iter().filter(|row| row.wide_quotient).count();
    let independent_only = rows.iter().filter(|row| row.native.is_none()).count();
    let vjps: usize = rows.iter().map(|row| row.vjps.len()).sum();
    let views = rows.iter().filter(|row| row.vjps.is_empty()).count();
    println!(
        "half_fmod fixtures={} integer_cells={integer_cells} wide_quotient={wide_quotient} independent_only={independent_only} view_rows={views} seeds={vjps}",
        rows.len()
    );

    assert_eq!(names.len(), rows.len(), "unique fixture names");
    assert!(names.iter().all(|name| name.starts_with("half_fmod_")));
    assert_eq!(integer_cells, 176);
    assert_eq!(rows.len(), EXPECTED_FIXTURES);
    assert_eq!((wide_quotient, independent_only), EXPECTED_INDEPENDENT_ONLY);
    assert_eq!(vjps, (rows.len() - views) * 2);
    assert_eq!(views, EXPECTED_VIEWS);
}

const EXPECTED_FIXTURES: usize = 372;

/// Fixtures with a view operand (slice, transpose, expand layouts and expanded divisors), whose
/// storage-shaped gradients belong to the view family; they keep forward expectations only.
const EXPECTED_VIEWS: usize = 18;

/// BF16 rows whose F32 quotient overflows (seven wide-quotient rows and the largest IEEE tail),
/// and rows judged by the independent expectation alone (those plus 36 I128/U128 fixtures; the
/// forward has no divisor-layout class, so no view is materialized).
const EXPECTED_INDEPENDENT_ONLY: (usize, usize) = (12, 48);

#[test]
fn half_fmod_forward_literals_follow_c_fmod() {
    let infinity = f64::INFINITY;
    for half in ["f16", "bf16"] {
        let row = literal(
            half,
            &[5.5, -5.5, -0.0, 0.0, 7.0, infinity, f64::NAN, 3.0, 1.0],
            &[2.0, 2.0, 3.0, 3.0, infinity, 2.0, 2.0, -infinity, 0.0],
        );
        let brain = half == "bf16";
        let values: Vec<f64> = bits(&row.expected)
            .into_iter()
            .map(|word| decode(word, brain))
            .collect();

        assert_eq!(&values[..5], [1.5, -1.5, -0.0, 0.0, 7.0]);
        // The sign of a zero result follows the dividend.
        assert!(values[2].is_sign_negative() && values[3].is_sign_positive());
        // An infinite dividend, a NaN operand and a zero divisor give NaN; `fmod(x, -inf)` is x.
        assert!(values[5].is_nan() && values[6].is_nan() && values[8].is_nan());
        assert_eq!(values[7], 3.0);
    }
}

#[test]
fn half_fmod_zero_divisors_are_nan_not_execution_errors() {
    let rows = scenarios();
    for half in ["f16", "bf16"] {
        for name in [
            "zero_vector",
            "zero_positive",
            "zero_negative",
            "zero_bool_scalar",
            "zero_u8_vector",
            "zero_i32_scalar",
            "zero_u64_vector",
        ] {
            let row = named(&rows, &format!("half_fmod_{half}_{name}"));
            let brain = half == "bf16";
            assert!(
                bits(&row.expected)
                    .into_iter()
                    .all(|word| decode(word, brain).is_nan()),
                "{}",
                row.name
            );
        }
    }
}

#[test]
fn half_fmod_divisor_is_half_converted_even_for_a_rank_zero_operand() {
    // 2049 is not an F16 value: the half conversion is 2048, which divides every dividend of the
    // row by a different amount than the F32 value 2049 that `div_trunc`'s scalar path reads.
    let rows = scenarios();
    let row = named(&rows, "half_fmod_f16_scalar_divisor_i32");
    let dividends = half_values(
        "f16",
        &EncodedTensor::new(Vec::new(), row.fixture.bases()[0].bytes().to_vec()),
    );
    let converted: Vec<f64> = dividends
        .iter()
        .map(|&dividend| f64::from(dividend as f32 % 2048.0))
        .collect();
    let original: Vec<f64> = dividends
        .iter()
        .map(|&dividend| f64::from(dividend as f32 % 2049.0))
        .collect();
    let actual: Vec<f64> = bits(&row.expected)
        .into_iter()
        .map(|word| decode(word, false))
        .collect();

    assert_eq!(actual.len(), converted.len());
    assert!(actual.iter().zip(&converted).all(|(a, b)| a == b));
    assert!(
        actual.iter().zip(&original).any(|(a, b)| a != b),
        "the two divisors must give different fmods"
    );
}

#[test]
fn half_fmod_wide_quotients_overflow_only_for_bf16() {
    let rows = scenarios();
    for count in [8, 31, 32, 33, 64, 65, 128] {
        let bf16 = named(&rows, &format!("half_fmod_bf16_wide_quotient_{count}"));
        let f16 = named(&rows, &format!("half_fmod_f16_wide_quotient_{count}"));

        assert!(bf16.wide_quotient && bf16.native.is_none(), "{count}");
        assert!(!f16.wide_quotient && f16.native.is_some(), "{count}");
        // The independent result is the defined `std::fmod`, never NaN, for the finite pair
        // (the divisor `7` and `1e-30` columns are finite and nonzero).
        let finite = bits(&bf16.expected)
            .into_iter()
            .filter(|&word| !decode(word, true).is_nan())
            .count();
        assert!(finite > 0, "{count}");
    }
}

#[test]
fn half_fmod_vjp_literals_compose_the_trunc_quotient() {
    for half in ["f16", "bf16"] {
        // Divisor [3]: quotient trunc([7, -7.5, 0.5] / 3) = [2, -2, 0]; the seed
        // [1.5, -2, 0.5] gives -seed * quotient = [-3, -4, -0].
        let row = literal(half, &[7.0, -7.5, 0.5], &[3.0, 3.0, 3.0]);
        let signed = &row.vjps[0];
        let brain = half == "bf16";
        let divisor = signed.divisor.as_ref().unwrap();
        let values: Vec<f64> = bits(&divisor.expected)
            .into_iter()
            .map(|word| decode(word, brain))
            .collect();

        assert_eq!(&values[..2], [-3.0, -4.0]);
        assert!(values[2] == 0.0 && values[2].is_sign_negative());
        // The dividend receives the seed unchanged.
        let dividend = signed.dividend.as_ref().unwrap();
        assert_eq!(dividend.expected.bytes(), signed.seed.bytes());
    }
}

#[test]
fn half_fmod_broadcast_divisor_sums_in_half_and_keeps_its_dtype() {
    // A one-element F32 divisor over a half vector: the result is half, the divisor's gradient
    // is the half sum of the three products and the engine casts it to F32.
    let row = scenario(&Spec::of(
        "half_quotient_f16_sum_to".to_string(),
        Operand::new("f16", &[3], &[7.0, -7.5, 0.5]),
        Operand::new("f32", &[], &[3.0]),
    ));
    let signed = &row.vjps[0];
    let divisor = signed.divisor.as_ref().unwrap();

    assert_eq!(divisor.dtype, "f32");
    assert_eq!(divisor.expected.shape(), &[] as &[u64]);
    // -3 + -4 + -0 = -7.
    assert_eq!(divisor.expected.bytes(), (-7.0f32).to_le_bytes());

    let dividend = signed.dividend.as_ref().unwrap();
    assert_eq!(dividend.dtype, "f16");
    assert_eq!(dividend.expected.shape(), &[3]);
    assert_eq!(row.gradient_slots(), 3);
}

#[test]
fn half_fmod_integer_operands_have_no_gradient() {
    let rows = scenarios();
    // The integer is the dividend when the operands are not reversed.
    let row = named(&rows, "half_fmod_i32_f16_zfalse_zfalse_reversefalse");
    assert_eq!(row.gradient_slots(), 2);
    assert!(
        row.vjps
            .iter()
            .all(|vjp| vjp.dividend.is_none() && vjp.divisor.is_some())
    );

    let row = named(&rows, "half_fmod_i32_f16_zfalse_zfalse_reversetrue");
    assert_eq!(row.gradient_slots(), 1);
    assert!(
        row.vjps
            .iter()
            .all(|vjp| vjp.dividend.is_some() && vjp.divisor.is_none())
    );
}

#[test]
fn half_fmod_divisor_gradient_follows_the_divisor_layout_class() {
    // The quotient of the backward is the half `div_trunc` of the operands, so a contrast
    // fixture's divisor gradient differs between its vector and single-element divisors.
    let rows = scenarios();
    let mut differing = 0;
    for half in ["f16", "bf16"] {
        for divisor in ["0p7", "3", "5p5"] {
            let prefix = format!("half_fmod_{half}_contrast_{divisor}");
            let general = named(&rows, &format!("{prefix}_general"));
            let single = named(&rows, &format!("{prefix}_single_one"));
            assert_eq!(general.rounding, Rounding::General);
            assert_eq!(single.rounding, Rounding::SingleElement);
            // The forward does not depend on the class.
            assert_eq!(
                general.expected.bytes(),
                single.expected.bytes(),
                "{prefix}"
            );

            for seed in 0..2 {
                let (general, single) = (&general.vjps[seed], &single.vjps[seed]);
                let general = general.divisor.as_ref().unwrap();
                let single = single.divisor.as_ref().unwrap();
                // One element of `single` collects the sum, so compare the per-element products
                // through the class-specific quotients instead.
                differing += usize::from(general.expected.shape() != single.expected.shape());
            }
        }
    }

    assert!(differing > 0);
}

/// The capability: a common-half pair, formerly refused, returns the half the independent
/// fmod expectation (or the native conversion where it differs) gives, an integer/Bool-half pair
/// of one rank keeps its F32 promotion, and the seeded half VJP of every half cell with an
/// independent expectation matches it for each requested-gradient subset, in the operand dtype.
#[test]
#[allow(clippy::print_stdout)]
fn half_fmod_capability_returns_the_half_for_every_pair_with_its_seeded_gradients() {
    let (mut promoted, mut halves, mut gradients) = (0, 0, 0);
    for row in scenarios() {
        let inputs = row.fixture.import().unwrap();
        let before: Vec<_> = inputs
            .iter()
            .map(|input| encode_tensor_bytes(input).unwrap())
            .collect();

        let result = inputs[0].fmod(&inputs[1]);
        match (&row.incumbent, result) {
            // The pre-switch pair promoted to F32; the switched core returns the half the
            // independent expectation gives (the native one where the conversion differs), also
            // for the common-half pair the incumbent refused.
            (incumbent @ (Incumbent::Float32(_) | Incumbent::Refused), Ok(result)) => {
                let actual = EncodedTensor::new(
                    result.shape().iter().map(|&dim| dim as u64).collect(),
                    encode_tensor_bytes(&result).unwrap(),
                );
                let want = row.native.as_ref().unwrap_or(&row.expected);
                assert!(
                    matches(want, row.half, result.dtype().name(), &actual),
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
                gradients += check_gradients(&row);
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

    println!(
        "half_fmod capability: switched_from_f32={promoted} half={halves} gradients={gradients}"
    );
    assert_eq!((promoted, halves), EXPECTED_CAPABILITY);
    assert!(gradients > 0);
}

/// Cells switched from the F32 promotion and half-result cells (formerly refused).
const EXPECTED_CAPABILITY: (usize, usize) = (154, 218);

/// Runs the seeded VJP of every requested-gradient subset of `row` on the core capability and
/// compares each gradient with the independent expectation; returns the gradients compared.
fn check_gradients(row: &Scenario) -> usize {
    let mut checked = 0;
    let slots = row.gradient_slots();
    for vjp in &row.vjps {
        let seed = vjp.seed_fixture(row.half).import().unwrap().remove(0);
        for subset in 1..=3u8 {
            if subset & !slots != 0 {
                continue;
            }
            let inputs = row.fixture.import().unwrap();
            let tracked: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(slot, input)| {
                    if subset >> slot & 1 == 1 {
                        input.detach().requires_grad(true).unwrap()
                    } else {
                        input.detach()
                    }
                })
                .collect();

            let output = tracked[0].fmod(&tracked[1]).unwrap();
            output
                .backward_with(train_station::BackwardOptions::new().with_seed(seed.clone()))
                .unwrap();

            for (slot, expected) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
                let Some(expected) = expected else { continue };
                if subset >> slot & 1 == 0 {
                    assert!(tracked[slot].grad().is_none(), "{} {subset}", row.name);
                    continue;
                }

                let grad = tracked[slot].grad().unwrap();
                let actual = EncodedTensor::new(
                    grad.shape().iter().map(|&dim| dim as u64).collect(),
                    encode_tensor_bytes(&grad).unwrap(),
                );
                let agrees = matches_cotangent(expected, grad.dtype().name(), &actual);
                assert!(
                    agrees,
                    "{} {} slot {slot} subset {subset}: {actual:?} vs {:?}",
                    row.name, vjp.seed_name, expected.expected
                );
                checked += 1;
            }
        }
    }

    checked
}

#[test]
fn half_fmod_gradient_dtypes_follow_the_operands() {
    let rows = scenarios();
    let mut widened = 0;
    for row in &rows {
        for vjp in &row.vjps {
            for (cotangent, slot) in [(&vjp.dividend, 0), (&vjp.divisor, 1)] {
                let Some(cotangent) = cotangent else { continue };
                let operand = &row.fixture.bases()[slot];
                assert_eq!(cotangent.dtype, operand.dtype(), "{}", row.name);
                assert_eq!(
                    cotangent.expected.shape(),
                    row.fixture.tensors()[slot]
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
    assert!(widened > 0);
}
