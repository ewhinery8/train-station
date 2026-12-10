//! The IEEE results of PyTorch 2.14 outside the mathematical domain and for a zero
//! divisor, observed in LibTorch through the shim. Each assertion is a claim about
//! LibTorch. The shim hands the operands to ATen unchecked (no precheck of the domain or of a float
//! or true-division divisor); the expected values below are written from the IEEE definitions with
//! the host's `f32` functions and never call the workspace.

use crate::fixture::FixtureDtype;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, packed, run_typed};
use crate::{ValidationError, ValidationErrorKind};

const INF: f32 = f32::INFINITY;

fn floats(values: &[f32]) -> Packed {
    let code = FixtureDtype::named("f32").expect("f32").code;
    Packed {
        code,
        shape: vec![values.len() as i64],
        strides: vec![4],
        bytes: values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn run_f32(recipe: RecipeId, inputs: &[Packed]) -> Vec<f32> {
    let (code, bytes) =
        run_typed(recipe, inputs, &[]).unwrap_or_else(|error| panic!("{recipe:?}: {error:?}"));
    assert_eq!(code, code_of("f32"), "{recipe:?}");
    f32s(&bytes)
}

/// The class of a result: the bits of a number or an infinity, any NaN as one class.
fn same(actual: f32, wanted: f32) -> bool {
    if wanted.is_nan() {
        actual.is_nan()
    } else if wanted.is_finite() {
        actual.is_finite() && (actual - wanted).abs() <= 2e-6 * wanted.abs().max(1.0)
    } else {
        actual == wanted
    }
}

/// Every unary domain operation of the domain scope on inputs below, at and beyond its domain
/// boundary: the result is what the host `f32` function gives (an infinity or NaN), never an error.
#[test]
fn libtorch_gives_the_ieee_result_outside_every_unary_domain() {
    type Function = fn(f32) -> f32;
    let table: [(RecipeId, &[f32], Function); 11] = [
        (
            RecipeId::Log,
            &[0.0, -0.0, -1.0, -INF, INF, 1.0, 2.0],
            f32::ln,
        ),
        (
            RecipeId::Log2,
            &[0.0, -0.0, -1.0, -INF, INF, 1.0, 8.0],
            f32::log2,
        ),
        (
            RecipeId::Log10,
            &[0.0, -0.0, -1.0, -INF, INF, 1.0, 100.0],
            f32::log10,
        ),
        (
            RecipeId::Log1p,
            &[-1.0, -1.5, -INF, INF, 0.0, 1.0],
            f32::ln_1p,
        ),
        (
            RecipeId::Sqrt,
            &[-1.0, -INF, -0.0, 0.0, INF, 4.0],
            f32::sqrt,
        ),
        (RecipeId::Rsqrt, &[0.0, -0.0, -1.0, -INF, INF, 4.0], |x| {
            1.0 / x.sqrt()
        }),
        (
            RecipeId::Reciprocal,
            &[0.0, -0.0, INF, -INF, 4.0],
            f32::recip,
        ),
        (RecipeId::Asin, &[1.0, -1.0, 1.5, -2.0, INF, 0.5], f32::asin),
        (
            RecipeId::Acos,
            &[1.0, -1.0, 1.5, -2.0, -INF, 0.5],
            f32::acos,
        ),
        (
            RecipeId::Acosh,
            &[1.0, 0.5, 0.0, -1.0, -INF, INF, 2.0],
            f32::acosh,
        ),
        (
            RecipeId::Atanh,
            &[1.0, -1.0, 1.5, -2.0, INF, 0.5],
            f32::atanh,
        ),
    ];

    for (recipe, inputs, function) in table {
        for chunk in [inputs, &inputs[..1], &inputs[inputs.len() - 1..]] {
            let got = run_f32(recipe, &[floats(chunk)]);
            for (index, input) in chunk.iter().enumerate() {
                assert!(
                    same(got[index], function(*input)),
                    "{recipe:?}({input}) gave {} and the IEEE result is {}",
                    got[index],
                    function(*input)
                );
            }
        }
    }

    // Spelled out beside the host functions, so a wrong table above cannot hide a wrong claim.
    assert_eq!(
        run_f32(RecipeId::Log, &[floats(&[0.0, -0.0])]),
        [-INF, -INF]
    );
    assert!(run_f32(RecipeId::Log, &[floats(&[-1.0])])[0].is_nan());
    assert_eq!(run_f32(RecipeId::Log1p, &[floats(&[-1.0])]), [-INF]);
    assert_eq!(
        run_f32(RecipeId::Reciprocal, &[floats(&[0.0, -0.0])]),
        [INF, -INF]
    );
    assert_eq!(
        run_f32(RecipeId::Rsqrt, &[floats(&[0.0, -0.0])]),
        [INF, -INF]
    );
    assert_eq!(
        run_f32(RecipeId::Atanh, &[floats(&[1.0, -1.0])]),
        [INF, -INF]
    );
    assert!(run_f32(RecipeId::Acosh, &[floats(&[0.5])])[0].is_nan());
}

/// True division, the truncating division and `fmod` of floats by zero (either sign), beside the
/// integer forms: integers convert to `f32` first for `div` (`x / 0` is an infinity), the integer
/// quotient and fmod keep their `ZeroDivisionError`.
#[test]
fn libtorch_divides_by_zero_to_ieee_and_raises_for_integer_quotients() {
    let left = floats(&[1.0, -2.0, 0.0, 3.0, INF, f32::NAN]);
    let zeros = floats(&[0.0, 0.0, 0.0, -0.0, 0.0, 0.0]);
    let div = run_f32(RecipeId::Div, &[left, zeros]);
    assert_eq!(div[..2], [INF, -INF]);
    assert!(div[2].is_nan());
    assert_eq!(div[3], -INF);
    assert_eq!(div[4], INF);
    assert!(div[5].is_nan());

    let left = floats(&[1.0, -2.0, 0.0, 3.0, INF, f32::NAN]);
    let zeros = floats(&[0.0, 0.0, 0.0, -0.0, 0.0, 0.0]);
    let trunc = run_f32(RecipeId::DivTrunc, &[left, zeros]);
    assert_eq!(trunc[..2], [INF, -INF]);
    assert!(trunc[2].is_nan());
    assert_eq!(trunc[3], -INF);
    assert_eq!(trunc[4], INF);
    assert!(trunc[5].is_nan());

    let left = floats(&[1.0, -2.0, 0.0, 3.0, INF, f32::NAN]);
    let zeros = floats(&[0.0, 0.0, 0.0, -0.0, 0.0, 0.0]);
    let fmod = run_f32(RecipeId::Fmod, &[left, zeros]);
    assert!(fmod.iter().all(|value| value.is_nan()), "{fmod:?}");

    // Integers: true division converts first (the result is `f32`), a float against an integer
    // zero promotes to the float.
    let div = run_f32(
        RecipeId::Div,
        &[packed("i32", &[5, -5, 0]), packed("i32", &[0, 0, 0])],
    );
    assert_eq!(div[..2], [INF, -INF]);
    assert!(div[2].is_nan());

    let div = run_f32(
        RecipeId::Div,
        &[packed("u8", &[7, 0]), packed("u8", &[0, 0])],
    );
    assert_eq!(div[0], INF);
    assert!(div[1].is_nan());

    let div = run_f32(
        RecipeId::Div,
        &[packed("bool", &[1, 0]), packed("bool", &[0, 0])],
    );
    assert_eq!(div[0], INF);
    assert!(div[1].is_nan());

    let mixed = run_f32(
        RecipeId::Fmod,
        &[floats(&[7.0, 7.0]), packed("i32", &[2, 0])],
    );
    assert_eq!(mixed[0], 1.0);
    assert!(mixed[1].is_nan());

    // The integer quotient and fmod by zero stay errors (`ZeroDivisionError`).
    let raised = |recipe: RecipeId| -> ValidationError {
        run_typed(
            recipe,
            &[packed("i32", &[1, 2]), packed("i32", &[1, 0])],
            &[],
        )
        .expect_err("an integer zero divisor")
    };

    for recipe in [RecipeId::DivTrunc, RecipeId::Fmod] {
        let error = raised(recipe);
        assert_eq!(error.kind(), ValidationErrorKind::Operation, "{recipe:?}");
        assert_eq!(
            error.operation_kind(),
            Some(train_station::ErrorKind::Execution),
            "{recipe:?}"
        );
    }
}

#[test]
fn libtorch_complex_zero_division_ignores_both_denominator_signs() {
    for narrow in [true, false] {
        let dtype = if narrow { "c64" } else { "c128" };

        let encode = |values: &[(f64, f64)]| Packed {
            code: code_of(dtype),
            shape: vec![values.len() as i64],
            strides: vec![if narrow { 8 } else { 16 }],
            bytes: values
                .iter()
                .flat_map(|&(real, imaginary)| {
                    if narrow {
                        [real as f32, imaginary as f32]
                            .into_iter()
                            .flat_map(f32::to_le_bytes)
                            .collect::<Vec<_>>()
                    } else {
                        [real, imaginary]
                            .into_iter()
                            .flat_map(f64::to_le_bytes)
                            .collect()
                    }
                })
                .collect(),
        };

        let components = [
            0.0,
            -0.0,
            1.0,
            -2.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let values: Vec<_> = components
            .iter()
            .flat_map(|&real| components.iter().map(move |&imaginary| (real, imaginary)))
            .collect();

        for real in [0.0, -0.0] {
            for imaginary in [0.0, -0.0] {
                for count in [1, 3, values.len()] {
                    let (code, bytes) = run_typed(
                        RecipeId::Div,
                        &[
                            encode(&values[..count]),
                            encode(&vec![(real, imaginary); count]),
                        ],
                        &[],
                    )
                    .unwrap();
                    assert_eq!(code, code_of(dtype));

                    let actual: Vec<f64> = if narrow {
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|bytes| f64::from(f32::from_le_bytes(*bytes)))
                            .collect()
                    } else {
                        bytes
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|bytes| f64::from_le_bytes(*bytes))
                            .collect()
                    };

                    for (actual, expected) in actual.iter().zip(
                        values[..count]
                            .iter()
                            .flat_map(|&(real, imaginary)| [real / 0.0, imaginary / 0.0]),
                    ) {
                        assert!(
                            if expected.is_nan() {
                                actual.is_nan()
                            } else {
                                *actual == expected
                            },
                            "{dtype}: {actual} != {expected}"
                        );
                    }
                }
            }
        }
    }
}
