//! Exact floating-scalar overload domains, independent of tensor/tensor refusal tables.

use super::super::{ConfigurationDescriptor, NativeContext};
use crate::correctness::oracle::int_cast::{Mode, numeric, verdict};
use crate::correctness::oracle::int_cast_c128::C128Target;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::fixture::{FIXTURE_DTYPES, FixtureDtype};
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{
    Packed, packed, run_typed_in, run_vjp_in, run_vjp_values_in,
};

#[test]
fn bool_power_scalars_match_native_empty_singleton_and_tail_flags() {
    use train_station::{Bool, Tensor};

    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();

    for count in [0, 1, 17] {
        let values: Vec<i128> = (0..count).map(|index| (index % 2) as i128).collect();
        let input = packed("bool", &values);
        let values: Vec<Bool> = values
            .iter()
            .map(|&value| Bool::from_bool(value != 0))
            .collect();
        let base = Tensor::from_slice(&values).unwrap();

        for exponent in [false, true] {
            let (code, bytes) = run_typed_in(
                &context,
                (
                    RecipeId::PowScalar,
                    std::slice::from_ref(&input),
                    &[u8::from(exponent), 2],
                ),
            )
            .unwrap();

            assert_eq!(code, FixtureDtype::named("bool").unwrap().code);

            let expected: Vec<_> = if exponent {
                values
                    .iter()
                    .map(|value| u8::from(value.to_bool()))
                    .collect()
            } else {
                vec![1; count]
            };

            assert_eq!(bytes, expected);
            assert_eq!(
                base.pow_scalar(exponent)
                    .unwrap()
                    .to_vec::<Bool>()
                    .unwrap()
                    .iter()
                    .map(|value| u8::from(value.to_bool()))
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
}

#[test]
fn complex_power_shortcuts_and_zero_masks_use_original_scalar_components() {
    use train_station::tensor::ScalarRhs;
    use train_station::{BackwardOptions, C64, Tensor};

    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let input = packed("c64", &[0]);
    let seed = Packed {
        bytes: [0.5f32.to_le_bytes(), (-0.25f32).to_le_bytes()].concat(),
        ..packed("c64", &[0])
    };
    let cases = [
        ScalarRhs::from(0.0f64),
        ScalarRhs::from(1e-300f64),
        ScalarRhs::from(train_station::C128::new(0.0, 1e-300)),
        ScalarRhs::from(train_station::C128::new(1.0, 1e-300)),
    ];

    for exponent in cases {
        let attributes = match exponent {
            ScalarRhs::F64(bits) => bits.to_le_bytes().to_vec(),
            ScalarRhs::C128(real, imaginary) => [
                real.to_le_bytes().as_slice(),
                imaginary.to_le_bytes().as_slice(),
                &[3],
            ]
            .concat(),
            _ => unreachable!(),
        };

        let (forward, gradient) = run_vjp_values_in(
            &context,
            (
                RecipeId::PowScalar,
                std::slice::from_ref(&input),
                &attributes,
            ),
            (&[true], &seed),
        )
        .unwrap();

        let base = Tensor::from_slice(&[C64::new(0.0, 0.0)])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = base.pow_scalar(exponent).unwrap();
        let actual = output.to_vec::<C64>().unwrap();

        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::from_slice(&[C64::new(0.5, -0.25)]).unwrap())
                    .with_retain(false),
            )
            .unwrap();
        let actual_gradient = base.grad().unwrap().to_vec::<C64>().unwrap();

        for (ours, native) in [(actual, forward), (actual_gradient, gradient)] {
            assert_eq!(ours.len(), 1);
            assert_eq!(native.len(), 8);

            let ours = ours.into_iter().flat_map(|value| [value.re, value.im]);
            let native = native
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word));

            for (ours, native) in ours.zip(native) {
                assert!(
                    ours.to_bits() == native.to_bits() || (ours.is_nan() && native.is_nan()),
                    "{exponent:?}: {ours:?} vs {native:?}"
                );
            }
        }
    }
}

#[test]
fn integer_power_scalar_keeps_odd_exponents_beyond_f64_precision() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let input = packed("i64", &[-1, 0, 1]);

    for exponent in [(1i64 << 53) + 1, i64::MAX] {
        let attributes = [exponent.to_le_bytes().as_slice(), &[1]].concat();

        let (code, bytes) = run_typed_in(
            &context,
            (
                RecipeId::PowScalar,
                std::slice::from_ref(&input),
                &attributes,
            ),
        )
        .unwrap();

        assert_eq!(code, FixtureDtype::named("i64").unwrap().code);
        let expected: Vec<_> = [-1i64, 0, 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();

        assert_eq!(bytes, expected);
    }
}

#[test]
fn integral_and_bool_scalar_recipes_match_candidate_dtypes_and_exact_values() {
    use train_station::Tensor;
    use train_station::tensor::ScalarRhs;

    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let mut observed = 0;

    for dtype in ["i64", "u8"] {
        let input = packed(dtype, &[0, 1, 7]);
        let candidate = if dtype == "i64" {
            Tensor::from_slice(&[0i64, 1, 7]).unwrap()
        } else {
            Tensor::from_slice(&[0u8, 1, 7]).unwrap()
        };

        for scalar in [ScalarRhs::Int(2), ScalarRhs::Bool(true)] {
            let attributes = match scalar {
                ScalarRhs::Int(value) => [value.to_le_bytes().as_slice(), &[1]].concat(),
                ScalarRhs::Bool(value) => vec![u8::from(value), 2],
                _ => unreachable!(),
            };

            for recipe in [
                RecipeId::Add,
                RecipeId::Sub,
                RecipeId::Mul,
                RecipeId::Div,
                RecipeId::Remainder,
                RecipeId::Fmod,
            ] {
                let native = run_typed_in(
                    &context,
                    (recipe, std::slice::from_ref(&input), &attributes),
                );
                let actual = match recipe {
                    RecipeId::Add => candidate.add_scalar(scalar),
                    RecipeId::Sub => candidate.sub_scalar(scalar),
                    RecipeId::Mul => candidate.mul_scalar(scalar),
                    RecipeId::Div => candidate.div_scalar(scalar),
                    RecipeId::Remainder => candidate.remainder_scalar(scalar),
                    RecipeId::Fmod => candidate.fmod_scalar(scalar),
                    _ => unreachable!(),
                };

                if recipe == RecipeId::Sub && matches!(scalar, ScalarRhs::Bool(_)) {
                    assert!(native.is_err());
                    assert_eq!(
                        actual.err().unwrap().kind(),
                        train_station::ErrorKind::Dtype
                    );
                } else {
                    let (code, bytes) = native.unwrap();
                    let actual = actual.unwrap();
                    let result_dtype = if recipe == RecipeId::Div {
                        "f32"
                    } else {
                        dtype
                    };

                    assert_eq!(code, FixtureDtype::named(result_dtype).unwrap().code);
                    assert_eq!(actual.dtype().name(), result_dtype);

                    let expected: Vec<u8> = match result_dtype {
                        "f32" => actual
                            .to_vec::<f32>()
                            .unwrap()
                            .into_iter()
                            .flat_map(f32::to_le_bytes)
                            .collect(),
                        "i64" => actual
                            .to_vec::<i64>()
                            .unwrap()
                            .into_iter()
                            .flat_map(i64::to_le_bytes)
                            .collect(),
                        _ => actual.to_vec::<u8>().unwrap(),
                    };

                    assert_eq!(bytes, expected, "{dtype} {recipe:?} {scalar:?}");
                }

                observed += 1;
            }
        }
    }

    assert_eq!(observed, 24);
}

fn input(dtype: &str) -> Packed {
    let entry = FixtureDtype::named(dtype).unwrap();
    Packed {
        code: entry.code,
        shape: vec![3],
        strides: vec![entry.width as i64],
        bytes: [0.0f64, 1.0, 2.0]
            .into_iter()
            .flat_map(|value| {
                let wide = [value.to_le_bytes(), 0.0f64.to_le_bytes()].concat();
                if dtype == "c128" {
                    wide
                } else if let Some(target) = C128Target::ALL
                    .into_iter()
                    .find(|target| target.name() == dtype)
                {
                    target.convert(&wide)
                } else {
                    verdict(
                        numeric("f64"),
                        numeric_or_half(dtype),
                        Mode::Truncate,
                        &value.to_le_bytes(),
                    )
                    .unwrap()
                }
            })
            .collect(),
    }
}

#[test]
fn exact_f64_scalar_overloads_probe_every_native_input_dtype_and_seeded_adjoint() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let attributes = 2.0f64.to_le_bytes();
    let mut observed = 0;

    for (name, recipe) in [
        ("add_scalar", RecipeId::Add),
        ("sub_scalar", RecipeId::Sub),
        ("mul_scalar", RecipeId::Mul),
        ("div_scalar", RecipeId::Div),
        ("remainder_scalar", RecipeId::Remainder),
        ("fmod_scalar", RecipeId::Fmod),
    ] {
        for dtype in FIXTURE_DTYPES
            .iter()
            .filter(|dtype| !matches!(dtype.name, "i128" | "u128"))
        {
            let input = input(dtype.name);
            let result = run_typed_in(
                &context,
                (recipe, std::slice::from_ref(&input), &attributes),
            );
            let refused = (name == "sub_scalar" && dtype.name == "bool")
                || (matches!(name, "remainder_scalar" | "fmod_scalar")
                    && matches!(dtype.name, "c64" | "c128"));

            if refused {
                assert!(result.is_err(), "{name} {}", dtype.name);
            } else {
                let (code, _) =
                    result.unwrap_or_else(|error| panic!("{name} {}: {error}", dtype.name));
                let floating =
                    matches!(dtype.name, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128");

                assert_eq!(
                    code,
                    if floating {
                        dtype.code
                    } else {
                        FixtureDtype::named("f32").unwrap().code
                    },
                    "{name} {}",
                    dtype.name
                );

                if floating {
                    let seed = self::input(dtype.name);
                    run_vjp_in(
                        &context,
                        (recipe, std::slice::from_ref(&input), &attributes),
                        (&[true], &seed),
                    )
                    .unwrap_or_else(|error| panic!("{name} {} VJP: {error}", dtype.name));
                }
            }

            observed += 1;
        }
    }

    assert_eq!(observed, 90);
}
