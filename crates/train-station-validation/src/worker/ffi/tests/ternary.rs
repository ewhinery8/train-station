//! Exact scalar-overload dtype acceptance and seeded, selectively requested native VJPs.

use super::super::{ConfigurationDescriptor, NativeContext};
use crate::ValidationErrorKind;
use crate::correctness::oracle::int_cast::{Mode, numeric, verdict};
use crate::correctness::oracle::int_cast_c128::C128Target;
use crate::correctness::oracle::int_cast_f16::numeric_or_half;
use crate::fixture::{FIXTURE_DTYPES, FixtureDtype};
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, run_shaped_in, run_vjp_in};

fn encode(dtype: &str, value: (f64, f64)) -> Vec<u8> {
    let wide = [value.0.to_le_bytes(), value.1.to_le_bytes()].concat();

    if dtype == "c128" {
        return wide;
    }

    if let Some(target) = C128Target::ALL
        .into_iter()
        .find(|target| target.name() == dtype)
    {
        return target.convert(&wide);
    }

    verdict(
        numeric("f64"),
        numeric_or_half(dtype),
        Mode::Truncate,
        &value.0.to_le_bytes(),
    )
    .unwrap()
}

fn packed(dtype: FixtureDtype, seeded: bool) -> Packed {
    Packed {
        code: dtype.code,
        shape: vec![4],
        strides: vec![dtype.width as i64],
        bytes: (0..4)
            .flat_map(|index| {
                encode(
                    dtype.name,
                    if seeded {
                        (
                            [0.25, -0.5, 0.75, -1.0][index],
                            if dtype.name.starts_with('c') {
                                [0.5, 0.25, -0.25, 0.75][index]
                            } else {
                                0.0
                            },
                        )
                    } else {
                        (1.0, 0.0)
                    },
                )
            })
            .collect(),
    }
}

#[test]
fn optimizer_arithmetic_native_domains_and_nonuniform_requested_vjps_are_concrete() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let mut accepted = 0;
    let mut refused = 0;
    let mut gradients = 0;

    for (family, recipe, arity) in [
        ("lerp", RecipeId::Lerp, 2),
        ("addcmul", RecipeId::Addcmul, 3),
        ("addcdiv", RecipeId::Addcdiv, 3),
    ] {
        for dtype in FIXTURE_DTYPES
            .into_iter()
            .filter(|dtype| !matches!(dtype.name, "i128" | "u128"))
        {
            let floating = matches!(dtype.name, "f32" | "f64" | "f16" | "bf16" | "c64" | "c128");
            let answers = floating
                || (family == "addcmul"
                    && matches!(dtype.name, "i8" | "u8" | "i16" | "i32" | "i64"));
            let inputs: Vec<_> = (0..arity).map(|_| packed(dtype, false)).collect();
            let actual = run_shaped_in(&context, (recipe, &inputs, &[]));

            if !answers {
                let Err(error) = actual else {
                    panic!("native domain refusal");
                };
                assert_eq!(
                    error.kind(),
                    ValidationErrorKind::Operation,
                    "{family}/{}: {error:?}",
                    dtype.name
                );
                assert_eq!(
                    error.operation_kind(),
                    Some(train_station::ErrorKind::Dtype),
                    "{family}/{}: {error:?}",
                    dtype.name
                );
                refused += 1;
                continue;
            }

            let (code, shape, bytes) = actual.unwrap();
            assert_eq!(code, dtype.code, "{family}/{}", dtype.name);
            assert_eq!(shape, [4]);
            assert_eq!(bytes.len(), 4 * dtype.width);
            accepted += 1;

            if floating {
                let seed = packed(dtype, true);
                run_vjp_in(
                    &context,
                    (recipe, &inputs, &[]),
                    (&vec![true; arity], &seed),
                )
                .unwrap();
                gradients += 1;

                for requested in 0..arity {
                    let tracked: Vec<_> = (0..arity).map(|slot| slot == requested).collect();
                    run_vjp_in(&context, (recipe, &inputs, &[]), (&tracked, &seed)).unwrap();
                    gradients += 1;
                }
            }
        }
    }

    assert_eq!((accepted, refused, gradients), (23, 22, 66));
}
