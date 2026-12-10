//! Refused dtypes and the in-place leaf and gradient state of the F32 operations.

use super::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, CastMode, CastOptions, Dtype, ErrorKind,
    F16_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE,
    U16_DTYPE, U32_DTYPE, U64_DTYPE, cases, gradient, no_grad, tensor, tracked,
};

fn other_dtypes() -> [&'static Dtype; 14] {
    [
        &BOOL_DTYPE,
        &U8_DTYPE,
        &I8_DTYPE,
        &I16_DTYPE,
        &I32_DTYPE,
        &I64_DTYPE,
        &U16_DTYPE,
        &U32_DTYPE,
        &U64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &F64_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ]
}

fn converted(dtype: &Dtype) -> Tensor {
    let truncate = CastOptions {
        mode: CastMode::Truncate,
    };
    tensor(&[1.0, 2.0, 3.0], &[3])
        .cast_with(dtype, truncate)
        .unwrap()
}

/// The ten F32-only operations refuse every other dtype as a dtype error, functional and in
/// place, and a refused update leaves the target as it was. `exp`, `exp2`, `expm1` (`exp_family_wide`) and `log`, `log2`, `log10`, `log1p`
/// (`log_family_wide`) also take F64, half, Bool and every integer; `abs`, `neg` and `sign` also take F64,
/// half and `i8` to `i64`, `u8` (`sign` Bool too); `square` also takes F64, half, complex, Bool (as
/// `i64`) and the same integers (`unary_int_wide` owns the integers). LibTorch accepts the rest except Bool for
/// `abs` and `neg`, and `u16`, `u32`, `u64` (the probe's `domains` rows), so each remaining
/// `exp*`/`log*` refusal here is a recorded domain gap, not a LibTorch error.
#[test]
fn unsupported_dtypes_are_refused_and_leave_the_target_whole() {
    for case in cases() {
        for dtype in other_dtypes() {
            let input = converted(dtype);
            let square_float = case.name == "square"
                && [&F16_DTYPE, &BF16_DTYPE, &F64_DTYPE, &C64_DTYPE, &C128_DTYPE]
                    .iter()
                    .any(|accepted| std::ptr::eq(*accepted, dtype));

            if square_float {
                assert!((case.apply)(&input).is_ok(), "square {dtype:?}");
                continue;
            }

            // R03.03c01a: abs, neg and sign take every real float (`abs_neg_sign_wide`).
            let real_float = ["abs", "neg", "sign"].contains(&case.name)
                && [&F16_DTYPE, &BF16_DTYPE, &F64_DTYPE]
                    .iter()
                    .any(|accepted| std::ptr::eq(*accepted, dtype));

            if real_float {
                assert!((case.apply)(&input).is_ok(), "{} {dtype:?}", case.name);
                continue;
            }

            // R03.03c01b: the integers of abs, neg, sign and square (`unary_int_wide`).
            let integer = ["abs", "neg", "sign", "square"].contains(&case.name)
                && ([&U8_DTYPE, &I8_DTYPE, &I16_DTYPE, &I32_DTYPE, &I64_DTYPE]
                    .iter()
                    .any(|accepted| std::ptr::eq(*accepted, dtype))
                    || (["sign", "square"].contains(&case.name)
                        && std::ptr::eq(&BOOL_DTYPE, dtype)));

            if integer {
                assert!((case.apply)(&input).is_ok(), "{} {dtype:?}", case.name);
                continue;
            }

            // R03.03c01c and c01d: exp, exp2, expm1, log, log2, log10 and log1p take every real
            // float and convert Bool and the integers to F32 (`exp_family_wide`,
            // `log_family_wide`). R03.03c01e: those seven, abs and neg also take C64 and C128
            // (`unary_complex`); only `sign` stays refused on complex.
            let is_complex = [&C64_DTYPE, &C128_DTYPE]
                .iter()
                .any(|complex| std::ptr::eq(*complex, dtype));
            let exponential = ["exp", "exp2", "expm1", "log", "log2", "log10", "log1p"]
                .contains(&case.name)
                && !is_complex;
            let complex_accepted = is_complex
                && [
                    "abs", "neg", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
                ]
                .contains(&case.name);

            if exponential || complex_accepted {
                assert!((case.apply)(&input).is_ok(), "{} {dtype:?}", case.name);
                continue;
            }

            assert_eq!(
                (case.apply)(&input).expect_err("functional").kind(),
                ErrorKind::Dtype,
                "{} {dtype:?}",
                case.name
            );

            let Some(in_place) = case.apply_in_place else {
                continue;
            };
            let mut target = converted(dtype);
            assert_eq!(
                in_place(&mut target).expect_err("in place").kind(),
                ErrorKind::Dtype,
                "{} {dtype:?} in place",
                case.name
            );

            assert_eq!(target.dtype().identity(), input.dtype().identity());
            assert_eq!(target.shape(), [3]);

            let wide = target.cast(&C128_DTYPE).unwrap();
            let reference = input.cast(&C128_DTYPE).unwrap();
            assert_eq!(
                format!("{:?}", wide.to_vec::<train_station::C128>().unwrap()),
                format!("{:?}", reference.to_vec::<train_station::C128>().unwrap()),
                "{} {dtype:?}: refused update changed the target",
                case.name
            );
        }
    }
}

/// A tracked leaf is refused for an in-place update (LibTorch: "a leaf Variable that requires grad
/// is being used in an in-place operation") and accepted under `no_grad`; a refused update of a
/// tracked value keeps its graph.
#[test]
fn in_place_leaf_and_refused_update_gradient_state() -> Result<(), TensorError> {
    for case in cases() {
        let name = case.name;
        let Some(in_place) = case.apply_in_place else {
            continue;
        };

        let mut leaf = tracked(&[0.5, 2.0], &[2]);
        assert_eq!(
            in_place(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{name}"
        );
        assert_eq!(leaf.to_vec::<f32>()?, [0.5, 2.0], "{name}");

        let wanted = (case.apply)(&tensor(&[0.5, 2.0], &[2]))?.to_vec::<f32>()?;
        {
            let _guard = no_grad();
            in_place(&mut leaf)?;
        }
        assert_eq!(leaf.to_vec::<f32>()?, wanted, "{name} no_grad");

        let source = tracked(&[0.5, 2.0], &[2]);
        let mut live = source.mul(&Tensor::scalar(1.0_f32)?)?;

        let mut unsigned = Tensor::from_slice(&[1_u16, 1])?;
        assert_eq!(
            in_place(&mut unsigned).err().map(|error| error.kind()),
            Some(ErrorKind::Dtype),
            "{name}"
        );

        in_place(&mut live)?;
        live.sum()?.backward()?;
        assert_eq!(gradient(&source).len(), 2, "{name}");
    }

    Ok(())
}
