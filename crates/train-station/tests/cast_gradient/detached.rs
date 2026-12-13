//! A cast to Bool or an integer is not differentiable: it records no edge, a backward pass
//! from it is refused, the source's gradient stays unpublished, and a conversion the mode
//! rejects fails when evaluated without publishing anything or disturbing the source.
use train_station::{
    BOOL_DTYPE, CastMode, CastOptions, Dtype, ErrorKind, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE,
    I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE,
    U128_DTYPE,
};

use super::{MODES, gradient, leaf, seeded};

/// Bool and the ten integer dtypes: every non-float target of an F32 source.
pub(super) const DETACHED: [&Dtype; 11] = [
    &BOOL_DTYPE,
    &I8_DTYPE,
    &I16_DTYPE,
    &I32_DTYPE,
    &I64_DTYPE,
    &I128_DTYPE,
    &U8_DTYPE,
    &U16_DTYPE,
    &U32_DTYPE,
    &U64_DTYPE,
    &U128_DTYPE,
];

/// The error kind of a backward pass from `output`, which must be refused.
pub(super) fn refusal(output: &Tensor) -> ErrorKind {
    match output.backward() {
        Err(error) => error.kind(),
        Ok(()) => panic!("backward from a detached result must be refused"),
    }
}

pub(super) fn convert(source: &Tensor, dtype: &Dtype, mode: CastMode) -> Tensor {
    source.cast_with(dtype, CastOptions { mode }).unwrap()
}

#[test]
fn the_target_list_is_complete() {
    let mut names: Vec<&str> = DETACHED.iter().map(|dtype| dtype.identity().name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 11);
}

#[test]
fn a_bool_or_integer_result_has_no_edge_and_refuses_backward() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        for mode in MODES {
            let base = leaf(&[1.0], &[]);
            let output = convert(&base, dtype, mode);
            assert_eq!(output.dtype().identity(), dtype.identity());
            // A node cannot drop its history, so this succeeds only for a result with no edge.
            assert!(
                output.clone().requires_grad(false).is_ok(),
                "{name} {mode:?} recorded a gradient edge"
            );
            assert_eq!(refusal(&output), ErrorKind::Gradient, "{name} {mode:?}");
            assert!(base.grad().is_none(), "{name} {mode:?}");
        }
    }
}

#[test]
fn a_float_computed_from_an_integer_result_has_no_path_to_the_source() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        let base = leaf(&[1.0], &[]);
        let back = convert(&base, dtype, CastMode::Saturate)
            .cast(&F32_DTYPE)
            .unwrap();
        assert_eq!(back.to_vec::<f32>().unwrap(), [1.0], "{name}");
        assert_eq!(refusal(&back), ErrorKind::Gradient, "{name}");
        assert!(base.grad().is_none(), "{name}");
    }
}

#[test]
fn a_rejected_conversion_fails_on_evaluation_and_leaves_the_source_untouched() {
    let rejects: [(&[f32], CastMode); 3] = [
        (&[2.0, 0.5, 1.0], CastMode::Exact),
        (&[2.0, f32::NAN, 1.0], CastMode::Truncate),
        (&[2.0, f32::INFINITY, 1.0], CastMode::Truncate),
    ];
    for dtype in DETACHED {
        let name = dtype.identity().name;
        for (values, mode) in rejects {
            // Bool accepts every Truncate input (it tests for nonzero), so only Exact rejects.
            if dtype.identity() == BOOL_DTYPE.identity() && mode == CastMode::Truncate {
                continue;
            }

            let base = leaf(values, &[3]);
            let output = convert(&base, dtype, mode);
            let Err(error) = output.eval() else {
                panic!("{name} {mode:?} must be rejected");
            };

            assert_eq!(error.kind(), ErrorKind::Execution, "{name} {mode:?}");
            let kept: Vec<u32> = base
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect();
            let sent: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
            assert_eq!(kept, sent, "{name} {mode:?}");
            assert!(base.grad().is_none(), "{name}");

            // The source still carries its gradient identity: a float cast from it works.
            let wide = base.cast(&F64_DTYPE).unwrap();
            seeded(&wide, Tensor::from_slice(&[1.0f64, 2.0, 3.0]).unwrap());
            assert_eq!(gradient(&base).len(), 3, "{name}");
        }
    }
}
