//! R03.03b02b: in-place `div_` on a real float target (F32 and F64, and the permission matrix of
//! the half targets) against LibTorch 2.14's `canCast` rule (native probe
//! `r03-03b02b-probe.cpp`): the quotient is computed in the promoted dtype and rounds once into
//! the target, so a wider real float or any integer or Bool source is accepted and a complex
//! source is refused. The handle never expands, never changes dtype, keeps its value when the
//! call fails, and a zero divisor publishes the IEEE quotient. An integer or Bool target keeps
//! its refusal (its timing is the integer row of `div_`).
#![allow(clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE, no_grad,
};

/// The probe covers the half targets too: they follow the same rule (b02c owns their other rows).
const TARGETS: [&Dtype; 4] = [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE];
const SOURCES: [&Dtype; 12] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
    &I64_DTYPE,
    &I32_DTYPE,
    &I16_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &BOOL_DTYPE,
];

fn converted(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn read(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

/// `value` rounded to `dtype` (ties to even), read back as an `f64`.
fn rounded(value: f64, dtype: &Dtype) -> f64 {
    read(&converted(&[value], &[1], dtype))[0]
}

/// The 12 sources by 4 targets by dimensioned and rank-zero matrix of the probe: complex is
/// refused, every other source is accepted and gives the quotient computed in the wider dtype.
#[test]
fn the_permission_matrix_matches_libtorch_can_cast() {
    for target_dtype in TARGETS {
        for source_dtype in SOURCES {
            for is_rank_zero in [false, true] {
                let target_values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
                let mut target = converted(&target_values, &[2, 3], target_dtype);
                // Bool holds only 0 and 1 under the exact cast; 1 keeps the divisor nonzero.
                let is_bool = source_dtype.identity() == BOOL_DTYPE.identity();
                let source = match (is_rank_zero, is_bool) {
                    (true, false) => converted(&[2.0], &[], source_dtype),
                    (true, true) => converted(&[1.0], &[], source_dtype),
                    (false, false) => converted(&[2.0, 1.0, 3.0], &[3], source_dtype),
                    (false, true) => converted(&[1.0, 1.0, 1.0], &[3], source_dtype),
                };
                let label = format!(
                    "target {} source {} rank zero {is_rank_zero}",
                    target_dtype.name(),
                    source_dtype.name()
                );
                let source_values = read(&source);
                let outcome = target.div_(&source);
                assert_eq!(
                    target.dtype().identity(),
                    target_dtype.identity(),
                    "{label}"
                );
                if source_dtype.caps().complex {
                    assert_eq!(
                        outcome.expect_err(&label).kind(),
                        ErrorKind::Dtype,
                        "{label}"
                    );
                    assert_eq!(read(&target), target_values, "{label}: target unchanged");
                    continue;
                }
                outcome.expect(&label);
                let wanted: Vec<f64> = target_values
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| {
                        rounded(
                            value / source_values[index % source_values.len()],
                            target_dtype,
                        )
                    })
                    .collect();
                assert_eq!(read(&target), wanted, "{label}");
            }
        }
    }
}

/// The quotient is computed in F64 and rounds once into the F32 target: `1 / (1 - 2^-24 + 2^-40)`
/// is just below the tie `1 + 2^-24` and rounds to `1`, while an F64 source narrowed to F32
/// first (`1 - 2^-24`) would give a quotient above the tie and round up to `1 + 2^-23`.
#[test]
fn an_f64_source_divides_in_f64_and_rounds_once_into_an_f32_target() {
    let source_value = 1.0_f64 - 2.0_f64.powi(-24) + 2.0_f64.powi(-40);
    let mut target = Tensor::from_slice(&[1.0_f32]).unwrap();
    target
        .div_(&Tensor::from_slice(&[source_value]).unwrap())
        .unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0]);
}

/// A quotient above the target's range rounds to infinity in the F32 target, as in LibTorch's F64
/// computation followed by the output cast.
#[test]
fn an_f64_quotient_beyond_the_f32_range_becomes_infinity() {
    let mut target = Tensor::from_slice(&[f32::MAX, -f32::MAX]).unwrap();
    target
        .div_(&Tensor::from_slice(&[0.5_f64, 0.5]).unwrap())
        .unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [f32::INFINITY, f32::NEG_INFINITY]
    );
}

/// A zero divisor (either sign) is no error: the quotient is `+-inf` or NaN for an F32 source, an
/// F64 source rounded once and an F64 target, and an alias made before the update keeps the
/// previous snapshot.
#[test]
fn a_zero_divisor_publishes_the_ieee_quotient() {
    let numerators = [1.0_f64, -1.0, 0.0, 1.0];
    let divisors = [0.0_f64, 0.0, 0.0, -0.0];
    for target_dtype in TARGETS {
        for source_dtype in [&F32_DTYPE, &F64_DTYPE] {
            let mut target = converted(&numerators, &[4], target_dtype);
            let alias = target.clone();
            target
                .div_(&converted(&divisors, &[4], source_dtype))
                .unwrap();
            let got = read(&target);
            let label = format!(
                "target {} source {}",
                target_dtype.name(),
                source_dtype.name()
            );
            assert_eq!(got[0], f64::INFINITY, "{label}");
            assert_eq!(got[1], f64::NEG_INFINITY, "{label}");
            assert!(got[2].is_nan(), "{label}");
            assert_eq!(got[3], f64::NEG_INFINITY, "{label}");
            assert_eq!(
                read(&alias),
                numerators,
                "{label}: the alias keeps its snapshot"
            );
        }
    }
}

/// The handle never expands: a larger broadcast shape or a higher rank is a shape error and the
/// target keeps its value, for every real float target.
#[test]
fn the_destination_never_expands() {
    for target_dtype in TARGETS {
        let cases: [(&[usize], &[usize]); 3] = [(&[1, 3], &[2, 3]), (&[3], &[2, 3]), (&[], &[1])];
        for (target_shape, source_shape) in cases {
            let count: usize = target_shape.iter().product();
            let target_values = vec![1.0; count];
            let mut target = converted(&target_values, target_shape, target_dtype);
            let source_count: usize = source_shape.iter().product();
            let source = converted(&vec![2.0; source_count], source_shape, target_dtype);
            let error = target
                .div_(&source)
                .expect_err("an expanding in-place update");
            assert_eq!(error.kind(), ErrorKind::Shape, "{target_shape:?}");
            assert_eq!(target.shape(), target_shape);
            assert_eq!(read(&target), target_values);
        }
    }
}

/// A view handle rebinds to the new value and the base keeps its old one (LibTorch writes
/// through; the snapshot ownership guarantee is preserved and recorded as a difference).
#[test]
fn a_view_rebinds_and_the_base_keeps_its_value() {
    for target_dtype in TARGETS {
        let base = converted(&[1.0, 2.0, 3.0, 4.0], &[2, 2], target_dtype);
        let mut view = base.transpose(0, 1).unwrap();
        let source = converted(&[10.0, 20.0, 30.0, 40.0], &[2, 2], target_dtype);
        view.div_(&source).unwrap();
        assert_eq!(read(&base), [1.0, 2.0, 3.0, 4.0], "{}", target_dtype.name());
        let wanted: Vec<f64> = [(1.0, 10.0), (3.0, 20.0), (2.0, 30.0), (4.0, 40.0)]
            .iter()
            .map(|&(numerator, divisor)| rounded(numerator / divisor, target_dtype))
            .collect();
        assert_eq!(
            read(&view.contiguous().unwrap()),
            wanted,
            "{}",
            target_dtype.name()
        );
    }
}

/// A tracked leaf refuses the update while gradients record and accepts it under `no_grad`, as
/// LibTorch does; the refused call changes nothing.
#[test]
fn a_tracked_leaf_is_refused_unless_gradients_are_off() {
    let mut leaf = Tensor::from_slice(&[1.0_f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let source = Tensor::from_slice(&[4.0_f64, 8.0]).unwrap();
    let error = leaf.div_(&source).expect_err("a tracked leaf");
    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    {
        let _guard = no_grad();
        leaf.div_(&source).unwrap();
    }
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [0.25, 0.25]);
}

/// A refused dtype or a failed shape leaves the gradient state of a tracked non-leaf and its leaf
/// as it was: the later backward pass sees the original graph.
#[test]
fn a_failed_update_leaves_the_gradient_state_unchanged() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[1.0_f32, 2.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(3.0_f32)?)?;
    let complex = converted(&[1.0, 1.0], &[2], &C64_DTYPE);
    let wide = Tensor::from_slice(&[1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0])?.reshape(&[3, 2])?;
    assert_eq!(
        tracked.div_(&complex).expect_err("complex").kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        tracked.div_(&wide).expect_err("expansion").kind(),
        ErrorKind::Shape
    );
    tracked.sum()?.backward()?;
    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [3.0, 3.0]
    );
    Ok(())
}

/// A widening in-place division of a tracked F32 value sends each source its gradient in its own
/// dtype: the F64 divisor an F64 gradient `-t / w^2`, the F32 target the chain `2 / w`.
#[test]
fn a_widening_update_keeps_each_gradient_in_its_own_dtype() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[1.5_f32, -2.0])?.requires_grad(true)?;
    let wide = Tensor::from_slice(&[0.5_f64, 4.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(2.0_f32)?)?;
    tracked.div_(&wide)?;
    assert_eq!(tracked.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(tracked.to_vec::<f32>()?, [6.0, -1.0]);
    tracked.sum()?.backward()?;

    let leaf_grad = leaf.grad().expect("leaf gradient");
    let wide_grad = wide.grad().expect("wide gradient");
    assert_eq!(leaf_grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(wide_grad.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(leaf_grad.to_vec::<f32>()?, [4.0, 0.5]);
    assert_eq!(wide_grad.to_vec::<f64>()?, [-12.0, 0.25]);
    Ok(())
}

/// The value another operation saved is the one from before the in-place update: the handle
/// rebinds, so `y = w * c` still differentiates against the old `w`.
#[test]
fn a_saved_value_keeps_its_generation_across_an_update() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[2.0_f32, 5.0])?.requires_grad(true)?;
    let mut live = leaf.mul(&Tensor::scalar(1.0_f32)?)?;
    let factor = Tensor::from_slice(&[7.0_f32, 11.0])?.requires_grad(true)?;
    let product = live.mul(&factor)?;
    live.div_(&Tensor::from_slice(&[100.0_f64, 100.0])?)?;
    product.sum()?.backward()?;
    assert_eq!(
        factor.grad().expect("factor gradient").to_vec::<f32>()?,
        [2.0, 5.0]
    );
    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [7.0, 11.0]
    );
    Ok(())
}

/// An integer or Bool target stays refused with a dtype error and keeps its value: the quotient
/// is a float, which ATen's `canCast` refuses. The timing of that refusal (before or after the
/// quotient is evaluated) is the integer row of `div_`, not asserted here.
#[test]
fn an_integer_or_bool_target_keeps_its_refusal() {
    for target_dtype in [&I32_DTYPE, &I64_DTYPE, &U8_DTYPE, &BOOL_DTYPE] {
        for source_dtype in [&I32_DTYPE, &I64_DTYPE, &F32_DTYPE, &F64_DTYPE] {
            let mut target = converted(&[1.0, 1.0], &[2], target_dtype);
            let source = converted(&[1.0, 1.0], &[2], source_dtype);
            let label = format!(
                "target {} source {}",
                target_dtype.name(),
                source_dtype.name()
            );
            let error = target.div_(&source).expect_err(&label);
            assert_eq!(error.kind(), ErrorKind::Dtype, "{label}");
            assert_eq!(read(&target), [1.0, 1.0], "{label}");
        }
    }
}
