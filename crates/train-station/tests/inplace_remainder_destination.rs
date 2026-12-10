//! R03.03b04b: in-place `remainder_` on a real float target (F32 and F64, and the permission
//! matrix of the half targets) against LibTorch 2.14's `canCast` rule (native probe
//! `r03-03b04b-probe.cpp`): the floor remainder is computed in the promoted dtype and rounds once
//! into the target, so a wider real float or any integer or Bool source is accepted and a complex
//! source is refused. The handle never expands, never changes dtype, keeps its value when the
//! call fails, and a zero divisor publishes NaN. Integer and Bool targets are the integer row of
//! `remainder_` (b04d) and are not asserted here.
#![allow(clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE, no_grad,
};

/// The probe covers the half targets too: they follow the same rule (b03c owns their other rows).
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

/// The floor remainder of `numerator` by `divisor` in `f64`: the sign of the divisor.
fn floor_remainder(numerator: f64, divisor: f64) -> f64 {
    let modulus = numerator % divisor;
    if modulus != 0.0 && (divisor < 0.0) != (modulus < 0.0) {
        modulus + divisor
    } else {
        modulus
    }
}

/// `value` rounded to `dtype` (ties to even), read back as an `f64`.
fn rounded(value: f64, dtype: &Dtype) -> f64 {
    read(&converted(&[value], &[1], dtype))[0]
}

/// The 12 sources by 4 targets by dimensioned and rank-zero matrix of the probe (96 cells):
/// complex is refused, every other source is accepted and gives the floor remainder, which rounds
/// into the target. The operands are exact in every dtype, so the host remainder is the oracle;
/// the negative targets check the sign of the divisor.
#[test]
fn the_permission_matrix_matches_libtorch_can_cast() {
    for target_dtype in TARGETS {
        for source_dtype in SOURCES {
            for is_rank_zero in [false, true] {
                let target_values = [7.0, -7.0, 9.0, -10.0, 11.0, -13.0];
                let mut target = converted(&target_values, &[2, 3], target_dtype);
                // Bool holds only 0 and 1 under the exact cast; 1 keeps the divisor nonzero.
                let is_bool = source_dtype.identity() == BOOL_DTYPE.identity();
                let source = match (is_rank_zero, is_bool) {
                    (true, false) => converted(&[2.0], &[], source_dtype),
                    (true, true) => converted(&[1.0], &[], source_dtype),
                    (false, false) => converted(&[2.0, 3.0, 4.0], &[3], source_dtype),
                    (false, true) => converted(&[1.0, 1.0, 1.0], &[3], source_dtype),
                };
                let label = format!(
                    "target {} source {} rank zero {is_rank_zero}",
                    target_dtype.name(),
                    source_dtype.name()
                );
                let source_values = read(&source);
                let outcome = target.remainder_(&source);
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
                            floor_remainder(value, source_values[index % source_values.len()]),
                            target_dtype,
                        )
                    })
                    .collect();
                assert_eq!(read(&target), wanted, "{label}");
            }
        }
    }
}

/// The remainder takes the sign of the divisor, and a divisor of the other sign than the
/// modulus moves it onto the divisor, in every real float target (the probe's 7, -7 over 3, -3).
#[test]
fn the_result_takes_the_sign_of_the_divisor() {
    for target_dtype in TARGETS {
        let mut target = converted(&[7.0, -7.0, 7.0, -7.0], &[4], target_dtype);
        target
            .remainder_(&converted(&[3.0, 3.0, -3.0, -3.0], &[4], target_dtype))
            .unwrap();
        assert_eq!(
            read(&target),
            [1.0, 2.0, -2.0, -1.0],
            "{}",
            target_dtype.name()
        );
    }
    let mut half = converted(&[7.0, -7.0], &[2], &F16_DTYPE);
    half.remainder_(&converted(&[3.0, 3.0], &[2], &F64_DTYPE))
        .unwrap();
    assert_eq!(read(&half), [1.0, 2.0]);
}

/// The remainder is computed in F64 before the one rounding into the F32 target:
/// `3 % (1 + 2^-30)` is `1 - 2^-29`, which rounds to `1`, and `-3 % (1 + 2^-30)` is `3 * 2^-30`,
/// where an F64 source narrowed to F32 first (`1 + 2^-30` rounds to `1`) would give `0` for both.
#[test]
fn an_f64_source_computes_in_f64_before_it_rounds_into_an_f32_target() {
    let source_value = 1.0_f64 + 2.0_f64.powi(-30);
    let mut target = Tensor::from_slice(&[3.0_f32, -3.0]).unwrap();
    target
        .remainder_(&Tensor::from_slice(&[source_value, source_value]).unwrap())
        .unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [1.0, 3.0 * 2.0_f32.powi(-30)]
    );
}

/// Operands that are not exact in F32 take the F64 remainder and round once; a tiny negative
/// modulus rounds onto the divisor (`-1e-30 % 1 == 1`), an exact multiple keeps the dividend's
/// zero sign, and the divisors of the other sign give the probe's values.
#[test]
fn an_f64_remainder_rounds_once_and_keeps_the_zero_sign_and_the_tiny_modulus() {
    let mut target = Tensor::from_slice(&[100.0_f32, -100.0, 7.0, -7.0]).unwrap();
    let divisors = [0.3_f64, 0.3, -0.3, -0.3];
    target
        .remainder_(&Tensor::from_slice(&divisors).unwrap())
        .unwrap();
    let wanted: Vec<f32> = [100.0_f64, -100.0, 7.0, -7.0]
        .iter()
        .zip(divisors)
        .map(|(&value, divisor)| floor_remainder(value, divisor) as f32)
        .collect();
    assert_eq!(target.to_vec::<f32>().unwrap(), wanted);
    assert_eq!(wanted, [0.1_f32, 0.2, -0.2, -0.1]);

    let mut tiny = Tensor::from_slice(&[-1.0e-30_f32, 1.0e-30]).unwrap();
    tiny.remainder_(&Tensor::from_slice(&[1.0_f64, -1.0]).unwrap())
        .unwrap();
    assert_eq!(tiny.to_vec::<f32>().unwrap(), [1.0, -1.0]);

    let mut multiple = Tensor::from_slice(&[f32::MAX, -f32::MAX]).unwrap();
    multiple
        .remainder_(&Tensor::from_slice(&[0.5_f64, 0.5]).unwrap())
        .unwrap();
    let bits: Vec<u32> = multiple
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(bits, [0.0_f32.to_bits(), (-0.0_f32).to_bits()]);
}

/// A zero divisor (either sign) is no error and gives NaN whatever the dividend, an infinity
/// included, for an F32, an F64 and an integer source; an alias made before the update keeps the
/// previous snapshot.
#[test]
fn a_zero_divisor_publishes_nan() {
    let numerators = [1.0_f64, -1.0, 0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY];
    let divisors = [0.0_f64, 0.0, 0.0, -0.0, 0.0, -0.0];
    for target_dtype in TARGETS {
        for source_dtype in [&F32_DTYPE, &F64_DTYPE, &I64_DTYPE] {
            let mut target = converted(&numerators, &[6], target_dtype);
            let alias = target.clone();
            target
                .remainder_(&converted(&divisors, &[6], source_dtype))
                .unwrap();
            let label = format!(
                "target {} source {}",
                target_dtype.name(),
                source_dtype.name()
            );
            assert!(read(&target).iter().all(|value| value.is_nan()), "{label}");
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
            let target_values = vec![5.0; count];
            let mut target = converted(&target_values, target_shape, target_dtype);
            let source_count: usize = source_shape.iter().product();
            let source = converted(&vec![2.0; source_count], source_shape, target_dtype);
            let error = target
                .remainder_(&source)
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
        let base = converted(&[10.0, 20.0, 30.0, 40.0], &[2, 2], target_dtype);
        let mut view = base.transpose(0, 1).unwrap();
        let source = converted(&[3.0, 3.0, 3.0, 3.0], &[2, 2], target_dtype);
        view.remainder_(&source).unwrap();
        assert_eq!(
            read(&base),
            [10.0, 20.0, 30.0, 40.0],
            "{}",
            target_dtype.name()
        );
        assert_eq!(
            read(&view.contiguous().unwrap()),
            [1.0, 0.0, 2.0, 1.0],
            "{}",
            target_dtype.name()
        );
    }
}

/// A tracked leaf refuses the update while gradients record and accepts it under `no_grad`, as
/// LibTorch does; the refused call changes nothing.
#[test]
fn a_tracked_leaf_is_refused_unless_gradients_are_off() {
    let mut leaf = Tensor::from_slice(&[9.0_f32, 20.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let source = Tensor::from_slice(&[4.0_f64, 8.0]).unwrap();
    let error = leaf.remainder_(&source).expect_err("a tracked leaf");
    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [9.0, 20.0]);
    {
        let _guard = no_grad();
        leaf.remainder_(&source).unwrap();
    }
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 4.0]);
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
        tracked.remainder_(&complex).expect_err("complex").kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        tracked.remainder_(&wide).expect_err("expansion").kind(),
        ErrorKind::Shape
    );
    tracked.sum()?.backward()?;
    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [3.0, 3.0]
    );
    Ok(())
}

/// A widening in-place `remainder_` of a tracked F32 value sends the dividend the seed in the
/// target's dtype and the divisor `-seed * div_floor` in its own F64 dtype.
#[test]
fn a_widening_update_keeps_each_gradient_in_its_own_dtype() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[7.0_f32, -9.0])?.requires_grad(true)?;
    let wide = Tensor::from_slice(&[4.0_f64, 5.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(2.0_f32)?)?;
    tracked.remainder_(&wide)?;
    assert_eq!(tracked.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(tracked.to_vec::<f32>()?, [2.0, 2.0]);
    tracked.sum()?.backward()?;

    let leaf_grad = leaf.grad().expect("leaf gradient");
    let wide_grad = wide.grad().expect("wide gradient");
    assert_eq!(leaf_grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(wide_grad.dtype().identity(), F64_DTYPE.identity());
    // The dividend passes the seed through (times the factor 2); the divisor receives
    // `-floor(14 / 4) = -3` and `-floor(-18 / 5) = 4`.
    assert_eq!(leaf_grad.to_vec::<f32>()?, [2.0, 2.0]);
    assert_eq!(wide_grad.to_vec::<f64>()?, [-3.0, 4.0]);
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
    live.remainder_(&Tensor::from_slice(&[3.0_f64, 3.0])?)?;
    assert_eq!(live.to_vec::<f32>()?, [2.0, 2.0]);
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
