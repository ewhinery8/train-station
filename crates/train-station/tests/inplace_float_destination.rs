//! R03.03b01b: in-place `add_`, `sub_` and `mul_` on a real float target (F32 and F64, and the
//! permission matrix of the half targets) against LibTorch 2.14's
//! `canCast` rule (native probe `r03-03b01b-probe.cpp`): the operation computes in the promoted
//! dtype and the result is cast to the target, so a wider real float or any integer or Bool source
//! is accepted, a complex source is refused, and `sub_` refuses a Bool source. The handle never
//! expands, never changes dtype, and keeps its value when the call fails.
#![allow(clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE, no_grad,
};

/// The probe covers the half targets too: they follow the same rule (b01c owns their other rows).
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

#[derive(Clone, Copy, Debug)]
enum Update {
    Add,
    Sub,
    Mul,
}

impl Update {
    const ALL: [Update; 3] = [Update::Add, Update::Sub, Update::Mul];

    fn apply(self, target: &mut Tensor, source: &Tensor) -> Result<(), TensorError> {
        match self {
            Update::Add => target.add_(source),
            Update::Sub => target.sub_(source),
            Update::Mul => target.mul_(source),
        }
    }

    fn expected(self, target: f64, source: f64) -> f64 {
        match self {
            Update::Add => target + source,
            Update::Sub => target - source,
            Update::Mul => target * source,
        }
    }
}

fn converted(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn is_complex(dtype: &Dtype) -> bool {
    dtype.caps().complex
}

fn read(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

/// The 12 sources by 2 targets by 3 updates by dimensioned and rank-zero matrix of the probe:
/// complex is refused for every update, Bool is refused for `sub_` only, the rest are accepted
/// and give the value computed in the wider dtype.
#[test]
fn the_permission_matrix_matches_libtorch_can_cast() {
    for target_dtype in TARGETS {
        for source_dtype in SOURCES {
            for is_rank_zero in [false, true] {
                for update in Update::ALL {
                    let target_values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
                    let mut target = converted(&target_values, &[2, 3], target_dtype);
                    // Bool holds only 0 and 1 under the exact cast.
                    let is_bool = source_dtype.identity() == BOOL_DTYPE.identity();
                    let source = match (is_rank_zero, is_bool) {
                        (true, false) => converted(&[2.0], &[], source_dtype),
                        (true, true) => converted(&[1.0], &[], source_dtype),
                        (false, false) => converted(&[2.0, 1.0, 3.0], &[3], source_dtype),
                        (false, true) => converted(&[1.0, 0.0, 1.0], &[3], source_dtype),
                    };
                    let label = format!(
                        "{update:?} target {} source {} rank zero {is_rank_zero}",
                        target_dtype.name(),
                        source_dtype.name()
                    );
                    let source_values = read(&source);
                    let outcome = update.apply(&mut target, &source);
                    let refused = is_complex(source_dtype)
                        || (matches!(update, Update::Sub)
                            && source_dtype.identity() == BOOL_DTYPE.identity());

                    assert_eq!(
                        target.dtype().identity(),
                        target_dtype.identity(),
                        "{label}"
                    );
                    if refused {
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
                            let source_value = source_values[index % source_values.len()];
                            update.expected(value, source_value)
                        })
                        .collect();
                    assert_eq!(read(&target), wanted, "{label}");
                }
            }
        }
    }
}

/// The computation happens in F64 and rounds once into the F32 target: a source narrowed first
/// would lose the `2^-40` that breaks the tie at one half unit in the last place.
#[test]
fn an_f64_source_is_added_in_f64_and_rounded_once_into_an_f32_target() {
    let source_value = 2.0_f64.powi(-24) + 2.0_f64.powi(-40);
    let mut target = Tensor::from_slice(&[1.0_f32]).unwrap();
    target
        .add_(&Tensor::from_slice(&[source_value]).unwrap())
        .unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0 + 2.0_f32.powi(-23)]);

    let mut scaled = Tensor::from_slice(&[3.0_f32]).unwrap();
    scaled
        .mul_(&Tensor::from_slice(&[1.0_f64 + 2.0_f64.powi(-30)]).unwrap())
        .unwrap();
    assert_eq!(scaled.to_vec::<f32>().unwrap(), [3.0]);
}

/// A source above the target's range rounds to infinity in the F32 target, as in LibTorch's
/// F64 computation followed by the output cast.
#[test]
fn an_f64_result_beyond_the_f32_range_becomes_infinity() {
    let mut target = Tensor::from_slice(&[f32::MAX, -f32::MAX]).unwrap();
    target
        .add_(&Tensor::from_slice(&[f32::MAX as f64, -(f32::MAX as f64)]).unwrap())
        .unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [f32::INFINITY, f32::NEG_INFINITY]
    );
}

/// The handle never expands: a larger broadcast shape or a higher rank is a shape error and the
/// target keeps its value, for every update and both float targets.
#[test]
fn the_destination_never_expands() {
    for target_dtype in TARGETS {
        for update in Update::ALL {
            let cases: [(&[usize], &[usize]); 3] =
                [(&[1, 3], &[2, 3]), (&[3], &[2, 3]), (&[], &[1])];
            for (target_shape, source_shape) in cases {
                let count: usize = target_shape.iter().product();
                let target_values = vec![1.0; count];
                let mut target = converted(&target_values, target_shape, target_dtype);
                let source_count: usize = source_shape.iter().product();
                let source = converted(&vec![2.0; source_count], source_shape, target_dtype);
                let error = update
                    .apply(&mut target, &source)
                    .expect_err("an expanding in-place update");
                assert_eq!(
                    error.kind(),
                    ErrorKind::Shape,
                    "{update:?} {target_shape:?}"
                );
                assert_eq!(target.shape(), target_shape);
                assert_eq!(read(&target), target_values);
            }
        }
    }
}

/// A view handle rebinds to the new value and the base keeps its old one (LibTorch writes
/// through; the snapshot ownership guarantee is preserved and recorded as a difference).
#[test]
fn a_view_rebinds_and_the_base_keeps_its_value() {
    for target_dtype in TARGETS {
        for update in Update::ALL {
            let base = converted(&[1.0, 2.0, 3.0, 4.0], &[2, 2], target_dtype);
            let mut view = base.transpose(0, 1).unwrap();
            let source = converted(&[10.0, 20.0, 30.0, 40.0], &[2, 2], target_dtype);
            update.apply(&mut view, &source).unwrap();
            assert_eq!(read(&base), [1.0, 2.0, 3.0, 4.0], "{update:?}");
            let wanted = [
                update.expected(1.0, 10.0),
                update.expected(3.0, 20.0),
                update.expected(2.0, 30.0),
                update.expected(4.0, 40.0),
            ];
            assert_eq!(read(&view.contiguous().unwrap()), wanted, "{update:?}");
        }
    }
}

/// A tracked leaf refuses the update while gradients record and accepts it under `no_grad`,
/// as LibTorch does; the refused call changes nothing.
#[test]
fn a_tracked_leaf_is_refused_unless_gradients_are_off() {
    for update in Update::ALL {
        let mut leaf = Tensor::from_slice(&[1.0_f32, 2.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let source = Tensor::from_slice(&[3.0_f64, 4.0]).unwrap();
        let error = update
            .apply(&mut leaf, &source)
            .expect_err("a tracked leaf");
        assert_eq!(error.kind(), ErrorKind::Gradient, "{update:?}");
        assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);
        {
            let _guard = no_grad();
            update.apply(&mut leaf, &source).unwrap();
        }
        let wanted = [
            update.expected(1.0, 3.0) as f32,
            update.expected(2.0, 4.0) as f32,
        ];
        assert_eq!(leaf.to_vec::<f32>().unwrap(), wanted, "{update:?}");
    }
}

/// A refused dtype or a failed shape leaves the gradient state of a tracked non-leaf and its
/// leaf as it was: the later backward pass sees the original graph.
#[test]
fn a_failed_update_leaves_the_gradient_state_unchanged() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[1.0_f32, 2.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(3.0_f32)?)?;
    let complex = converted(&[1.0, 1.0], &[2], &C64_DTYPE);
    let wide = Tensor::from_slice(&[1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0])?.reshape(&[3, 2])?;
    assert_eq!(
        tracked.add_(&complex).expect_err("complex").kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        tracked.mul_(&wide).expect_err("expansion").kind(),
        ErrorKind::Shape
    );
    tracked.sum()?.backward()?;
    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [3.0, 3.0]
    );
    Ok(())
}

/// A widening in-place update of a tracked F32 value sends each source its gradient in its own
/// dtype: the F64 source an F64 gradient, the F32 target the original F32 chain.
#[test]
fn a_widening_update_keeps_each_gradient_in_its_own_dtype() -> Result<(), TensorError> {
    for update in Update::ALL {
        let leaf = Tensor::from_slice(&[1.5_f32, -2.0])?.requires_grad(true)?;
        let wide = Tensor::from_slice(&[0.5_f64, 4.0])?.requires_grad(true)?;
        let mut tracked = leaf.mul(&Tensor::scalar(2.0_f32)?)?;
        update.apply(&mut tracked, &wide)?;
        assert_eq!(tracked.dtype().identity(), F32_DTYPE.identity());
        tracked.sum()?.backward()?;

        let leaf_grad = leaf.grad().expect("leaf gradient");
        let wide_grad = wide.grad().expect("wide gradient");
        assert_eq!(leaf_grad.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(wide_grad.dtype().identity(), F64_DTYPE.identity());
        let (leaf_wanted, wide_wanted) = match update {
            Update::Add => ([2.0, 2.0], [1.0, 1.0]),
            Update::Sub => ([2.0, 2.0], [-1.0, -1.0]),
            Update::Mul => ([1.0, 8.0], [3.0, -4.0]),
        };
        assert_eq!(leaf_grad.to_vec::<f32>()?, leaf_wanted, "{update:?}");
        assert_eq!(wide_grad.to_vec::<f64>()?, wide_wanted, "{update:?}");
    }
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
    live.add_(&Tensor::from_slice(&[100.0_f64, 100.0])?)?;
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
