//! The in-place `div_` form: one rounding, failed calls and the in-place state rules.

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, ErrorKind, F16_DTYPE, Tensor, TensorError, no_grad,
};

use crate::common::{HALVES, bits, f32_values, half, is_f16, pairs, staged};

/// `div_` equals the out-of-place half result and the staged F32 expectation bit for bit over
/// every pair of IEEE classes (so every zero divisor, `0 / 0`, infinity over infinity and NaN),
/// for a same-half, the other-half and a rank-zero F32 source; the alias taken before the call
/// keeps its bits and the handle keeps dtype and shape.
#[test]
fn an_in_place_division_rounds_the_f32_quotient_once_over_every_ieee_class() {
    for dtype in HALVES {
        let other = if is_f16(dtype) {
            &BF16_DTYPE
        } else {
            &F16_DTYPE
        };
        let (first, second) = pairs(dtype);
        let sources = [
            second.clone(),
            second.cast(other).unwrap(),
            Tensor::scalar(0.1_f32).unwrap(),
            Tensor::scalar(0.0_f32).unwrap(),
        ];

        for source in &sources {
            let mut target = first.clone();
            let alias = first.clone();
            target.div_(source).unwrap();

            assert_eq!(target.dtype().identity(), dtype.identity());
            assert_eq!(target.shape(), first.shape());
            assert_eq!(bits(&alias), bits(&first));
            assert_eq!(
                bits(&target),
                bits(&staged(&first, source, dtype)),
                "{}/{}/{:?}",
                dtype.name(),
                source.dtype().name(),
                source.shape()
            );

            if source.dtype().identity() == dtype.identity() {
                assert_eq!(bits(&target), bits(&first.div(source).unwrap()));
            }
        }
    }
}

/// A call that cannot run (the target never expands, a complex source) leaves the handle, its
/// alias and a tracked graph as they were, and the handle serves the next call. A Bool divisor
/// is accepted.
#[test]
fn a_failed_division_keeps_the_handle_aliases_and_gradients() -> Result<(), TensorError> {
    for dtype in HALVES {
        let mut target = half(&[1.5, -2.0, 3.0], &[3], dtype);
        let alias = target.clone();
        let before = bits(&target);
        let wide = half(&[1.0; 6], &[2, 3], dtype);
        let complex = Tensor::from_slice(&[1.0_f32, 1.0, 1.0])?.cast(&C64_DTYPE)?;
        let boolean = Tensor::from_slice(&[1.0_f32, 1.0, 1.0])?.cast(&BOOL_DTYPE)?;

        assert_eq!(target.div_(&wide).unwrap_err().kind(), ErrorKind::Shape);
        assert_eq!(target.div_(&complex).unwrap_err().kind(), ErrorKind::Dtype);
        assert_eq!(bits(&target), before);
        assert_eq!(bits(&alias), before);
        target.div_(&boolean)?;
        assert_eq!(f32_values(&target), [1.5, -2.0, 3.0], "{}", dtype.name());

        let leaf = half(&[1.0, 2.0], &[2], dtype).requires_grad(true)?;
        let mut tracked = leaf.mul(&half(&[3.0], &[], dtype))?;
        assert_eq!(tracked.div_(&complex).unwrap_err().kind(), ErrorKind::Shape);
        let fitting = Tensor::from_slice(&[1.0_f32, 1.0])?.cast(&C64_DTYPE)?;
        assert_eq!(tracked.div_(&fitting).unwrap_err().kind(), ErrorKind::Dtype);
        assert_eq!(tracked.div_(&wide).unwrap_err().kind(), ErrorKind::Shape);

        tracked.sum()?.backward()?;
        let grad = leaf.grad().expect("leaf gradient");
        assert_eq!(grad.dtype().identity(), dtype.identity());
        assert_eq!(f32_values(&grad), [3.0, 3.0]);
    }
    Ok(())
}

/// A tracked half leaf refuses the update while gradients record and accepts it under `no_grad`;
/// the refused call changes nothing; a value another operation saved keeps the generation from
/// before an update of its source handle.
#[test]
fn a_tracked_leaf_and_a_saved_generation_follow_the_in_place_state_rules() -> Result<(), TensorError>
{
    for dtype in HALVES {
        let mut leaf = half(&[1.0, 2.0], &[2], dtype).requires_grad(true)?;
        let source = half(&[4.0, 0.5], &[2], dtype);
        assert_eq!(leaf.div_(&source).unwrap_err().kind(), ErrorKind::Gradient);
        assert_eq!(f32_values(&leaf), [1.0, 2.0]);

        {
            let _guard = no_grad();
            leaf.div_(&source)?;
        }

        let wanted = staged(&half(&[1.0, 2.0], &[2], dtype), &source, dtype);
        assert_eq!(bits(&leaf), bits(&wanted));

        // The product saves the live value `[2, 5]` before the update; the update must not
        // change what the backward pass reads.
        let leaf = half(&[2.0, 5.0], &[2], dtype).requires_grad(true)?;
        let mut live = leaf.mul(&half(&[1.0], &[], dtype))?;
        let factor = half(&[8.0, 16.0], &[2], dtype).requires_grad(true)?;
        let quotient = live.div(&factor)?;
        live.div_(&half(&[100.0, 100.0], &[2], dtype))?;
        quotient.sum()?.backward()?;

        // d/da (a / b) = 1 / b and d/db = -a / b^2, from the generation before the update.
        assert_eq!(f32_values(&leaf.grad().expect("leaf")), [0.125, 0.0625]);
        assert_eq!(
            f32_values(&factor.grad().expect("factor")),
            [-2.0 / 64.0, -5.0 / 256.0]
        );
    }
    Ok(())
}
