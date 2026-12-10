//! The in-place `add_`, `sub_` and `mul_` forms: one rounding, failed calls and state rules.

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, ErrorKind, F16_DTYPE, F32_DTYPE, Tensor, TensorError,
    no_grad,
};

use crate::common::{HALVES, Update, bits, half, is_f16, largest, pairs};

/// An in-place call equals the out-of-place half result and the staged F32 expectation bit for
/// bit over every pair of IEEE classes, for a same-half, the other-half and a rank-zero F32
/// source; the alias taken before the call keeps its bits and the handle keeps dtype and shape.
#[test]
fn an_in_place_update_rounds_the_promoted_result_once_over_every_ieee_class() {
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
        ];

        for update in Update::ALL {
            for source in &sources {
                let mut target = first.clone();
                let alias = first.clone();
                update.in_place(&mut target, source).unwrap();

                assert_eq!(target.dtype().identity(), dtype.identity());
                assert_eq!(target.shape(), first.shape());
                assert_eq!(bits(&alias), bits(&first), "{update:?}");
                assert_eq!(
                    bits(&target),
                    bits(&update.staged((&first, source), dtype)),
                    "{update:?}/{}/{}",
                    dtype.name(),
                    source.dtype().name()
                );
                if source.dtype().identity() == dtype.identity() {
                    assert_eq!(
                        bits(&target),
                        bits(&update.out_of_place(&first, source)),
                        "{update:?}"
                    );
                }
            }
        }
    }
}

/// The largest finite half plus half a unit in the last place overflows (the tie goes to the even
/// neighbour, infinity); a value just under rounds back to it; a product past the range is
/// infinite and a subnormal product underflows to a signed zero.
#[test]
fn rounding_at_the_overflow_and_underflow_boundaries() {
    for dtype in HALVES {
        let max = largest(dtype);
        let unit = if is_f16(dtype) {
            32.0
        } else {
            2.0_f32.powi(120)
        };
        let tiny = if is_f16(dtype) {
            2.0_f32.powi(-24)
        } else {
            2.0_f32.powi(-133)
        };

        let mut sums = half(&[max, max, -max, -max], &[4], dtype);
        let steps = half(
            &[
                unit / 2.0,
                0.75 * unit / 2.0,
                -unit / 2.0,
                -0.75 * unit / 2.0,
            ],
            &[4],
            dtype,
        );

        sums.add_(&steps).unwrap();
        assert_eq!(
            sums.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap(),
            [f32::INFINITY, max, f32::NEG_INFINITY, -max],
            "{}",
            dtype.name()
        );

        let mut products = half(&[max, -max, tiny, -tiny, 0.5 * max], &[5], dtype);
        let factors = half(&[2.0, 2.0, 0.25, 0.25, 4.0], &[5], dtype);
        products.mul_(&factors).unwrap();
        let wanted = products.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(wanted[..2], [f32::INFINITY, f32::NEG_INFINITY]);
        assert!(wanted[2] == 0.0 && wanted[2].is_sign_positive());
        assert!(wanted[3] == 0.0 && wanted[3].is_sign_negative());
        assert_eq!(wanted[4], f32::INFINITY);

        let mut cancel = half(&[tiny, -tiny, 0.0, -0.0], &[4], dtype);
        cancel
            .sub_(&half(&[tiny, -tiny, 0.0, 0.0], &[4], dtype))
            .unwrap();
        let signs: Vec<_> = cancel
            .cast(&F32_DTYPE)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| (*value == 0.0, value.is_sign_negative()))
            .collect();

        // `x - x` is `+0`, and `-0 - (+0)` is `-0`.
        assert_eq!(
            signs,
            [(true, false), (true, false), (true, false), (true, true)]
        );
    }
}

/// A call that cannot run (the target never expands, a complex source, a Bool subtraction)
/// leaves the handle, its alias and a tracked graph as they were, and the handle serves the next
/// call.
#[test]
fn a_failed_update_keeps_the_handle_aliases_and_gradients() -> Result<(), TensorError> {
    for dtype in HALVES {
        let mut target = half(&[1.5, -2.0, 3.0], &[3], dtype);
        let alias = target.clone();
        let before = bits(&target);
        let wide = half(&[1.0; 6], &[2, 3], dtype);
        let complex = Tensor::from_slice(&[1.0_f32, 1.0, 1.0])?.cast(&C64_DTYPE)?;
        let boolean = Tensor::from_slice(&[1.0_f32, 0.0, 1.0])?.cast(&BOOL_DTYPE)?;

        for update in Update::ALL {
            assert_eq!(
                update.in_place(&mut target, &wide).unwrap_err().kind(),
                ErrorKind::Shape
            );
            assert_eq!(
                update.in_place(&mut target, &complex).unwrap_err().kind(),
                ErrorKind::Dtype
            );
            assert_eq!(bits(&target), before);
            assert_eq!(bits(&alias), before);
        }

        assert_eq!(target.sub_(&boolean).unwrap_err().kind(), ErrorKind::Dtype);
        assert_eq!(bits(&target), before);

        target.add_(&boolean)?;
        assert_eq!(
            target.cast(&F32_DTYPE)?.to_vec::<f32>()?,
            [2.5, -2.0, 4.0],
            "{}",
            dtype.name()
        );

        let leaf = half(&[1.0, 2.0], &[2], dtype).requires_grad(true)?;
        let mut tracked = leaf.mul(&half(&[3.0], &[], dtype))?;

        // R03.03b01e: a call with an invalid broadcast and a refused cast reports the shape first
        // (ATen infers the broadcast before `canCast`), so the dtype refusal needs a fitting source.
        assert_eq!(tracked.add_(&complex).unwrap_err().kind(), ErrorKind::Shape);
        let fitting = Tensor::from_slice(&[1.0_f32, 1.0])?.cast(&C64_DTYPE)?;
        assert_eq!(tracked.add_(&fitting).unwrap_err().kind(), ErrorKind::Dtype);
        assert_eq!(tracked.mul_(&wide).unwrap_err().kind(), ErrorKind::Shape);

        tracked.sum()?.backward()?;
        let grad = leaf.grad().expect("leaf gradient");
        assert_eq!(grad.dtype().identity(), dtype.identity());
        assert_eq!(grad.cast(&F32_DTYPE)?.to_vec::<f32>()?, [3.0, 3.0]);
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
        for update in Update::ALL {
            let mut leaf = half(&[1.0, 2.0], &[2], dtype).requires_grad(true)?;
            let source = half(&[3.0, 4.0], &[2], dtype);
            assert_eq!(
                update.in_place(&mut leaf, &source).unwrap_err().kind(),
                ErrorKind::Gradient
            );
            assert_eq!(leaf.cast(&F32_DTYPE)?.to_vec::<f32>()?, [1.0, 2.0]);

            {
                let _guard = no_grad();
                update.in_place(&mut leaf, &source)?;
            }

            let wanted = update.staged((&half(&[1.0, 2.0], &[2], dtype), &source), dtype);
            assert_eq!(bits(&leaf), bits(&wanted), "{update:?}");
        }

        let leaf = half(&[2.0, 5.0], &[2], dtype).requires_grad(true)?;
        let mut live = leaf.mul(&half(&[1.0], &[], dtype))?;
        let factor = half(&[7.0, 11.0], &[2], dtype).requires_grad(true)?;
        let product = live.mul(&factor)?;
        live.add_(&half(&[100.0, 100.0], &[2], dtype))?;

        product.sum()?.backward()?;
        assert_eq!(
            factor
                .grad()
                .expect("factor")
                .cast(&F32_DTYPE)?
                .to_vec::<f32>()?,
            [2.0, 5.0]
        );
        assert_eq!(
            leaf.grad()
                .expect("leaf")
                .cast(&F32_DTYPE)?
                .to_vec::<f32>()?,
            [7.0, 11.0]
        );
    }
    Ok(())
}
