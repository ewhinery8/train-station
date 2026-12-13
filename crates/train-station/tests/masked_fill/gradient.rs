//! `masked_fill_` gradient routing: the target keeps the cotangent where the mask is false,
//! the written positions get positive zero, and the in-place leaf and failure rules.
use train_station::ops::MaskedFill;
use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{bits, bool_tensor, flags, float_tensor, functional, pattern, runtimes};

fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    float_tensor(values, shape).requires_grad(true).unwrap()
}

fn backward(output: &Tensor, seed: &[f32], shape: &[usize]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, shape))
                .with_retain(false),
        )
        .unwrap();
}

/// The cotangent where the mask is false and positive zero where it wrote the value.
fn expected_gradient(seed: &[f32], mask_values: &[u8]) -> Vec<u32> {
    seed.iter()
        .zip(mask_values)
        .map(|(&cotangent, &masked)| if masked != 0 { 0 } else { cotangent.to_bits() })
        .collect()
}

#[test]
fn signed_nonuniform_seeds_reach_only_the_unselected_target_positions() {
    // Dyadic signed seeds keep the comparison exact; the mask broadcasts over the rows.
    let seed: Vec<f32> = (0..12).map(|index| (index as f32 - 5.5) * 0.25).collect();
    let mask_row = [1u8, 0, 0, 1];
    let mask_full: Vec<u8> = (0..12).map(|index| mask_row[index % 4]).collect();
    let expected = expected_gradient(&seed, &mask_full);

    for runtime in runtimes() {
        runtime.enter(|| {
            let target = leaf(&pattern(12, 0), &[3, 4]);
            let mask = bool_tensor(&mask_row, &[4]);
            let output = functional(&target, &mask, 2.5).unwrap();
            backward(&output, &seed, &[3, 4]);

            assert_eq!(bits(&target.grad().unwrap()), expected);
            assert_eq!(target.grad().unwrap().shape(), &[3, 4]);

            // Through the in-place method on a non-leaf the leaf receives the same gradient.
            let source = leaf(&pattern(12, 0), &[3, 4]);
            let mut work = source.mul(&float_tensor(&[1.0; 12], &[3, 4])).unwrap();
            work.masked_fill_(&mask, 2.5).unwrap();
            backward(&work, &seed, &[3, 4]);
            assert_eq!(bits(&source.grad().unwrap()), expected);
        });
    }
}

#[test]
fn nonfinite_and_signed_zero_seeds_route_bitwise_for_every_value_class() {
    let mask_values = flags(10, 0);
    let seed = pattern(10, 2);
    let expected = expected_gradient(&seed, &mask_values);

    for runtime in runtimes() {
        runtime.enter(|| {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0] {
                let target = leaf(&pattern(10, 0), &[10]);
                let output = functional(&target, &bool_tensor(&mask_values, &[10]), value).unwrap();
                backward(&output, &seed, &[10]);
                assert_eq!(bits(&target.grad().unwrap()), expected);
            }

            // Rank zero and empty: the single seed is kept or dropped, an empty seed is empty.
            for masked in [1u8, 0] {
                let target = leaf(&[1.0], &[]);
                let output = functional(&target, &bool_tensor(&[masked], &[]), 3.0).unwrap();
                backward(&output, &[-0.0], &[]);
                let want = if masked == 1 { 0 } else { 0x8000_0000 };
                assert_eq!(bits(&target.grad().unwrap()), vec![want]);
            }

            let empty = leaf(&[], &[0, 3]);
            let output = functional(&empty, &bool_tensor(&[1, 0, 1], &[3]), 3.0).unwrap();
            backward(&output, &[], &[0, 3]);
            assert_eq!(empty.grad().unwrap().shape(), &[0, 3]);
        });
    }
}

#[test]
fn the_mask_is_data_and_never_receives_a_gradient() {
    let target = leaf(&[1.0, 2.0, 3.0], &[3]);
    let mask = bool_tensor(&[1, 0, 1], &[3]);
    let output = target.apply_inputs(MaskedFill::new(0.0), &[&mask]).unwrap();
    backward(&output, &[1.0, 1.0, 1.0], &[3]);

    assert!(mask.grad().is_none());
    assert_eq!(
        target.grad().unwrap().to_vec::<f32>().unwrap(),
        vec![0.0, 1.0, 0.0]
    );
}

#[test]
fn a_requires_grad_leaf_cannot_be_filled_in_place_and_keeps_its_value() {
    let mask = bool_tensor(&[1, 0], &[2]);
    let mut target = leaf(&[1.0, 2.0], &[2]);
    let error = target.masked_fill_(&mask, 0.0).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    // The functional form is allowed and the leaf still trains afterwards.
    let output = functional(&target, &mask, 0.0).unwrap();
    backward(&output, &[3.0, 4.0], &[2]);
    assert_eq!(target.grad().unwrap().to_vec::<f32>().unwrap(), [0.0, 4.0]);

    let _guard = train_station::no_grad();
    target.masked_fill_(&mask, 0.0).unwrap();
    assert_eq!(target.to_vec::<f32>().unwrap(), [0.0, 2.0]);
}

#[test]
fn a_refused_seed_publishes_no_gradient_and_the_graph_can_be_retried() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let target = leaf(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let output = functional(&target, &bool_tensor(&[1, 0, 1, 0], &[4]), 5.0).unwrap();

            let refused = output.backward_with(
                BackwardOptions::new()
                    .with_seed(float_tensor(&[1.0, 1.0, 1.0], &[3]))
                    .with_retain(false),
            );
            assert_eq!(refused.unwrap_err().kind(), ErrorKind::Shape);
            assert!(target.grad().is_none());

            backward(&output, &[1.0, 2.0, 3.0, 4.0], &[4]);
            assert_eq!(
                target.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![0.0, 2.0, 0.0, 4.0]
            );
        });
    }
}
