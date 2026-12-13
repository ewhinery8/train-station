pub(super) mod dtype;
pub(super) mod functional;
pub(super) mod simd_tests;

use crate::BackwardOptions;
use crate::error::ErrorKind;
use crate::ops::shared::tests::test_support::{bits, flags, floats, forced, ints, pointer, teams};
use crate::tensor::Tensor;

#[test]
fn fills_where_true_and_broadcasts_the_mask_both_ways() {
    let mut target = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    target
        .masked_fill_(&flags(&[true, false, true], &[3]), -1.0)
        .unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [-1.0, 2.0, -1.0, -1.0, 5.0, -1.0]
    );

    let mut target = floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    target
        .masked_fill_(&flags(&[false, true], &[2, 1]), 0.5)
        .unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [1.0, 2.0, 3.0, 0.5, 0.5, 0.5]
    );

    let mut scalar = floats(&[8.0], &[]);
    scalar.masked_fill_(&flags(&[true], &[]), 1.0).unwrap();
    assert_eq!(scalar.to_vec::<f32>().unwrap(), [1.0]);

    let mut single = floats(&[8.0, 9.0], &[2]);
    single
        .masked_fill_(&flags(&[true], &[1, 1, 1]), 1.0)
        .unwrap_err();

    let mut empty = Tensor::zeros(&[0, 3]).unwrap();
    empty
        .masked_fill_(&flags(&[true, false, true], &[3]), 1.0)
        .unwrap();
    assert_eq!(empty.shape(), &[0, 3]);
}

#[test]
fn layouts_nan_and_signed_zero_pass_through_unselected_positions() {
    let base = floats(
        &[f32::NAN, -0.0, f32::INFINITY, 4.0, 5.0, f32::NEG_INFINITY],
        &[2, 3],
    );

    let mut view = base.transpose(0, 1).unwrap();
    let mask = flags(&[true, false, false, false, true, false], &[2, 3])
        .transpose(0, 1)
        .unwrap();

    view.masked_fill_(&mask, f32::NAN).unwrap();
    assert_eq!(view.shape(), &[3, 2]);
    let expected = [
        f32::NAN,
        4.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let got = view.to_vec::<f32>().unwrap();
    for (got, want) in got.iter().zip(expected) {
        assert_eq!(got.to_bits(), want.to_bits());
    }

    let before = bits(&base);
    assert_eq!(
        before[1],
        (-0.0f32).to_bits(),
        "the original allocation is untouched"
    );
}

#[test]
fn errors_leave_the_handle_aliases_and_bytes_unchanged() {
    let original = floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let alias = original.transpose(0, 1).unwrap();
    let mut target = original.clone();
    let before = pointer(&target);

    for (mask, kind) in [
        (flags(&[true; 8], &[2, 2, 2]), ErrorKind::Shape),
        (flags(&[true; 3], &[3]), ErrorKind::Shape),
        (floats(&[1.0, 0.0], &[2]), ErrorKind::Dtype),
        (ints(&[1, 0], &[2]), ErrorKind::Dtype),
    ] {
        assert_eq!(target.masked_fill_(&mask, 9.0).unwrap_err().kind(), kind);
        assert_eq!(pointer(&target), before);
    }

    let mut integers = ints(&[1, 2], &[2]);
    integers
        .masked_fill_(&flags(&[true, false], &[2]), 0.0)
        .unwrap();
    assert_eq!(integers.to_vec::<i64>().unwrap(), [0, 2]);

    // A mask whose producer fails: the target keeps its buffer.
    // (An out-of-range gather index fails at realization; `x / 0` is `inf`.)
    let failing = floats(&[1.0, 1.0], &[2])
        .gather(0, &Tensor::from_slice(&[0i64, 9]).unwrap())
        .unwrap();
    let mask = failing.eq(&failing).unwrap();
    assert!(target.masked_fill_(&mask, 9.0).is_err());
    assert_eq!(pointer(&target), before);
    assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    // A successful fill rebinds only this handle.
    target
        .masked_fill_(&flags(&[true, true], &[2]), 0.0)
        .unwrap();
    assert_ne!(pointer(&target), before);
    assert_eq!(original.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(alias.to_vec::<f32>().unwrap(), [1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn a_requires_grad_leaf_cannot_be_filled_in_place() {
    let mut leaf = floats(&[1.0, 2.0], &[2]).requires_grad(true).unwrap();
    let error = leaf
        .masked_fill_(&flags(&[true, false], &[2]), 0.0)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    let _guard = crate::gradtrack::no_grad();
    leaf.masked_fill_(&flags(&[true, false], &[2]), 0.0)
        .unwrap();
}

#[test]
fn backward_zeroes_filled_positions_and_keeps_unselected_bits() {
    let leaf = floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
        .requires_grad(true)
        .unwrap();
    let mut work = leaf.mul(&floats(&[1.0; 4], &[2, 2])).unwrap();

    work.masked_fill_(&flags(&[true, false], &[2]), 7.0)
        .unwrap();
    assert_eq!(work.to_vec::<f32>().unwrap(), [7.0, 2.0, 7.0, 4.0]);

    let seed = floats(&[f32::NAN, -0.0, f32::INFINITY, f32::NEG_INFINITY], &[2, 2]);
    work.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    let grad = leaf.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(
        grad.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        [0.0f32, -0.0, 0.0, f32::NEG_INFINITY].map(f32::to_bits)
    );
}

#[test]
fn every_team_fills_identical_bytes() {
    let (rows, cols) = (200usize, 300usize);
    let values: Vec<f32> = (0..rows * cols).map(|slot| (slot as f32).sin()).collect();
    let pattern: Vec<bool> = (0..rows * cols)
        .map(|slot| slot % 3 == 0 || slot % 17 == 1)
        .collect();
    let expected: Vec<u32> = values
        .iter()
        .zip(&pattern)
        .map(|(value, &masked)| {
            if masked {
                2.5f32.to_bits()
            } else {
                value.to_bits()
            }
        })
        .collect();

    for (schedule, workers) in teams() {
        let runtime = forced("masked_fill_cpu", schedule, workers);

        runtime.enter(|| {
            let mut target = floats(&values, &[rows, cols]);
            target
                .masked_fill_(&flags(&pattern, &[rows, cols]), 2.5)
                .unwrap();
            assert_eq!(bits(&target), expected, "{schedule}");

            // The transposed target and mask take the strided walk.
            let mut moved = floats(&values, &[rows, cols]).transpose(0, 1).unwrap();
            moved
                .masked_fill_(
                    &flags(&pattern, &[rows, cols]).transpose(0, 1).unwrap(),
                    2.5,
                )
                .unwrap();
            let moved = moved.transpose(0, 1).unwrap();
            assert_eq!(bits(&moved), expected);
        });

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "masked_fill_cpu" && path.workers() == workers)
        );
    }
}
