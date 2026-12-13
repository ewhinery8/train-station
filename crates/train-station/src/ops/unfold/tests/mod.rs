//! Unfold: unit-seed scatter, saved mapping lifetime, offset-expand-transpose scatter order, allocation scaling and window reductions.

use super::*;

use crate::dtype::F16;
use crate::execution::Value;
use crate::tests::Arm;

#[test]
fn width_three_over_length_five_scatters_unit_seed() {
    let input = Tensor::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = input
        .unfold(Unfold {
            dim: 0,
            size: 3,
            step: 1,
        })
        .unwrap();

    assert_eq!(windows.shape(), &[3, 3]);
    assert_eq!(
        Value::realize(input.value()).unwrap().as_ptr(),
        Value::realize(windows.value()).unwrap().as_ptr()
    );
    assert_eq!(
        windows.to_vec::<f32>().unwrap(),
        [0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0]
    );

    windows.sum().unwrap().backward().unwrap();
    assert_eq!(
        input.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0, 3.0, 2.0, 1.0]
    );
}

#[test]
fn window_reductions_document_padding_denominator_and_first_tie() {
    let image = Tensor::from_iter((1..=4).map(|value| value as f32), &[2, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let pooled = image
        .unfold(Unfold::new(1, 2, 1))
        .unwrap()
        .unfold(Unfold::new(0, 2, 1))
        .unwrap()
        .mean()
        .unwrap();

    assert_eq!(pooled.to_vec::<f32>().unwrap(), [2.5]);

    pooled.backward().unwrap();
    assert_eq!(
        image.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.25, 0.25, 0.25, 0.25]
    );

    let ties = Tensor::from_slice(&[1.0f32, 3.0, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let (pooled, indices) = ties
        .unfold(Unfold::new(0, 3, 1))
        .unwrap()
        .max_dim(-1, false)
        .unwrap();

    assert_eq!(indices.to_vec::<i64>().unwrap(), [1]);

    pooled.sum().unwrap().backward().unwrap();
    assert_eq!(
        ties.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 1.0, 0.0]
    );
}

#[test]
fn nonuniform_offset_expand_and_transpose_keep_scatter_order() {
    let input = Tensor::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = input.unfold(Unfold::new(0, 3, 1)).unwrap();

    let seed =
        Tensor::from_iter([1.0f32, 0.0, 2.0, 3.0, 4.0, 0.0, 5.0, 6.0, 7.0], &[3, 3]).unwrap();

    windows
        .mul(&seed)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 3.0, 11.0, 6.0, 7.0]
    );

    let base = Tensor::from_slice(&[0.0f32, 10.0, 20.0, 30.0, 40.0, 50.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let view = base.slice(0, crate::layout::SliceRange::new(1, 6)).unwrap();
    let windows = view.unfold(Unfold::new(0, 3, 1)).unwrap();

    assert_eq!(windows.layout().byte_offset(), 4);
    assert_eq!(windows.layout().byte_strides(), &[4, 4]);
    assert_eq!(
        windows.to_vec::<f32>().unwrap(),
        [10.0, 20.0, 30.0, 20.0, 30.0, 40.0, 30.0, 40.0, 50.0]
    );

    windows.sum().unwrap().backward().unwrap();
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [0.0, 1.0, 2.0, 3.0, 2.0, 1.0]
    );

    let scalar = Tensor::from_slice(&[2.0f32])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let expanded = scalar.expand(&[5]).unwrap();
    let windows = expanded.unfold(Unfold::new(0, 3, 1)).unwrap();

    assert_eq!(windows.layout().byte_strides(), &[0, 0]);
    assert_eq!(windows.to_vec::<f32>().unwrap(), [2.0; 9]);

    windows.sum().unwrap().backward().unwrap();
    assert_eq!(scalar.grad().unwrap().to_vec::<f32>().unwrap(), [9.0]);

    let matrix = Tensor::from_iter([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let flipped = matrix.transpose(0, 1).unwrap();
    let windows = flipped.unfold(Unfold::new(0, 2, 1)).unwrap();

    assert_eq!(windows.shape(), &[2, 2, 2]);
    assert_eq!(
        windows.to_vec::<f32>().unwrap(),
        [0.0, 1.0, 3.0, 4.0, 1.0, 2.0, 4.0, 5.0]
    );

    windows.sum().unwrap().backward().unwrap();
    assert_eq!(
        matrix.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0, 1.0, 1.0, 2.0, 1.0]
    );
}

#[test]
fn saved_unfold_mapping_outlives_the_view_handle() {
    let input = Tensor::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = input.unfold(Unfold::new(0, 3, 1)).unwrap();

    assert_eq!(windows.shape(), &[3, 3]);
    assert_eq!(windows.layout().byte_strides(), &[4, 4]);
    assert_eq!(
        Value::realize(input.value()).unwrap().as_ptr(),
        Value::realize(windows.value()).unwrap().as_ptr()
    );
    assert_eq!(
        windows.to_vec::<f32>().unwrap(),
        [0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0]
    );

    let loss = windows.sum().unwrap();
    drop(windows);
    loss.backward().unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 2.0, 3.0, 2.0, 1.0]
    );

    let empty = Tensor::zeros(&[0, 3]).unwrap();
    let windows = empty.unfold(Unfold::new(1, 2, 1)).unwrap();

    assert_eq!(windows.shape(), &[0, 2, 2]);
    assert!(windows.to_vec::<f32>().unwrap().is_empty());
    assert_eq!(
        Value::realize(empty.value()).unwrap().as_ptr(),
        Value::realize(windows.value()).unwrap().as_ptr()
    );
}

#[test]
fn unfold_backward_allocations_do_not_scale_with_windows() {
    // The shape is borrowed and one coordinate buffer serves the call: the whole warm
    // backward makes the same number of allocation calls for 18 and 378 window elements.
    let small = warm_unfold_hits(8);
    let large = warm_unfold_hits(128);

    assert_eq!(
        small, large,
        "allocation calls grew with the window: 8 elements {small}, 128 elements {large}"
    );
}

fn warm_unfold_hits(length: usize) -> usize {
    let values: Vec<f32> = (0..length)
        .map(|index| (index as f32) * 0.25 - 1.0)
        .collect();
    let input = crate::Tensor::from_slice(&values)
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let windows = input.unfold(crate::Unfold::new(0, 3, 1)).unwrap();
    let seed: Vec<f32> = (0..windows.numel())
        .map(|index| ((index % 5) as f32) - 2.0)
        .collect();
    let factor = crate::Tensor::from_slice(&seed)
        .unwrap()
        .reshape(windows.shape())
        .unwrap();

    let loss = windows.mul(&factor).unwrap().sum().unwrap();
    loss.eval().unwrap();

    loss.backward_with(crate::BackwardOptions {
        seed: None,
        retain: true,
    })
    .unwrap();
    input.zero_grad().unwrap();

    let probe = Arm::new();
    loss.backward_with(crate::BackwardOptions {
        seed: None,
        retain: true,
    })
    .unwrap();
    let hits = probe.hits();
    drop(probe);

    hits
}

#[test]
fn wide_rows_fold_in_ascending_window_order() {
    let input = Tensor::from_slice(&[0.0f32; 10])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = input.unfold(Unfold::new(0, 8, 1)).unwrap();
    let seed = Tensor::from_iter((0..24).map(|value| value as f32), &[3, 8]).unwrap();

    windows
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let mut expected = vec![0.0f32; 10];
    for window in 0..3 {
        for within in 0..8 {
            expected[window + within] += (window * 8 + within) as f32;
        }
    }

    assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), expected);

    let wide = Tensor::from_slice(&[0.0f64; 6])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = wide.unfold(Unfold::new(0, 4, 1)).unwrap();
    let seed = Tensor::from_iter((0..12).map(|value| value as f64), &[3, 4]).unwrap();

    windows
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let mut expected = vec![0.0f64; 6];
    for window in 0..3 {
        for within in 0..4 {
            expected[window + within] += (window * 4 + within) as f64;
        }
    }

    assert_eq!(wide.grad().unwrap().to_vec::<f64>().unwrap(), expected);

    let signed = Tensor::zeros(&[8]).unwrap().requires_grad(true).unwrap();
    let windows = signed.unfold(Unfold::new(0, 4, 4)).unwrap();
    let seed = Tensor::from_iter([-0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[2, 4]).unwrap();

    windows
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let gradient = signed.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(gradient[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(&gradient[1..], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
}

#[test]
fn wide_nonoverlap_copies_payloads_and_half_overlap_rounds_each_add() {
    // step > size leaves a gap. F64 stores the window bits, including -0.
    let wide = Tensor::from_slice(&[0.0f64; 5])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = wide.unfold(Unfold::new(0, 2, 3)).unwrap();
    let seed = Tensor::from_iter([-0.0f64, 1.0, 2.0, 3.0], &[2, 2]).unwrap();

    windows
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let gradient = wide.grad().unwrap().to_vec::<f64>().unwrap();
    assert_eq!(gradient[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(gradient[1].to_bits(), 1.0f64.to_bits());
    assert_eq!(gradient[2].to_bits(), 0.0f64.to_bits());
    assert_eq!(gradient[3].to_bits(), 2.0f64.to_bits());
    assert_eq!(gradient[4].to_bits(), 3.0f64.to_bits());

    let half = Tensor::from_slice(&[F16::from_f32(0.0); 4])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = half.unfold(Unfold::new(0, 2, 2)).unwrap();
    let seed = Tensor::from_iter(
        [
            F16::from_bits(0x8000),
            F16::from_f32(1.0),
            F16::from_f32(2.0),
            F16::from_f32(3.0),
        ],
        &[2, 2],
    )
    .unwrap();

    windows
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let gradient = half.grad().unwrap().to_vec::<F16>().unwrap();
    assert_eq!(gradient[0].to_bits(), 0x8000);
    assert_eq!(
        gradient[1..]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [
            F16::from_f32(1.0).to_bits(),
            F16::from_f32(2.0).to_bits(),
            F16::from_f32(3.0).to_bits()
        ]
    );

    // Position 2 collects 1024, then 0.5, then 0.5. The stable native staged
    // half additions stay at 1024; a single final rounding would produce 1025.
    let overlap = Tensor::from_slice(&[F16::from_f32(0.0); 5])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let windows = overlap.unfold(Unfold::new(0, 3, 1)).unwrap();
    let seed = Tensor::from_iter(
        [
            F16::from_f32(0.0),
            F16::from_f32(0.0),
            F16::from_f32(1024.0),
            F16::from_f32(0.0),
            F16::from_f32(0.5),
            F16::from_f32(0.0),
            F16::from_f32(0.5),
            F16::from_f32(0.0),
            F16::from_f32(0.0),
        ],
        &[3, 3],
    )
    .unwrap();

    windows
        .backward_with(crate::BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    let gradient = overlap.grad().unwrap().to_vec::<F16>().unwrap();
    assert_eq!(gradient[2].to_bits(), F16::from_f32(1024.0).to_bits());
    assert!(
        gradient
            .iter()
            .enumerate()
            .all(|(index, value)| { index == 2 || value.to_bits() == 0 })
    );
}
