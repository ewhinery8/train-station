//! Metadata getters.
use super::*;

#[test]
fn every_dtype_at_every_shape_class_reports_consistent_metadata() {
    for shape in SHAPES {
        for dtype in DTYPES {
            let tensor = Tensor::zeros_with(shape, TensorOptions::new(dtype)).unwrap();
            let count: usize = shape.iter().product();

            assert_eq!(tensor.shape(), shape);
            assert_eq!(tensor.rank(), shape.len());
            assert_eq!(tensor.numel(), count);
            assert_eq!(tensor.dtype().identity(), dtype.identity());
            assert_eq!(tensor.device().identity(), CPU_DEVICE);

            let layout = tensor.layout();
            assert_eq!(layout.shape(), shape);
            assert_eq!(layout.rank(), shape.len());
            assert_eq!(layout.numel(), count);
            assert_eq!(layout.byte_offset(), 0);
            assert!(layout.is_contiguous());
            assert_eq!(layout.is_empty(), count == 0);

            // A view keeps the dtype and device and reports its own shape and layout.
            let view = tensor.unsqueeze(0).unwrap();
            assert_eq!(view.rank(), shape.len() + 1);
            assert_eq!(view.numel(), count);
            assert_eq!(view.dtype().identity(), dtype.identity());
            assert_eq!(view.device().identity(), CPU_DEVICE);
            assert_eq!(view.layout().shape(), view.shape());
        }
    }
}

#[test]
fn views_report_their_own_layout_and_the_parent_keeps_its_own() {
    let base = plain(&[2, 3]);
    let transposed = base.transpose(0, 1).unwrap();
    assert_eq!(transposed.shape(), &[3, 2]);
    assert!(!transposed.layout().is_contiguous());
    assert_eq!(transposed.layout().byte_strides(), &[4, 12]);

    let expanded = plain(&[1, 3]).expand(&[4, 3]).unwrap();
    assert_eq!(expanded.numel(), 12);
    assert_eq!(expanded.layout().byte_strides()[0], 0);
    assert!(!expanded.layout().is_contiguous());

    let window = base.narrow(1, 1, 2).unwrap();
    assert_eq!(window.shape(), &[2, 2]);
    assert_eq!(window.layout().byte_offset(), 4);
    assert!(!window.layout().is_contiguous());

    assert_eq!(base.layout().byte_offset(), 0);
    assert!(base.layout().is_contiguous());
    assert_eq!(base.shape(), &[2, 3]);
}

#[test]
fn heap_ranks_round_trip_through_unsqueeze_squeeze_and_reshape() {
    let scalar = Tensor::scalar(7.0f32).unwrap();
    let mut grown = scalar.clone();

    for rank in 1..=13 {
        grown = grown.unsqueeze(-1).unwrap();
        assert_eq!(grown.rank(), rank);
        assert_eq!(grown.shape(), vec![1; rank]);
        assert_eq!(grown.numel(), 1);
        assert_eq!(grown.layout().shape(), grown.shape());

        let again = scalar.reshape(&vec![1; rank]).unwrap();
        assert_eq!(again.shape(), grown.shape());
        assert_eq!(again.to_vec::<f32>().unwrap(), [7.0]);
    }

    let flat = grown.squeeze(None).unwrap();
    assert_eq!(flat.rank(), 0);
    assert_eq!(flat.to_vec::<f32>().unwrap(), [7.0]);

    let wide = plain(&[2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3]);
    assert_eq!(wide.rank(), 12);
    assert_eq!(wide.squeeze(None).unwrap().shape(), &[2, 3]);

    let reversed: Vec<isize> = (0..12).rev().collect();
    let permuted = wide.permute(&reversed).unwrap();
    assert_eq!(permuted.shape()[0], 3);
    assert_eq!(permuted.shape()[11], 2);
    assert_eq!(
        permuted.to_vec::<f32>().unwrap(),
        [1.0, 1.75, 1.25, 2.0, 1.5, 2.25]
    );
}
