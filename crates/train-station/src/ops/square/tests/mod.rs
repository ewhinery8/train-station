use crate::tensor::Tensor;

#[test]
fn square_rank1_values() {
    let input = Tensor::from_slice(&[-2.0f32, 3.0]).unwrap();
    let out = input.square().unwrap();
    assert_eq!(out.shape(), &[2]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![4.0, 9.0]);
}

#[test]
fn square_empty_axis_preserves_zero() {
    let input = Tensor::zeros(&[0, 3]).unwrap();
    let out = input.square().unwrap();

    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
    assert!(out.to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn square_strided_reads() {
    let input = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let transposed = input.transpose(0, 1).unwrap();
    let out = transposed.square().unwrap();

    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.to_vec::<f32>().unwrap(), vec![1.0, 9.0, 4.0, 16.0]);
}
