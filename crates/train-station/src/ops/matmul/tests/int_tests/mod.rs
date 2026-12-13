//! Integer matmul, bmm and linear: wrapping products, empty K, and forced scalar teams.

use crate::Bool;
use crate::error::ErrorKind;
use crate::ops::shared::int::vector::contraction_lane_vectorizes;
use crate::tensor::Tensor;

mod team;

#[test]
fn integer_contraction_has_no_vector_lane() {
    for bytes in [1, 2, 4, 8, 16] {
        assert!(!contraction_lane_vectorizes(bytes));
    }
}

#[test]
fn integer_team_schedules_are_force_only_and_respect_worker_limits() {
    use crate::I32_DTYPE;
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature, PackingChoice};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;
    use crate::tensor::Layout;

    let left = Layout::from_shape(&[2, 33], 4).unwrap();
    let right = Layout::from_shape(&[33, 17], 4).unwrap();
    let output = Layout::from_shape(&[2, 17], 4).unwrap();
    let inputs = [
        TensorSpec::new(I32_DTYPE.identity(), &left, CPU_DEVICE),
        TensorSpec::new(I32_DTYPE.identity(), &right, CPU_DEVICE),
    ];
    let outputs = [TensorSpec::new(I32_DTYPE.identity(), &output, CPU_DEVICE)];
    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };

    for limit in [1, 2, 4] {
        let configurations = crate::ops::matmul::kernels::int::schedule::configurations(
            ConfigurationQuery::new(signature, None, limit),
            17,
        );
        let serial = configurations.as_slice()[0];
        assert_eq!(serial.identity().name(), "serial-scalar-cleanup");
        assert_eq!(serial.workers(), 1);
        assert!(!serial.force_only());
        assert_eq!(
            configurations.len(),
            if cfg!(feature = "parallel") {
                1 + usize::from(limit >= 2) + usize::from(limit >= 4)
            } else {
                1
            }
        );

        for configuration in &configurations.as_slice()[1..] {
            assert!(configuration.force_only());
            assert!(configuration.workers() <= limit);
            assert_eq!(configuration.isa(), IsaLane::Scalar);
            assert_eq!(configuration.packing(), PackingChoice::Direct);
            assert_eq!(configuration.resources().scratch_bytes(), 0);
            assert!(!configuration.resources().needs_barrier());
            assert_eq!(
                (
                    configuration.tile_m(),
                    configuration.tile_n(),
                    configuration.tile_k()
                ),
                (8, 8, 32)
            );
            assert_eq!(configuration.work().flops(), 2 * 2 * 33 * 17);
        }
    }
}

#[test]
fn matmul_i8_wraps_across_a_k_tile() {
    let left: Vec<i8> = (0..40).map(|value| 20i8 + value as i8).collect();
    let right: Vec<i8> = (0..40).map(|value| 3i8 + (value % 5) as i8).collect();

    let got = Tensor::from_slice(&left)
        .unwrap()
        .matmul(&Tensor::from_slice(&right).unwrap())
        .unwrap();

    assert_eq!(got.shape(), &[] as &[usize]);
    assert_eq!(got.to_vec::<i8>().unwrap(), vec![dot_i8(&left, &right)]);
}

#[test]
fn matmul_i32_matches_a_blocked_reference_and_a_strided_view() {
    let left = matrix(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[3, 3]);
    let right = matrix(&[1, 4, 2, 5, 3, 6, 0, 1, 1], &[3, 3]);

    let product = left.matmul(&right).unwrap();
    assert_eq!(product.to_vec::<i32>().unwrap(), reference(&left, &right));

    let transposed = right.transpose(0, 1).unwrap();
    let vector = Tensor::from_slice(&[1i32, 0, 1]).unwrap();
    let projected = transposed.matmul(&vector).unwrap();
    assert_eq!(projected.shape(), &[3]);
    assert_eq!(projected.to_vec::<i32>().unwrap(), vec![1, 5, 3]);
}

#[test]
fn matmul_empty_k_is_zero_and_bool_is_refused() {
    let left = Tensor::zeros_with(&[2, 0], crate::TensorOptions::new(&crate::I32_DTYPE)).unwrap();
    let right = Tensor::zeros_with(&[0, 3], crate::TensorOptions::new(&crate::I32_DTYPE)).unwrap();

    let out = left.matmul(&right).unwrap();
    assert_eq!(out.shape(), &[2, 3]);
    assert_eq!(out.to_vec::<i32>().unwrap(), vec![0; 6]);

    let flags = Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap();
    assert_eq!(
        flags.matmul(&flags).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Dtype
    );

    let wide = Tensor::from_slice(&[1i64, 2]).unwrap();
    let narrow = Tensor::from_slice(&[1i32, 2]).unwrap();
    assert_eq!(
        narrow.matmul(&wide).map(|_| ()).unwrap_err().kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn matmul_i128_wraps_and_u16_stays_in_range() {
    let wide = Tensor::from_slice(&[i128::MAX, 1]).unwrap();
    let two = Tensor::from_slice(&[2i128, 1i128]).unwrap();

    let wrapped = wide.matmul(&two).unwrap();
    assert_eq!(
        wrapped.to_vec::<i128>().unwrap(),
        vec![i128::MAX.wrapping_mul(2).wrapping_add(1)]
    );

    let left = Tensor::from_iter([2u16, 3, 4, 5], &[2, 2]).unwrap();
    let right = Tensor::from_iter([6u16, 7, 8, 9], &[2, 2]).unwrap();
    assert_eq!(
        left.matmul(&right).unwrap().to_vec::<u16>().unwrap(),
        vec![36, 41, 64, 73]
    );
}

#[test]
fn bmm_integer_batch_and_empty_k() {
    let left = Tensor::from_iter([1i32, 2, 3, 4], &[2, 1, 2]).unwrap();
    let right = Tensor::from_iter([5i32, 6, 7, 8], &[2, 2, 1]).unwrap();

    let out = left.bmm(&right).unwrap();
    assert_eq!(out.shape(), &[2, 1, 1]);
    assert_eq!(out.to_vec::<i32>().unwrap(), vec![17, 53]);

    let empty_left =
        Tensor::zeros_with(&[1, 2, 0], crate::TensorOptions::new(&crate::I32_DTYPE)).unwrap();
    let empty_right =
        Tensor::zeros_with(&[1, 0, 3], crate::TensorOptions::new(&crate::I32_DTYPE)).unwrap();

    let zeros = empty_left.bmm(&empty_right).unwrap();
    assert_eq!(zeros.shape(), &[1, 2, 3]);
    assert_eq!(zeros.to_vec::<i32>().unwrap(), vec![0; 6]);
}

#[test]
fn linear_integer_adds_bias_and_empty_k_copies_it() {
    let input = Tensor::from_iter([100i8, 100], &[1, 2]).unwrap();
    let weight = Tensor::from_iter([2i8, 2], &[1, 2]).unwrap();
    let bias = Tensor::from_slice(&[10i8]).unwrap();

    let out = input.linear(&weight, Some(&bias)).unwrap();
    assert_eq!(out.shape(), &[1, 1]);
    let mut acc = 0i8;
    acc = acc.wrapping_add(100i8.wrapping_mul(2));
    acc = acc.wrapping_add(100i8.wrapping_mul(2));

    assert_eq!(out.to_vec::<i8>().unwrap(), vec![acc.wrapping_add(10)]);

    let empty = Tensor::zeros_with(&[2, 0], crate::TensorOptions::new(&crate::I32_DTYPE)).unwrap();
    let empty_weight =
        Tensor::zeros_with(&[3, 0], crate::TensorOptions::new(&crate::I32_DTYPE)).unwrap();
    let row = Tensor::from_slice(&[1i32, 2, 3]).unwrap();
    let filled = empty.linear(&empty_weight, Some(&row)).unwrap();
    assert_eq!(filled.shape(), &[2, 3]);
    assert_eq!(filled.to_vec::<i32>().unwrap(), vec![1, 2, 3, 1, 2, 3]);

    let vector = Tensor::from_slice(&[1i32, 2, 3, 4]).unwrap();
    let weights = Tensor::from_slice(&[1i32, 1, 1, 1]).unwrap();
    let dot = vector.linear(&weights, None).unwrap();
    assert_eq!(dot.shape(), &[] as &[usize]);
    assert_eq!(dot.to_vec::<i32>().unwrap(), vec![10]);
}

fn dot_i8(left: &[i8], right: &[i8]) -> i8 {
    left.iter().zip(right).fold(0i8, |acc, (left, right)| {
        acc.wrapping_add(left.wrapping_mul(*right))
    })
}

fn matrix(values: &[i32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn reference(left: &Tensor, right: &Tensor) -> Vec<i32> {
    let left = left.to_vec::<i32>().unwrap();
    let right = right.to_vec::<i32>().unwrap();
    let mut out = vec![0i32; 9];

    for row in 0..3 {
        for col in 0..3 {
            let mut acc = 0i32;
            for step in 0..3 {
                acc = acc.wrapping_add(left[row * 3 + step].wrapping_mul(right[step * 3 + col]));
            }
            out[row * 3 + col] = acc;
        }
    }

    out
}
