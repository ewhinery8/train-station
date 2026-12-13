use crate::{ErrorKind, GradientOptions, Tensor};

#[test]
fn sum_to_rejects_non_broadcast_target_on_every_route() {
    for dtype in [
        &crate::F32_DTYPE,
        &crate::F64_DTYPE,
        &crate::F16_DTYPE,
        &crate::BF16_DTYPE,
        &crate::C64_DTYPE,
        &crate::C128_DTYPE,
    ] {
        let source = Tensor::from_slice(&[1.0f32; 6])
            .unwrap()
            .reshape(&[2, 3])
            .unwrap()
            .cast(dtype)
            .unwrap();

        for source in [source.clone(), source.transpose(0, 1).unwrap()] {
            for target in [&[1, 2, 3][..], &[2, 2], &[4]] {
                for result in [
                    source.sum_to_size(target),
                    crate::gradtrack::sum_to(&source, target),
                    crate::gradtrack::higher::sum_to(&source, target),
                ] {
                    assert_eq!(result.unwrap_err().kind(), ErrorKind::Shape);
                }

                if dtype.caps().complex {
                    assert_eq!(
                        crate::ops::shared::complex::map::sum_to(&source, target)
                            .unwrap_err()
                            .kind(),
                        ErrorKind::Shape,
                    );
                }
            }
        }

        let empty = Tensor::zeros(&[0, 3]).unwrap().cast(dtype).unwrap();
        assert_eq!(
            empty.sum_to_size(&[2, 3]).unwrap_err().kind(),
            ErrorKind::Shape
        );
        assert_eq!(empty.sum_to_size(&[1, 3]).unwrap().shape(), &[1, 3]);
    }
}

#[test]
fn sum_to_size_keeps_strided_seed_history_and_second_derivatives() {
    for dtype in [
        &crate::F32_DTYPE,
        &crate::F64_DTYPE,
        &crate::C64_DTYPE,
        &crate::C128_DTYPE,
    ] {
        let input = Tensor::from_slice(&[1.0f32, 2., 3., 4., 5., 6.])
            .unwrap()
            .reshape(&[2, 3])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let seed = Tensor::from_slice(&[2.0f32, 4., 6., 8., 10., 12.])
            .unwrap()
            .cast(dtype)
            .unwrap()
            .reshape(&[3, 2])
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .narrow(0, 1, 1)
            .unwrap();

        let output = input.square().unwrap().sum_to_size(&[1, 3]).unwrap();
        let first = Tensor::gradients(
            &[&output],
            &[&input],
            GradientOptions {
                seeds: Some(vec![seed.clone()]),
                create_graph: true,
            },
        )
        .unwrap()
        .remove(0)
        .unwrap();

        assert_eq!(
            first
                .cast(&crate::F32_DTYPE)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [8., 32., 72., 32., 80., 144.]
        );

        let second = Tensor::gradients(
            &[&first],
            &[&input],
            GradientOptions {
                seeds: Some(vec![
                    Tensor::from_slice(&[1.0f32; 6])
                        .unwrap()
                        .reshape(&[2, 3])
                        .unwrap()
                        .cast(dtype)
                        .unwrap(),
                ]),
                create_graph: false,
            },
        )
        .unwrap()
        .remove(0)
        .unwrap();

        assert_eq!(
            second
                .cast(&crate::F32_DTYPE)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [8., 16., 24., 8., 16., 24.]
        );
    }
}

#[test]
fn sum_to_size_handles_scalar_identity_empty_and_integer_promotion() {
    let scalar = Tensor::scalar(3.0f32).unwrap().requires_grad(true).unwrap();
    let identity = scalar.sum_to_size(&[]).unwrap();
    identity.backward().unwrap();
    assert_eq!(scalar.grad().unwrap().to_vec::<f32>().unwrap(), [1.]);

    let integer_scalar = Tensor::scalar(3i32).unwrap().sum_to_size(&[]).unwrap();
    assert_eq!(integer_scalar.dtype(), &crate::I64_DTYPE);
    assert_eq!(integer_scalar.to_vec::<i64>().unwrap(), [3]);

    let input = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    assert_eq!(
        input.sum_to_size(&[2, 3]).unwrap().dtype(),
        &crate::I32_DTYPE
    );

    let reduced = input.sum_to_size(&[3]).unwrap();
    assert_eq!(reduced.dtype(), &crate::I64_DTYPE);
    assert_eq!(reduced.to_vec::<i64>().unwrap(), [5, 7, 9]);
    assert_eq!(
        input.sum_to_size(&[]).unwrap().to_vec::<i64>().unwrap(),
        [21]
    );

    let empty = Tensor::zeros(&[0, 3]).unwrap().requires_grad(true).unwrap();
    let output = empty.sum_to_size(&[1, 3]).unwrap();
    assert_eq!(output.to_vec::<f32>().unwrap(), [0.; 3]);
    output.sum().unwrap().backward().unwrap();
    assert_eq!(empty.grad().unwrap().shape(), &[0, 3]);
    assert_eq!(
        empty.sum_to_size(&[]).unwrap().to_vec::<f32>().unwrap(),
        [0.]
    );
}

#[test]
fn sum_to_size_reduces_offset_strided_and_expanded_sources() {
    let source = Tensor::from_slice(&[1.0f32, 2., 3., 4., 5., 6.])
        .unwrap()
        .reshape(&[3, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();

    assert_eq!(
        source.sum_to_size(&[3]).unwrap().to_vec::<f32>().unwrap(),
        [3., 7., 11.]
    );

    let offset = source.narrow(0, 1, 1).unwrap();
    assert_eq!(
        offset
            .sum_to_size(&[1, 1])
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [12.]
    );

    let expanded = Tensor::scalar(2.0f32).unwrap().expand(&[2, 3]).unwrap();
    assert_eq!(
        expanded
            .sum_to_size(&[1, 3])
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [4.; 3]
    );
}
