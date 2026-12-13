//! Public admission and observation at the first unsupported nonempty row count.

use train_station::{BackwardOptions, ErrorKind, Tensor};

use crate::{data, runtime, values};

#[test]
fn tall_matmul_empty_outputs_and_nonempty_extent_limit() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        for inner in [0, 1] {
            let rows = 2_097_121;
            let left = Tensor::from_iter(data(rows * inner, 0), &[rows, inner])
                .unwrap()
                .to_device(&device)
                .unwrap();

            for columns in [0, 1] {
                let right = Tensor::from_iter(data(inner * columns, 3), &[inner, columns])
                    .unwrap()
                    .to_device(&device)
                    .unwrap();

                if columns == 0 {
                    let output = left.matmul(&right).unwrap();
                    assert_eq!(output.shape(), &[rows, 0]);
                    assert_eq!(output.device(), &device);
                    output.eval().unwrap();
                    assert!(values(&output, &runtime).is_empty());
                } else {
                    let error = left
                        .matmul(&right)
                        .and_then(|output| output.eval().map(|_| ()))
                        .expect_err("nonempty output exceeds the documented CUDA row limit");
                    assert_eq!(error.kind(), ErrorKind::Device);
                    assert!(
                        error.message().contains("matmul") && error.message().contains("cuda"),
                        "{error}"
                    );
                }
            }
        }
    });
}

#[test]
fn tall_matmul_empty_forward_rejects_an_oversized_nonempty_vjp() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        let rows = 2_097_121;
        let left = Tensor::from_iter(data(rows, 0), &[rows, 1])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::zeros(&[1, 0]).unwrap().to_device(&device).unwrap();
        let output = left.matmul(&right).unwrap();
        output.eval().unwrap();
        assert!(values(&output, &runtime).is_empty());

        let seed = Tensor::zeros(&[rows, 0])
            .unwrap()
            .to_device(&device)
            .unwrap();
        let error = output
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .expect_err("the requested [M, 1] gradient exceeds the CUDA row limit");
        assert_eq!(error.kind(), ErrorKind::Device);
        assert!(
            error.message().contains("matmul") && error.message().contains("cuda"),
            "{error}"
        );
        assert!(left.grad().is_none());
    });
}
