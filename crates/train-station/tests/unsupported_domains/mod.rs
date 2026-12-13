//! Public domain errors and the boundary between storing and adding a cotangent.

use train_station::cuda::CudaProvider;
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, F16, F32_DTYPE, I64_DTYPE, Runtime, Tensor,
    TensorError, TensorOptions,
};

use crate::{runtime, same_bits, values};

fn domain_error(error: TensorError, operation: &str) {
    assert_eq!(error.kind(), ErrorKind::Device, "{error}");
    assert!(
        error
            .message()
            .contains(&format!("operation {operation}@1.0.0")),
        "{error}"
    );
    assert!(error.message().contains("cuda"), "{error}");
    assert!(error.message().contains("no eligible kernel"), "{error}");
}

fn refused(result: Result<Tensor, TensorError>, operation: &str) {
    let error = result
        .and_then(|output| output.eval().map(|_| ()))
        .expect_err("the CUDA signature is outside the documented domain");
    domain_error(error, operation);
}

#[test]
fn default_device_value_constructors_require_native_dtype_fill() {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();
    let provider = CudaProvider::try_new(0, "constructor-policy").unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let runtime = builder.default_device(device).build().unwrap();

    runtime.enter(|| {
        for count in [0, 1, 257, 1025] {
            for value in [-0.0f32, f32::from_bits(1), f32::from_bits(0x7fc1_2345)] {
                let full =
                    Tensor::full_with(&[count], value, TensorOptions::new(&F32_DTYPE)).unwrap();
                let zero = full.zeros_like().unwrap();

                for tensor in [&full, &zero] {
                    assert_eq!(tensor.device(), &device);
                    assert_eq!(tensor.dtype(), &F32_DTYPE);
                    assert_eq!(tensor.shape(), &[count]);
                }

                same_bits(&values(&full, &runtime), &vec![value; count]);
                same_bits(&values(&zero, &runtime), &vec![0.0; count]);
            }

            for options in [
                TensorOptions::new(&I64_DTYPE),
                TensorOptions::new(&I64_DTYPE).with_device(device),
            ] {
                assert_eq!(
                    Tensor::full_with(&[count], 7i64, options)
                        .err()
                        .unwrap()
                        .kind(),
                    ErrorKind::Device
                );
            }
        }
    });
}

#[test]
fn unsupported_domains_report_documented_kinds() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        let matrix = Tensor::from_iter([1.0f32; 6], &[2, 3])
            .unwrap()
            .to_device(&device)
            .unwrap();
        let row = Tensor::from_iter([1.0f32; 3], &[1, 3])
            .unwrap()
            .to_device(&device)
            .unwrap();
        let transposed = matrix.transpose(0, 1).unwrap();
        let expanded = row.expand(&[2, 3]).unwrap();
        let double = Tensor::from_iter([1.0f64; 6], &[2, 3])
            .unwrap()
            .to_device(&device)
            .unwrap();

        assert!(!transposed.layout().is_contiguous());
        assert!(!expanded.layout().is_contiguous());

        for (name, operation) in [
            (
                "add",
                Tensor::add as fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
            ),
            ("mul", Tensor::mul),
        ] {
            refused(operation(&transposed, &transposed), name);
            refused(operation(&expanded, &matrix), name);
            refused(operation(&matrix, &row), name);
            refused(operation(&row, &matrix), name);
            refused(operation(&double, &double), name);
        }

        for host in [
            Tensor::from_iter([1.0f64; 6], &[2, 3]).unwrap(),
            Tensor::from_iter([F16::from_f32(1.0); 6], &[2, 3]).unwrap(),
            Tensor::from_iter([1i32; 6], &[2, 3]).unwrap(),
        ] {
            let left = host.to_device(&device).unwrap();
            let right = left.transpose(0, 1).unwrap();
            refused(left.matmul(&right), "matmul");
        }

        for (left_shape, right_shape) in [
            (&[3][..], &[3][..]),
            (&[3][..], &[3, 2][..]),
            (&[2, 3][..], &[3][..]),
            (&[1, 2, 3][..], &[1, 3, 2][..]),
            (&[2, 2, 3][..], &[3, 2][..]),
        ] {
            let left = Tensor::ones(left_shape)
                .unwrap()
                .to_device(&device)
                .unwrap();
            let right = Tensor::ones(right_shape)
                .unwrap()
                .to_device(&device)
                .unwrap();
            refused(left.matmul(&right), "matmul");
        }

        // Rejections do not disable supported work on this context.
        same_bits(&values(&matrix.add(&matrix).unwrap(), &runtime), &[2.0; 6]);
        same_bits(&values(&matrix.mul(&matrix).unwrap(), &runtime), &[1.0; 6]);
        same_bits(
            &values(&matrix.matmul(&transposed).unwrap(), &runtime),
            &[3.0; 4],
        );
    });
}

#[test]
fn add_vjp_stores_strided_seeds_but_rejects_their_repeated_accumulation() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        let logical_values = |tensor: &Tensor| {
            tensor
                .to_device(runtime.cpu_device().unwrap())
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        };

        let transposed = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let expanded = Tensor::from_iter([1.0f32, -2.0, 0.5], &[1, 3])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .expand(&[2, 3])
            .unwrap();

        for (seed, expected) in [
            (transposed, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]),
            (expanded, [1.0, -2.0, 0.5, 1.0, -2.0, 0.5]),
        ] {
            assert!(!seed.layout().is_contiguous());

            let left = Tensor::ones(&[2, 3])
                .unwrap()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = left.detach().requires_grad(true).unwrap();

            left.add(&right)
                .unwrap()
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(seed.clone())
                        .with_retain(false),
                )
                .unwrap();

            for input in [&left, &right] {
                let gradient = input.grad().unwrap();
                assert_eq!(gradient.device(), &device);
                assert!(!gradient.layout().is_contiguous());
                same_bits(&logical_values(&gradient), &expected);
            }

            let error = left
                .add(&right)
                .unwrap()
                .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                .expect_err("accumulating strided cotangents requires unsupported CUDA Add");
            domain_error(error, "add");

            // Failed accumulation must leave both previously published gradients intact.
            same_bits(&logical_values(&left.grad().unwrap()), &expected);
            same_bits(&logical_values(&right.grad().unwrap()), &expected);
        }
    });
}

#[test]
fn mul_vjp_rejects_strided_seeds_without_publishing_gradients() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        let transposed = Tensor::from_iter([1.0f32; 6], &[3, 2])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let expanded = Tensor::from_iter([1.0f32; 3], &[1, 3])
            .unwrap()
            .to_device(&device)
            .unwrap()
            .expand(&[2, 3])
            .unwrap();

        for seed in [transposed, expanded] {
            assert!(!seed.layout().is_contiguous());

            let left = Tensor::ones(&[2, 3])
                .unwrap()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = left.detach().requires_grad(true).unwrap();
            let output = left.mul(&right).unwrap();
            output.eval().unwrap();

            let error = output
                .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                .expect_err("the seed must be an eligible input of the CUDA Mul VJP");
            domain_error(error, "mul");
            assert!(left.grad().is_none());
            assert!(right.grad().is_none());
        }
    });
}

#[test]
fn dense_seeded_add_and_mul_gradients_accumulate_repeatedly_on_cuda() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        for (operation, factor) in [
            (
                Tensor::add as fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
                1.0,
            ),
            (Tensor::mul, 2.0),
        ] {
            let left = Tensor::full(&[2, 3], 2.0)
                .unwrap()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = left.detach().requires_grad(true).unwrap();
            let seed_values = [1.0f32, -2.0, 0.5, 3.0, -0.25, 4.0];
            let seed = Tensor::from_iter(seed_values, &[2, 3])
                .unwrap()
                .to_device(&device)
                .unwrap();

            for pass in 1..=3 {
                operation(&left, &right)
                    .unwrap()
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(seed.clone())
                            .with_retain(false),
                    )
                    .unwrap();

                let expected = seed_values.map(|value| value * factor * pass as f32);
                for input in [&left, &right] {
                    let gradient = input.grad().unwrap();
                    assert_eq!(gradient.device(), &device);
                    same_bits(&values(&gradient, &runtime), &expected);
                }
            }
        }
    });
}
