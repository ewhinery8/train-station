#![cfg(feature = "cuda")]
//! Real-device public-provider acceptance. Run serially.
mod fused_support;
mod offset_readback;
mod tall_matmul;
mod unsupported_domains;
use fused_support::values;
use train_station::cuda::CudaProvider;
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn runtime() -> (Runtime, train_station::DeviceInstance) {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();
    let provider = CudaProvider::try_new(0, "acceptance").unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    (builder.build().unwrap(), device)
}

fn same_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "lane {index}");
    }
}

#[test]
fn add_scalars_vectors_tails_exceptional_payloads_and_seeded_accumulation() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        let left_values = [
            1.25,
            -0.0,
            f32::INFINITY,
            f32::from_bits(0xffa12345),
            f32::from_bits(1),
        ];
        let right_values = [
            2.5,
            -0.0,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc45678),
            f32::from_bits(1),
        ];

        for count in [0, 1, 3, 4, 5, 1023, 1024, 1025, 8193] {
            let left_host: Vec<f32> = left_values.into_iter().cycle().take(count).collect();
            let right_host: Vec<f32> = right_values.into_iter().cycle().take(count).collect();

            let cpu = Tensor::from_iter(left_host.iter().copied(), &[count])
                .unwrap()
                .add(&Tensor::from_iter(right_host.iter().copied(), &[count]).unwrap())
                .unwrap();

            let left = Tensor::from_iter(left_host, &[count])
                .unwrap()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = Tensor::from_iter(right_host, &[count])
                .unwrap()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = left.add(&right).unwrap();
            same_bits(
                &values(&output, &runtime),
                cpu.host_read::<f32>().unwrap().as_ref(),
            );

            let seed_values: Vec<f32> = [
                0.25,
                -1.5,
                -0.0,
                2.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0xffc12345),
            ]
            .into_iter()
            .cycle()
            .take(count)
            .collect();

            let seed = Tensor::from_iter(seed_values.iter().copied(), &[count])
                .unwrap()
                .to_device(&device)
                .unwrap();

            output
                .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                .unwrap();

            same_bits(&values(&left.grad().unwrap(), &runtime), &seed_values);
            same_bits(&values(&right.grad().unwrap(), &runtime), &seed_values);

            let repeated = left.add(&right).unwrap();
            let seed = Tensor::from_iter(seed_values.iter().copied(), &[count])
                .unwrap()
                .to_device(&device)
                .unwrap();
            repeated
                .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                .unwrap();

            let host_seed = Tensor::from_iter(seed_values, &[count]).unwrap();
            let doubled = host_seed.add(&host_seed).unwrap();
            same_bits(
                &values(&left.grad().unwrap(), &runtime),
                doubled.host_read::<f32>().unwrap().as_ref(),
            );
        }

        let scalar = Tensor::scalar(-0.0f32).unwrap().to_device(&device).unwrap();
        same_bits(&values(&scalar.add(&scalar).unwrap(), &runtime), &[-0.0]);
        let tracked = scalar.requires_grad(true).unwrap();
        tracked.add(&tracked).unwrap().backward().unwrap();
        same_bits(&values(&tracked.grad().unwrap(), &runtime), &[2.0]);

        let base = Tensor::from_iter(data(258, 1), &[258])
            .unwrap()
            .to_device(&device)
            .unwrap();
        let offset = base.narrow(0, 1, 257).unwrap();
        let expected: Vec<_> = data(258, 1)
            .into_iter()
            .skip(1)
            .map(|value| value + value)
            .collect();
        same_bits(&values(&offset.add(&offset).unwrap(), &runtime), &expected);

        let matrix = Tensor::ones(&[3, 5]).unwrap().to_device(&device).unwrap();
        let transposed = matrix.transpose(0, 1).unwrap();
        assert!(
            transposed
                .add(&transposed)
                .and_then(|out| out.eval().map(|_| ()))
                .is_err()
        );
    });
}

fn data(count: usize, offset: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (((index + offset) % 17) as i32 - 8) as f32 * 0.125)
        .collect()
}

#[test]
fn matmul_tile_tails_zero_inner_transposes_and_both_seeded_vjps() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        for (rows, inner, columns) in [
            (0, 3, 5),
            (3, 5, 0),
            (3, 0, 5),
            (1, 1, 1),
            (3, 7, 5),
            (31, 31, 31),
            (32, 32, 32),
            (33, 33, 33),
            (37, 63, 29),
            (2_097_120, 0, 0),
            (2_097_120, 0, 1),
            (2_097_120, 1, 0),
            (2_097_120, 1, 1),
        ] {
            let left_host = Tensor::from_iter(data(rows * inner, 0), &[rows, inner])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right_host = Tensor::from_iter(data(inner * columns, 3), &[inner, columns])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let left = left_host
                .detach()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = right_host
                .detach()
                .to_device(&device)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let expected = left_host.matmul(&right_host).unwrap();
            let actual = left.matmul(&right).unwrap();

            same_bits(
                &values(&actual, &runtime),
                expected.host_read::<f32>().unwrap().as_ref(),
            );

            let seed = Tensor::from_iter(data(rows * columns, 5), &[rows, columns]).unwrap();
            let cuda_seed = seed.to_device(&device).unwrap();

            expected
                .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                .unwrap();
            actual
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(cuda_seed)
                        .with_retain(false),
                )
                .unwrap();

            same_bits(
                &values(&left.grad().unwrap(), &runtime),
                left_host
                    .grad()
                    .unwrap()
                    .host_read::<f32>()
                    .unwrap()
                    .as_ref(),
            );
            same_bits(
                &values(&right.grad().unwrap(), &runtime),
                right_host
                    .grad()
                    .unwrap()
                    .host_read::<f32>()
                    .unwrap()
                    .as_ref(),
            );
        }

        let exceptional = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc12345),
            f32::from_bits(1),
        ];

        let left_host = Tensor::from_iter(exceptional, &[2, 3]).unwrap();
        let right_host = Tensor::from_iter([1.0f32, -1.0, 0.0, 1.0, -0.0, 2.0], &[3, 2]).unwrap();

        same_bits(
            &values(
                &left_host
                    .to_device(&device)
                    .unwrap()
                    .matmul(&right_host.to_device(&device).unwrap())
                    .unwrap(),
                &runtime,
            ),
            left_host
                .matmul(&right_host)
                .unwrap()
                .host_read::<f32>()
                .unwrap()
                .as_ref(),
        );
    });
}

#[test]
fn default_device_native_constants_and_explicit_domain_rejections() {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();
    let provider = CudaProvider::try_new(0, "defaults").unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let runtime = builder.default_device(device).build().unwrap();

    let mut other_builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let other_device = provider.install_device(&mut other_builder).unwrap();
    let other_runtime = other_builder.build().unwrap();

    assert_ne!(device, other_device);
    let foreign_request = train_station::memory::AllocationRequest::new(64, 64, other_device)
        .with_kind(train_station::runtime::MemoryKind::Device);

    assert!(
        runtime
            .catalog()
            .device_backend(device)
            .unwrap()
            .allocate(&foreign_request)
            .is_err()
    );

    let backend = runtime.catalog().device_backend(device).unwrap();
    for alignment in [0, 3, 512] {
        assert!(
            backend
                .allocate(
                    &(foreign_request)
                        .with_device(device)
                        .with_alignment(alignment)
                )
                .is_err()
        );
    }

    drop(other_runtime);

    runtime.enter(|| {
        for count in [0, 1, 257, 1025] {
            for fill in [
                0.0,
                -0.0,
                1.0,
                f32::from_bits(1),
                f32::from_bits(0x7fc12345),
            ] {
                let tensor = Tensor::full(&[count], fill).unwrap();
                assert_eq!(tensor.device(), &device);
                same_bits(&values(&tensor, &runtime), &vec![fill; count]);
            }
        }

        let left_host = Tensor::ones(&[2, 3]).unwrap();
        let right_host = Tensor::ones(&[1, 3]).unwrap();

        let error = left_host
            .add(&right_host)
            .and_then(|output| output.eval().map(|_| ()))
            .err()
            .unwrap();
        assert!(error.message().contains("add") && error.message().contains("cuda"));

        let error = left_host
            .mul(&right_host)
            .and_then(|output| output.eval().map(|_| ()))
            .err()
            .unwrap();
        assert!(error.message().contains("mul") && error.message().contains("cuda"));

        let batched = Tensor::ones(&[1, 2, 3]).unwrap();
        assert!(
            batched
                .matmul(&Tensor::ones(&[1, 3, 2]).unwrap())
                .and_then(|out| out.eval().map(|_| ()))
                .is_err()
        );
    });
}

#[test]
fn negative_stride_operand_leaf_preserves_forward_and_seeded_vjps() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        let specs = [
            train_station::IndexSpec::Slice {
                start: None,
                end: None,
                step: 1,
            },
            train_station::IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            },
        ];

        let base = Tensor::from_iter(data(21, 2), &[3, 7]).unwrap();
        let host_left = base.index(&specs).unwrap().requires_grad(true).unwrap();
        let left = base
            .to_device(&device)
            .unwrap()
            .index(&specs)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        assert!(
            left.layout()
                .byte_strides()
                .iter()
                .any(|&stride| stride < 0)
        );

        let host_right = Tensor::from_iter(data(35, 4), &[7, 5])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = host_right
            .detach()
            .to_device(&device)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let expected = host_left.matmul(&host_right).unwrap();
        let actual = left.matmul(&right).unwrap();

        same_bits(
            &values(&actual, &runtime),
            expected.host_read::<f32>().unwrap().as_ref(),
        );

        let seed = Tensor::from_iter(data(15, 8), &[5, 3])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let cuda_seed = seed.to_device(&device).unwrap();

        expected
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap();
        actual
            .backward_with(
                BackwardOptions::new()
                    .with_seed(cuda_seed)
                    .with_retain(false),
            )
            .unwrap();

        same_bits(
            &values(&left.grad().unwrap(), &runtime),
            host_left
                .grad()
                .unwrap()
                .host_read::<f32>()
                .unwrap()
                .as_ref(),
        );
        same_bits(
            &values(&right.grad().unwrap(), &runtime),
            host_right
                .grad()
                .unwrap()
                .host_read::<f32>()
                .unwrap()
                .as_ref(),
        );
    });
}

#[test]
fn matmul_preserves_fma_cancellation_subnormals_and_special_values() {
    let (runtime, device) = runtime();
    runtime.enter(|| {
        let cases = [
            (vec![f32::from_bits(1)], vec![1.0]),
            (vec![f32::MIN_POSITIVE], vec![0.5]),
            (vec![-0.0], vec![1.0]),
            (vec![f32::MAX], vec![2.0]),
            (vec![f32::INFINITY], vec![0.0]),
            (
                vec![-1.0, f32::from_bits(0x3f800001)],
                vec![1.0, f32::from_bits(0x3f7ffffe)],
            ),
        ];

        for (left_values, right_values) in cases {
            let inner = left_values.len();
            let host_left = Tensor::from_iter(left_values, &[1, inner]).unwrap();
            // Two equal output columns: both providers then run the ascending-K chain. With
            // one output column the CPU sums on the fused tree and this provider does not.
            let host_right = Tensor::from_iter(
                right_values.iter().flat_map(|&value| [value, value]),
                &[inner, 2],
            )
            .unwrap();
            let expected = host_left.matmul(&host_right).unwrap();

            if inner == 2 {
                assert_ne!(expected.host_read::<f32>().unwrap().as_ref()[0], 0.0);
            }

            let actual = host_left
                .to_device(&device)
                .unwrap()
                .matmul(&host_right.to_device(&device).unwrap())
                .unwrap();

            same_bits(
                &values(&actual, &runtime),
                expected.host_read::<f32>().unwrap().as_ref(),
            );
        }
    });
}

#[test]
fn context_distinction_staged_copy_and_runtime_input_module_drop() {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap();
    let first = CudaProvider::try_new(0, "first").unwrap();
    let second = CudaProvider::try_new(0, "second").unwrap();
    let first_device = first.install_device(&mut builder).unwrap();
    let second_device = second.install_device(&mut builder).unwrap();

    assert_ne!(first_device.identity(), second_device.identity());
    let runtime = builder.build().unwrap();

    let output = runtime.enter(|| {
        let source = Tensor::from_iter(data(8193, 0), &[8193]).unwrap();
        let first = source.to_device(&first_device).unwrap();
        let second = first.to_device(&second_device).unwrap();

        same_bits(&values(&second, &runtime), &data(8193, 0));
        let output = second.add(&second).unwrap();
        output.eval().unwrap();
        drop((first, second, source));
        output
    });

    drop((first, second, runtime));

    // Tensor's exact runtime/catalog plus opaque allocations retain native code
    // and context after all caller-owned provider/runtime/input handles disappear.
    output.eval().unwrap();
    drop(output);
}
