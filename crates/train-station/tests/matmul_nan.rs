//! F32 Matmul NaN publication is independent of backend, blocking and layout.
use train_station::kernel::{
    ConfigurationQuery, DispatchMode, Kernel, KernelConfiguration, KernelSignature,
};
use train_station::kernels::{
    MatmulCpuAvx2Kernel, MatmulCpuAvx512Kernel, MatmulCpuScalarKernel, MatmulCpuSseKernel,
};
use train_station::operation::{Numerics, TensorSpec};
use train_station::ops::Matmul;
use train_station::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuFeatures};
use train_station::tensor::Layout;
use train_station::{BackwardOptions, BuiltinCpuProvider, F32_DTYPE, Runtime, SliceRange, Tensor};
const NAN: u32 = 0xffc00000;

fn runtime(features: CpuFeatures, dispatch: DispatchMode) -> Runtime {
    Runtime::builder()
        .fusion(false)
        .cpu_features(features)
        .dispatch_mode(dispatch)
        .cpu_execution(
            CpuExecutionOptions::new().with_max_workers(if cfg!(feature = "parallel") {
                4
            } else {
                1
            }),
        )
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn values(rows: usize, k: usize, columns: usize) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let left: Vec<_> = (0..rows * k)
        .map(|index| {
            if (index / k.max(1)).is_multiple_of(2) && index.is_multiple_of(k.max(1)) {
                f32::from_bits(if index % 3 == 0 {
                    0x7fc12345
                } else {
                    0xff812345
                })
            } else {
                (index % 13) as f32 * 0.125 - 0.5
            }
        })
        .collect();

    let right: Vec<_> = (0..k * columns)
        .map(|index| {
            if index / columns.max(1) + 1 == k && (index % columns.max(1)).is_multiple_of(3) {
                f32::from_bits(0x7f834567)
            } else {
                (index % 7) as f32 * 0.0625 - 0.125
            }
        })
        .collect();

    let expected = (0..rows * columns)
        .map(|index| {
            let row = index / columns;
            let column = index % columns;
            if k == 0 {
                0
            } else if row.is_multiple_of(2) || column.is_multiple_of(3) {
                NAN
            } else {
                ((0..k)
                    .map(|term| {
                        f64::from(left[row * k + term]) * f64::from(right[term * columns + column])
                    })
                    .sum::<f64>() as f32)
                    .to_bits()
            }
        })
        .collect();

    (left, right, expected)
}

fn matrix(values: &[f32], shape: (usize, usize), layout: usize) -> Tensor {
    match layout {
        0 => Tensor::from_iter(values.iter().copied(), &[shape.0, shape.1]).unwrap(),
        1 => Tensor::from_iter(
            (0..values.len())
                .map(|index| values[(index % shape.0.max(1)) * shape.1 + index / shape.0.max(1)]),
            &[shape.1, shape.0],
        )
        .unwrap()
        .transpose(0, 1)
        .unwrap(),
        _ => Tensor::from_iter(
            std::iter::once(123.0f32).chain(values.iter().copied()),
            &[values.len() + 1],
        )
        .unwrap()
        .slice(0, SliceRange::new(1, values.len() + 1))
        .unwrap()
        .reshape(&[shape.0, shape.1])
        .unwrap(),
    }
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn listed<K: Kernel<Attributes = Matmul>>(
    kernel: K,
    dimensions: (usize, usize, usize),
) -> Vec<KernelConfiguration> {
    let (rows, k, columns) = dimensions;
    let layouts = [
        Layout::from_shape(&[rows, k], 4).unwrap(),
        Layout::from_shape(&[k, columns], 4).unwrap(),
        Layout::from_shape(&[rows, columns], 4).unwrap(),
    ];
    let inputs = [
        TensorSpec::new(F32_DTYPE.identity(), &layouts[0], CPU_DEVICE),
        TensorSpec::new(F32_DTYPE.identity(), &layouts[1], CPU_DEVICE),
    ];
    let outputs = [TensorSpec::new(
        F32_DTYPE.identity(),
        &layouts[2],
        CPU_DEVICE,
    )];
    // The team this host grants: four, or three on a three-core macOS ARM64 runner.
    let probe = runtime(CpuFeatures::NONE, DispatchMode::automatic());
    let limit = probe.cpu_executor().client_worker_limit(probe.cpu_client()) as u32;

    kernel
        .configurations(
            &Matmul::new(false, false),
            ConfigurationQuery::new(
                KernelSignature {
                    inputs: &inputs,
                    outputs: &outputs,
                    numerics: Numerics::STRICT,
                },
                None,
                limit,
            ),
        )
        .as_slice()
        .to_vec()
}

#[test]
#[allow(clippy::print_stdout)]
fn literal_nan_outputs_across_every_available_kernel_schedule_and_tail() {
    let host = CpuFeatures::detect();
    let mut checked = 0;
    for dimensions in [
        (0, 7, 9),
        (3, 0, 7),
        (1, 1, 1),
        (5, 7, 9),
        (6, 19, 16),
        (7, 33, 17),
        (13, 255, 31),
        (14, 256, 32),
        (15, 257, 33),
        (17, 257, 65),
    ] {
        let (rows, k, columns) = dimensions;
        let (left, right, expected) = values(rows, k, columns);

        let mut paths = vec![(
            "matmul_cpu_scalar",
            listed(MatmulCpuScalarKernel, dimensions),
        )];
        if host.sse2() {
            paths.push(("matmul_cpu_sse", listed(MatmulCpuSseKernel, dimensions)));
        }
        if host.avx2() && host.fma() {
            paths.push(("matmul_cpu_avx2", listed(MatmulCpuAvx2Kernel, dimensions)));
        }
        if host.avx512f() && host.fma() {
            paths.push((
                "matmul_cpu_avx512",
                listed(MatmulCpuAvx512Kernel, dimensions),
            ));
        }

        for (kernel, configurations) in paths {
            for configuration in configurations {
                let dispatch = DispatchMode::force_schedule(
                    (kernel, "1.0.0"),
                    (configuration.identity().name(), configuration.workers()),
                );
                let runtime = runtime(host, dispatch);
                for layout in 0..3 {
                    runtime.enter(|| {
                        let left = matrix(&left, (rows, k), layout);
                        let right = matrix(&right, (k, columns), layout);
                        runtime.clear_selected_paths();

                        assert_eq!(
                            bits(&left.matmul(&right).unwrap()),
                            expected,
                            "{dimensions:?} {kernel} {configuration:?} layout{layout}"
                        );

                        let path = runtime.selected_paths()[0];
                        assert_eq!(path.name, kernel);
                        assert_eq!(path.configuration(), configuration.identity());
                        assert_eq!(path.workers(), configuration.workers());
                    });

                    checked += 1;
                }

                if dimensions == (17, 257, 65) {
                    println!(
                        "matmul_nan_packing_case={dimensions:?} kernel={kernel} configuration={configuration:?}"
                    );
                }
            }
        }
    }

    assert!(checked > 20);
    println!("matmul_nan_configuration_checks={checked} fail=0");
}

#[test]
fn rank_projection_batch_broadcast_empty_and_signed_zero_keep_the_contract() {
    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        let runtime = runtime(features, DispatchMode::automatic());
        runtime.enter(|| {
            let nan = Tensor::from_slice(&[f32::from_bits(0xff812345), 1.0]).unwrap();
            let finite = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
            assert_eq!(bits(&nan.matmul(&finite).unwrap()), vec![NAN]);
            let matrix = finite.reshape(&[2, 1]).unwrap();
            assert_eq!(bits(&nan.matmul(&matrix).unwrap()), vec![NAN]);
            assert_eq!(
                bits(&matrix.transpose(0, 1).unwrap().matmul(&nan).unwrap()),
                vec![NAN]
            );

            let batched = nan.reshape(&[1, 1, 2]).unwrap().expand(&[2, 3, 2]).unwrap();
            assert_eq!(
                bits(&batched.matmul(&matrix.unsqueeze(0).unwrap()).unwrap()),
                vec![NAN; 6]
            );

            let tiny = Tensor::from_slice(&[f32::from_bits(0x80000001)]).unwrap();
            let half = Tensor::from_slice(&[0.5f32]).unwrap();
            // One output column is a sum tree whose absent lanes add nothing, so a lone
            // product that underflows to `-0.0` is published as it is.
            assert_eq!(bits(&tiny.matmul(&half).unwrap()), vec![0x80000000]);
            // A product that is exactly `-0.0` meets the `+0.0` every contraction starts from.
            let minus = Tensor::from_slice(&[-1.0f32]).unwrap();
            let nothing = Tensor::from_slice(&[0.0f32]).unwrap();
            assert_eq!(bits(&minus.matmul(&nothing).unwrap()), vec![0]);
            // With more than one output column the chain keeps the negative zero as well.
            let pair = Tensor::from_slice(&[0.5f32, 0.5]).unwrap();
            assert_eq!(
                bits(
                    &tiny
                        .reshape(&[1, 1])
                        .unwrap()
                        .matmul(&pair.reshape(&[1, 2]).unwrap())
                        .unwrap()
                ),
                vec![0x80000000; 2]
            );

            let empty = Tensor::zeros(&[0]).unwrap();
            assert_eq!(bits(&empty.matmul(&empty).unwrap()), vec![0]);

            let invalid = Tensor::from_slice(&[f32::INFINITY]).unwrap();
            let zero = Tensor::from_slice(&[0.0f32]).unwrap();
            assert_eq!(bits(&invalid.matmul(&zero).unwrap()), vec![NAN]);
        });
    }
}

#[test]
fn independent_finite_seeded_gradients_and_nonfinite_seed_publication() {
    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        let runtime = runtime(features, DispatchMode::automatic());
        runtime.enter(|| {
            for exceptional in [false, true] {
                let (rows, k, columns) = (7, 19, 17);

                let left_values: Vec<_> = (0..rows * k)
                    .map(|i| (i % 7) as f32 * 0.125 - 0.25)
                    .collect();
                let right_values: Vec<_> = (0..k * columns)
                    .map(|i| (i % 11) as f32 * 0.0625 - 0.125)
                    .collect();
                let seed_values: Vec<_> = (0..rows * columns)
                    .map(|i| {
                        if exceptional && i % columns == 0 {
                            f32::from_bits(0x7fc12345)
                        } else {
                            (i % 5) as f32 * 0.25 - 0.5
                        }
                    })
                    .collect();

                let left = Tensor::from_iter(left_values.iter().copied(), &[rows, k])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let right = Tensor::from_iter(right_values.iter().copied(), &[k, columns])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let result = left.matmul(&right).unwrap();
                result
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(
                                Tensor::from_iter(seed_values.iter().copied(), &[rows, columns])
                                    .unwrap(),
                            )
                            .with_retain(false),
                    )
                    .unwrap();

                let expected_left: Vec<_> = (0..rows * k)
                    .map(|i| {
                        if exceptional {
                            NAN
                        } else {
                            ((0..columns)
                                .map(|column| {
                                    f64::from(seed_values[i / k * columns + column])
                                        * f64::from(right_values[i % k * columns + column])
                                })
                                .sum::<f64>() as f32)
                                .to_bits()
                        }
                    })
                    .collect();
                let expected_right: Vec<_> = (0..k * columns)
                    .map(|i| {
                        if exceptional && i % columns == 0 {
                            NAN
                        } else {
                            ((0..rows)
                                .map(|row| {
                                    f64::from(left_values[row * k + i / columns])
                                        * f64::from(seed_values[row * columns + i % columns])
                                })
                                .sum::<f64>() as f32)
                                .to_bits()
                        }
                    })
                    .collect();

                assert_eq!(bits(&left.grad().unwrap()), expected_left);
                assert_eq!(bits(&right.grad().unwrap()), expected_right);
            }
        });
    }
}
