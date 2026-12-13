//! Bitwise invariance of canonical leaves and seeded VJPs.

use crate::dtype::{Bf16, F16};
use crate::gradtrack::BackwardOptions;
use crate::kernel::DispatchMode;
use crate::layout::SliceRange;
use crate::ops::{shared::simd::Isa, shared::tests::test_support::team_limit};
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

use super::super::NormOptions;
use crate::ops::norm::tests::{TestElement, input};

fn runtime(kernel: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .fusion(false)
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn configuration_result<S: TestElement>(extent: usize, gathered: bool) -> Vec<u64> {
    let shape = if gathered { [extent, 3] } else { [3, extent] };
    let values: Vec<_> = (0..extent * 3)
        .map(|index| ((index * 13 % 31) as f64 - 15.0) / 16.0)
        .collect();

    // The prefix establishes an offset even in the gathered layout.
    let mut prefixed = vec![S::encode(99.0)];
    prefixed.extend(values.into_iter().map(S::encode));
    let tensor = Tensor::from_slice(&prefixed)
        .unwrap()
        .slice(0, SliceRange::new(1, prefixed.len()))
        .unwrap()
        .reshape(&shape)
        .unwrap();

    let tensor = if gathered {
        tensor.transpose(0, 1).unwrap()
    } else {
        tensor
    };
    let tensor = tensor.requires_grad(true).unwrap();

    let mut result = Vec::new();
    for order in [
        0.0,
        0.5,
        1.0,
        2.0,
        3.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
    ] {
        tensor.zero_grad().unwrap();
        let output = tensor
            .norm_dims(&NormOptions::new(order, Some(Box::new([1])), true))
            .unwrap();
        result.extend(output.to_vec::<S>().unwrap().into_iter().map(S::bits));

        output
            .backward_with(BackwardOptions {
                seed: Some(input::<S>(&[0.5, -1.0, 1.5], &[3, 1])),
                ..BackwardOptions::default()
            })
            .unwrap();

        result.extend(
            tensor
                .grad()
                .unwrap()
                .to_vec::<S>()
                .unwrap()
                .into_iter()
                .map(S::bits),
        );
    }

    result
}

fn check_dispatch<S: TestElement>() {
    let scalar = runtime("norm_cpu_scalar", 1);

    for (kernel, isa) in [
        ("norm_cpu_scalar", None),
        ("norm_cpu_sse", Some(Isa::Sse)),
        ("norm_cpu_avx2", Some(Isa::Avx2)),
        ("norm_cpu_avx512", Some(Isa::Avx512)),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }
        for workers in [1, 2, 4] {
            let candidate = runtime(kernel, workers);
            for extent in [1, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025] {
                for gathered in [false, true] {
                    let expected = scalar.enter(|| configuration_result::<S>(extent, gathered));
                    let actual = candidate.enter(|| configuration_result::<S>(extent, gathered));

                    assert_eq!(
                        actual, expected,
                        "{kernel}, workers={workers}, extent={extent}, gathered={gathered}"
                    );
                }
            }
        }
    }
}

#[test]
fn typed_trees_and_vjps_are_bitwise_invariant_across_lanes_workers_offsets_and_tails() {
    check_dispatch::<f64>();
    check_dispatch::<F16>();
    check_dispatch::<Bf16>();
}

fn large_result<S: TestElement>() -> Vec<u64> {
    let extent = 32769;
    let values = (0..4 * extent).map(|index| S::encode(1.0 + (index % 31) as f64 / 32.0));
    let tensor = Tensor::from_iter(values, &[4, extent])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = tensor
        .norm_dims(&NormOptions::new(2.0, Some(Box::new([1])), false))
        .unwrap();
    let mut bits: Vec<_> = output
        .to_vec::<S>()
        .unwrap()
        .into_iter()
        .map(S::bits)
        .collect();

    output
        .backward_with(BackwardOptions {
            seed: Some(input::<S>(&[0.5, -1.0, 1.5, -2.0], &[4])),
            ..BackwardOptions::default()
        })
        .unwrap();

    bits.extend(
        tensor
            .grad()
            .unwrap()
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .map(S::bits),
    );

    bits
}

fn check_forced_teams<S: TestElement>() {
    let scalar = runtime("norm_cpu_scalar", 1);
    let expected = scalar.enter(large_result::<S>);

    for (kernel, isa) in [
        ("norm_cpu_scalar", None),
        ("norm_cpu_sse", Some(Isa::Sse)),
        ("norm_cpu_avx2", Some(Isa::Avx2)),
        ("norm_cpu_avx512", Some(Isa::Avx512)),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        for (workers, schedule) in [
            (1, "serial-reduction-tree"),
            (2, "team2-reduction-tree"),
            (4, "team4-reduction-tree"),
        ]
        .into_iter()
        .filter(|(workers, _)| {
            *workers == 1 || (cfg!(feature = "parallel") && *workers <= team_limit())
        }) {
            let candidate = Runtime::builder()
                .cpu_features(crate::runtime::CpuFeatures::ALL)
                .fusion(false)
                .dispatch_trace_limit(8)
                .dispatch_mode(DispatchMode::force_schedule(
                    (kernel, "1.0.0"),
                    (schedule, workers),
                ))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            assert_eq!(
                candidate.enter(large_result::<S>),
                expected,
                "{kernel}/{schedule}"
            );

            let paths = candidate.selected_paths();
            assert!(paths.iter().any(|path| path.workers() == workers));
        }
    }
}

#[test]
fn forced_serial_two_and_four_worker_schedules_preserve_forward_and_seeded_vjp_bits() {
    check_forced_teams::<f64>();
    check_forced_teams::<F16>();
    check_forced_teams::<Bf16>();
}

#[test]
fn typed_configuration_metadata_and_storage_boundaries_match_the_body() {
    use crate::dtype::{BF16_DTYPE, F16_DTYPE, F32_DTYPE, F64_DTYPE, I64_DTYPE};
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::TensorSpec;

    let options = NormOptions::new(2.0, Some(Box::new([1])), false);

    for dtype in [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE] {
        let width = dtype.element_stride();
        let input = crate::tensor::Layout::from_shape(&[3, 65], width).unwrap();
        let output = crate::tensor::Layout::from_shape(&[3], width).unwrap();
        let inputs = [TensorSpec::new(
            dtype.identity(),
            &input,
            crate::runtime::CPU_DEVICE,
        )];
        let outputs = [TensorSpec::new(
            dtype.identity(),
            &output,
            crate::runtime::CPU_DEVICE,
        )];
        let signature = KernelSignature {
            inputs: &inputs,
            outputs: &outputs,
            numerics: crate::operation::Numerics::STRICT,
        };

        assert!(super::super::norm_supports(&options, signature));
        let query = ConfigurationQuery::new(signature, None, 4);
        for lane in [
            IsaLane::Scalar,
            IsaLane::Sse,
            IsaLane::Avx2,
            IsaLane::Avx512,
        ] {
            let configurations = super::super::configurations(&options, query, lane);
            assert!(!configurations.is_empty());
            let accumulator_bytes = width.max(4);

            for configuration in configurations.as_slice() {
                assert_eq!(configuration.isa(), lane);
                assert_eq!(configuration.work().dtype_bytes(), accumulator_bytes as u16);
                assert_eq!(
                    configuration.work().lane_width(),
                    lane.lanes(accumulator_bytes) as u16
                );
            }
        }

        let wrong_shape = crate::tensor::Layout::from_shape(&[4], width).unwrap();
        let wrong_stride = crate::tensor::Layout::from_shape(&[3], width * 2).unwrap();
        let noncontiguous =
            crate::tensor::Layout::with_offset_strides(&[3], 0, &[(width * 2) as isize], width)
                .unwrap();
        for (identity, layout) in [
            (I64_DTYPE.identity(), &output),
            (dtype.identity(), &wrong_shape),
            (dtype.identity(), &wrong_stride),
            (dtype.identity(), &noncontiguous),
        ] {
            let invalid_outputs = [TensorSpec::new(
                identity,
                layout,
                crate::runtime::CPU_DEVICE,
            )];
            assert!(!super::super::norm_supports(
                &options,
                KernelSignature {
                    outputs: &invalid_outputs,
                    ..signature
                }
            ));
        }
    }
}
