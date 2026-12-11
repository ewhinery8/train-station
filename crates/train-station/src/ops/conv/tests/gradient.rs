//! Seeded adjoint bits across K panels and the actual registered adjoint schedules.
use crate::ops::conv::tests::{tensor, values};
use crate::ops::shared::tests::test_support::team_limit;
use crate::{BackwardOptions, BuiltinCpuProvider, DispatchMode, Runtime, Tensor};
#[test]
fn adjoints_preserve_bits_across_k64_default_blocking_and_teams() {
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let run = |kernel: &str, config: &str, workers: u32| {
        let runtime = Runtime::builder()
            .cpu_execution(crate::CpuExecutionOptions::new().with_max_workers(4))
            .dispatch_mode(DispatchMode::force_schedule(
                (kernel, "1.0.0"),
                (config, workers),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        runtime.enter(|| {
            let input = tensor(&[2, 129, 131]);
            let weight = tensor(&[35, 129, 3]);
            let bias = tensor(&[35]);
            let output = input
                .conv1d(&weight, Some(&bias), Default::default())
                .unwrap();
            let seed = Tensor::from_iter(values(output.numel()), output.shape()).unwrap();
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    ..Default::default()
                })
                .unwrap();
            [input, weight, bias].map(|leaf| {
                leaf.grad()
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            })
        })
    };
    let baseline = run("conv1d_adjoint_cpu_scalar", "conv-serial-scalar", 1);
    for (configuration, workers) in [
        ("conv-serial-avx2", 1),
        ("conv-serial-avx2-k64", 1),
        ("conv-team2-avx2", 2),
        ("conv-team4-avx2", 4),
    ] {
        if workers > 1 && (!cfg!(feature = "parallel") || workers > team_limit()) {
            continue;
        }
        assert_eq!(
            run("conv1d_adjoint_cpu_avx2", configuration, workers),
            baseline
        );
    }
}

#[test]
fn nonfinite_input_adjoint_omits_absent_padding_and_stride_edges() {
    for (kernel, config, workers) in [
        ("conv1d_adjoint_cpu_scalar", "conv-serial-scalar", 1),
        ("conv1d_adjoint_cpu_avx2", "conv-serial-avx2", 1),
        ("conv1d_adjoint_cpu_avx2", "conv-serial-avx2-k64", 1),
        ("conv1d_adjoint_cpu_avx2", "conv-team4-avx2", 4),
    ] {
        if (kernel.ends_with("avx2") && !crate::ops::shared::simd::Isa::Avx2.host_available())
            || (workers > 1 && (!cfg!(feature = "parallel") || workers > team_limit()))
        {
            continue;
        }
        let runtime = Runtime::builder()
            .cpu_execution(crate::CpuExecutionOptions::new().with_max_workers(4))
            .dispatch_mode(DispatchMode::force_schedule(
                (kernel, "1.0.0"),
                (config, workers),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        runtime.enter(|| {
            for (channels, width, stride, padding) in [(35, 3, 1, 1), (129, 1, 2, 0)] {
                let input = Tensor::from_iter([1f32; 129], &[1, 1, 129])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let mut weights = vec![1f32; channels * width];
                *weights.last_mut().unwrap() = f32::INFINITY;
                let weight = Tensor::from_iter(weights, &[channels, 1, width]).unwrap();
                let output = input
                    .conv1d(
                        &weight,
                        None,
                        super::super::ConvOptions {
                            stride: [stride],
                            padding: super::super::ConvPadding::Zeros([padding]),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let seed = Tensor::from_iter(vec![1f32; output.numel()], output.shape()).unwrap();
                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        ..Default::default()
                    })
                    .unwrap();
                let gradient = input.grad().unwrap().to_vec::<f32>().unwrap();
                for (index, value) in gradient.into_iter().enumerate() {
                    let expected: f32 = if stride == 2 && index % 2 == 1 {
                        0.0
                    } else if width == 3 && index == 0 {
                        // Only the last (rightmost) weight is infinite.
                        70.0
                    } else {
                        f32::INFINITY
                    };
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "{config} index {index}"
                    );
                }
            }
        });
    }
}
