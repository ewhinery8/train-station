//! Dtype precision, one final half rounding, seeded demand and forced schedules.
use super::super::{ConvOptions, ConvPadding};
use crate::kernel::DispatchMode;
use crate::ops::shared::tests::test_support::team_limit;
use crate::{BackwardOptions, Bf16, BuiltinCpuProvider, F16, Runtime, Tensor};

#[test]
fn f64_forward_and_seeded_adjoints_keep_the_low_bits() {
    let small = 2f64.powi(-40);
    let input = Tensor::from_iter([1.0 + small, 2.0, 3.0], &[1, 1, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let weight = Tensor::from_iter([2f64, 3.0], &[1, 1, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let bias = Tensor::from_slice(&[1f64])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let output = input
        .conv1d(&weight, Some(&bias), ConvOptions::default())
        .unwrap();
    assert_eq!(output.to_vec::<f64>().unwrap(), [9.0 + 2.0 * small, 14.0]);

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_iter([1f64, -2.0], &[1, 1, 2]).unwrap()),
            ..Default::default()
        })
        .unwrap();

    assert_eq!(
        input.grad().unwrap().to_vec::<f64>().unwrap(),
        [2.0, -1.0, -6.0]
    );
    assert_eq!(
        weight.grad().unwrap().to_vec::<f64>().unwrap(),
        [-3.0 + small, -4.0]
    );
    assert_eq!(bias.grad().unwrap().to_vec::<f64>().unwrap(), [-1.0]);
}

macro_rules! half_checks {
    ($test:ident, $storage:ty, $large:expr) => {
        #[test]
        fn $test() {
            let mut values = vec![<$storage>::from_f32(0.0); 129];
            values[0] = <$storage>::from_f32($large);
            values[64] = <$storage>::from_f32(1.0);
            values[128] = <$storage>::from_f32(-$large);
            let input = Tensor::from_iter(values.clone(), &[1, 129, 1])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let weight = Tensor::from_iter(vec![<$storage>::from_f32(1.0); 129], &[1, 129, 1])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let bias = Tensor::from_slice(&[<$storage>::from_f32(1.0)])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = input
                .conv1d(&weight, Some(&bias), ConvOptions::default())
                .unwrap();
            assert_eq!(output.to_vec::<$storage>().unwrap()[0].to_f32(), 2.0);

            output
                .backward_with(BackwardOptions {
                    seed: Some(
                        Tensor::from_iter([<$storage>::from_f32(-0.5)], &[1, 1, 1]).unwrap(),
                    ),
                    ..Default::default()
                })
                .unwrap();

            assert!(
                input
                    .grad()
                    .unwrap()
                    .to_vec::<$storage>()
                    .unwrap()
                    .iter()
                    .all(|value| value.to_f32() == -0.5)
            );

            let gradients = weight.grad().unwrap().to_vec::<$storage>().unwrap();
            for (actual, primal) in gradients.iter().zip(values) {
                assert_eq!(actual.to_f32(), -0.5 * primal.to_f32());
            }
            assert_eq!(
                bias.grad().unwrap().to_vec::<$storage>().unwrap()[0].to_f32(),
                -0.5
            );

            // Bias demand saves neither input nor weight. Canonical F32 summation
            // must finish before the result returns to the primal storage dtype.
            let input =
                Tensor::from_iter(vec![<$storage>::from_f32(1.0); 129], &[1, 1, 129]).unwrap();
            let weight = Tensor::from_iter([<$storage>::from_f32(1.0)], &[1, 1, 1]).unwrap();
            let bias = Tensor::from_slice(&[<$storage>::from_f32(0.0)])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = input
                .conv1d(&weight, Some(&bias), ConvOptions::default())
                .unwrap();

            let mut seed = vec![<$storage>::from_f32(0.0); 129];
            seed[0] = <$storage>::from_f32($large);
            seed[64] = <$storage>::from_f32(1.0);
            seed[128] = <$storage>::from_f32(-$large);
            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter(seed, output.shape()).unwrap()),
                    ..Default::default()
                })
                .unwrap();

            assert_eq!(
                bias.grad().unwrap().to_vec::<$storage>().unwrap()[0].to_f32(),
                1.0
            );
            assert!(input.grad().is_none());
            assert!(weight.grad().is_none());
        }
    };
}
half_checks!(
    f16_rounds_once_after_contraction_and_bias_reduction,
    F16,
    2048.0
);
half_checks!(
    bf16_rounds_once_after_contraction_and_bias_reduction,
    Bf16,
    256.0
);

fn configuration_result<S: crate::Element + super::super::element::Element>(
    kernel: &str,
    schedule: (&str, u32),
    convert: impl Fn(f32) -> S,
) -> Vec<Vec<S>> {
    let runtime = Runtime::builder()
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_mode(DispatchMode::force_schedule((kernel, "1.0.0"), schedule))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::from_iter(
            crate::ops::conv::tests::values(2 * 3 * 67)
                .into_iter()
                .map(&convert),
            &[2, 3, 67],
        )
        .unwrap()
        .index(&[
            crate::IndexSpec::Ellipsis,
            crate::IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            },
        ])
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let weight = Tensor::from_iter(
            crate::ops::conv::tests::values(9 * 3 * 3)
                .into_iter()
                .map(&convert),
            &[9, 3, 3],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let bias = Tensor::from_iter(
            crate::ops::conv::tests::values(9).into_iter().map(&convert),
            &[9],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();

        let output = input
            .conv1d(
                &weight,
                Some(&bias),
                ConvOptions {
                    padding: ConvPadding::Zeros([1]),
                    ..Default::default()
                },
            )
            .unwrap();
        let values = output.to_vec::<S>().unwrap();
        let seed = Tensor::from_iter(
            crate::ops::conv::tests::values(output.numel())
                .into_iter()
                .map(convert),
            output.shape(),
        )
        .unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..Default::default()
            })
            .unwrap();

        vec![
            values,
            input.grad().unwrap().to_vec::<S>().unwrap(),
            weight.grad().unwrap().to_vec::<S>().unwrap(),
            bias.grad().unwrap().to_vec::<S>().unwrap(),
        ]
    })
}

#[test]
fn real_dtype_forward_and_adjoint_schedules_preserve_bits() {
    let mut kernels = vec!["conv1d_cpu_scalar", "conv1d_adjoint_cpu_scalar"];
    let host = crate::runtime::CpuFeatures::detect();
    if host.avx2() && host.fma() {
        kernels.extend(["conv1d_cpu_avx2", "conv1d_adjoint_cpu_avx2"]);
    }

    // The widest team this host grants: four, or two on a host with two or three cores.
    let workers = match team_limit() {
        _ if !cfg!(feature = "parallel") => 1,
        limit if limit >= 4 => 4,
        limit if limit >= 2 => 2,
        _ => 1,
    };
    let baseline64 =
        configuration_result("conv1d_cpu_scalar", ("conv-serial-wide-k64", 1), f64::from);
    let baseline16 = configuration_result(
        "conv1d_cpu_scalar",
        ("conv-serial-wide-k64", 1),
        F16::from_f32,
    );
    let baseline_bf = configuration_result(
        "conv1d_cpu_scalar",
        ("conv-serial-wide-k64", 1),
        Bf16::from_f32,
    );

    for kernel in kernels {
        for count in [1, workers] {
            let name = match count {
                1 => "conv-serial-wide-k32",
                2 => "conv-team2-wide-k32",
                _ => "conv-team4-wide-k32",
            };

            let got = configuration_result(kernel, (name, count), f64::from);
            for (actual, expected) in got.iter().flatten().zip(baseline64.iter().flatten()) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }

            assert_eq!(
                configuration_result(kernel, (name, count), F16::from_f32),
                baseline16
            );
            assert_eq!(
                configuration_result(kernel, (name, count), Bf16::from_f32),
                baseline_bf
            );
        }
    }
}

#[test]
fn convolution_rejects_mixed_real_dtypes_at_inference() {
    let input = Tensor::from_iter([1f64], &[1, 1, 1]).unwrap();
    let weight = Tensor::from_iter([1f32], &[1, 1, 1]).unwrap();
    assert_eq!(
        input
            .conv1d(&weight, None, ConvOptions::default())
            .err()
            .unwrap()
            .kind(),
        crate::ErrorKind::Dtype
    );
}
