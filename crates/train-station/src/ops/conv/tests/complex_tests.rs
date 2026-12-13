use crate::dtype::Complex;
use crate::ops::shared::tests::test_support::team_limit;
use crate::{BackwardOptions, C64, C128, ConvOptions, ConvPadding, Tensor};

fn pointwise<C: Complex + std::fmt::Debug>() {
    for tracking in [1, 2, 4, 7] {
        let x = C::from_parts(2.0, -1.0);
        let w = C::from_parts(-0.5, 0.25);
        let bias_value = C::from_parts(0.125, -0.25);
        let seed_value = C::from_parts(0.75, -0.5);
        let input = Tensor::from_iter([x], &[1, 1, 1])
            .unwrap()
            .requires_grad(tracking & 1 != 0)
            .unwrap();
        let weight = Tensor::from_iter([w], &[1, 1, 1])
            .unwrap()
            .requires_grad(tracking & 2 != 0)
            .unwrap();
        let bias = Tensor::from_slice(&[bias_value])
            .unwrap()
            .requires_grad(tracking & 4 != 0)
            .unwrap();

        let output = input
            .conv1d(&weight, Some(&bias), ConvOptions::default())
            .unwrap();
        assert_eq!(output.to_vec::<C>().unwrap(), [x * w + bias_value]);

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter([seed_value], output.shape()).unwrap()),
                ..Default::default()
            })
            .unwrap();

        for (bit, primal, expected) in [
            (1, &input, seed_value * w.conj()),
            (2, &weight, x.conj() * seed_value),
            (4, &bias, seed_value),
        ] {
            if tracking & bit == 0 {
                assert!(primal.grad().is_none());
            } else {
                assert_eq!(primal.grad().unwrap().to_vec::<C>().unwrap(), [expected]);
            }
        }
    }
}

#[test]
fn c64_pointwise_vjp_conjugates_only_the_opposite_primal() {
    pointwise::<C64>();
}
#[test]
fn c128_pointwise_vjp_conjugates_only_the_opposite_primal() {
    pointwise::<C128>();
}

fn geometry<C: Complex + std::fmt::Debug>() {
    let x = C::from_parts(0.5, 0.25);
    let w = C::from_parts(-0.5, 0.125);
    let input = Tensor::from_iter([x; 12], &[1, 2, 2, 3]).unwrap();
    let weight = Tensor::from_iter([w; 4], &[2, 1, 1, 2]).unwrap();

    let output = input
        .conv2d(
            &weight,
            None,
            ConvOptions {
                groups: 2,
                padding: ConvPadding::Same,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(output.shape(), [1, 2, 2, 3]);

    for (index, value) in output.to_vec::<C>().unwrap().into_iter().enumerate() {
        assert_eq!(
            value,
            (x * w).scale_real(if index % 3 == 2 { 1.0 } else { 2.0 })
        );
    }

    let empty = Tensor::from_iter(std::iter::empty::<C>(), &[0, 2, 2, 3]).unwrap();
    assert_eq!(
        empty
            .conv2d(
                &weight,
                None,
                ConvOptions {
                    groups: 2,
                    ..Default::default()
                }
            )
            .unwrap()
            .numel(),
        0
    );
}

#[test]
fn complex_grouped_same_padding_and_empty_batches_keep_geometry() {
    geometry::<C64>();
    geometry::<C128>();
}

fn configured<C: Complex>(workers: u32, kernel: &str) -> Vec<(u64, u64)> {
    let schedule = if workers == 1 {
        "conv-complex-serial"
    } else {
        "conv-complex-team4"
    };

    let runtime = crate::Runtime::builder()
        .cpu_execution(crate::runtime::CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (schedule, workers),
        ))
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let input = Tensor::from_iter(
            (0..2 * 3 * 17)
                .map(|index| C::from_parts((index % 13) as f64 / 16.0, (index % 7) as f64 / 32.0)),
            &[2, 3, 17],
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
            (0..5 * 3 * 3).map(|index| C::from_parts((index % 7) as f64 / 16.0, -0.25)),
            &[5, 3, 3],
        )
        .unwrap()
        .requires_grad(true)
        .unwrap();
        let bias = Tensor::from_iter([C::from_parts(0.25, -0.125); 5], &[5])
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
        let seed = Tensor::from_iter(
            (0..output.numel()).map(|index| C::from_parts((index % 11) as f64 / 16.0, -0.25)),
            output.shape(),
        )
        .unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..Default::default()
            })
            .unwrap();

        [
            output,
            input.grad().unwrap(),
            weight.grad().unwrap(),
            bias.grad().unwrap(),
        ]
        .iter()
        .flat_map(|tensor| tensor.to_vec::<C>().unwrap())
        .map(|value| {
            let (real, imaginary) = value.parts();
            (real.to_bits(), imaginary.to_bits())
        })
        .collect()
    })
}

#[test]
fn complex_tiles_and_requested_adjoint_teams_preserve_bits() {
    for kernel in [
        "conv1d_complex_cpu_scalar",
        "conv1d_complex_adjoint_cpu_scalar",
    ] {
        // The only team schedule has four workers, which a host with fewer cores does not grant.
        if cfg!(feature = "parallel") && team_limit() >= 4 {
            assert_eq!(configured::<C64>(1, kernel), configured::<C64>(4, kernel));
            assert_eq!(configured::<C128>(1, kernel), configured::<C128>(4, kernel));
        } else {
            assert!(!configured::<C64>(1, kernel).is_empty());
            assert!(!configured::<C128>(1, kernel).is_empty());
        }
    }
}

#[test]
fn complex_infinite_weight_keeps_native_gauss_nan_reconstruction() {
    let input = Tensor::from_iter([C128::new(1.0, 0.0)], &[1, 1, 1]).unwrap();
    let weight = Tensor::from_iter([C128::new(f64::INFINITY, 0.0)], &[1, 1, 1]).unwrap();
    let output = input
        .conv1d(&weight, None, ConvOptions::default())
        .unwrap()
        .to_vec::<C128>()
        .unwrap();
    assert!(output[0].re.is_nan() && output[0].im.is_nan());
}
