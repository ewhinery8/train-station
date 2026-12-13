//! Published half products and saved half log-probabilities in the probability composite.

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BackwardOptions, Bf16, BuiltinCpuProvider, CrossEntropyOptions, Dtype, F16,
    F16_DTYPE, LossReduction, Runtime, Tensor,
};

const TARGET: [f64; 4] = [0.125, 0.25, 0.375, 0.25];
const WEIGHT: [f64; 4] = [0.5, 2.0, 1.0, 0.25];

fn rounded(value: f64, dtype: &Dtype) -> f64 {
    f64::from(if dtype == &F16_DTYPE {
        F16::from_f32(value as f32).to_f32()
    } else {
        Bf16::from_f32(value as f32).to_f32()
    })
}

fn tensor(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn words(tensor: &Tensor) -> Vec<u16> {
    if tensor.dtype() == &F16_DTYPE {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .into_iter()
            .map(F16::to_bits)
            .collect()
    } else {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .into_iter()
            .map(Bf16::to_bits)
            .collect()
    }
}

fn definition(dtype: &Dtype, rows: usize, options: CrossEntropyOptions) -> [Vec<f64>; 4] {
    let stored = |value| rounded(value, dtype);
    let logarithm = stored(-4.0f64.ln());
    let smoothing = options.label_smoothing();
    let targets: Vec<_> = TARGET
        .iter()
        .map(|&target| {
            if smoothing == 0.0 {
                target
            } else {
                stored(stored(target * (1.0 - smoothing)) + smoothing / 4.0)
            }
        })
        .collect();
    let products: Vec<_> = targets
        .iter()
        .zip(WEIGHT)
        .map(|(&target, weight)| stored(stored(logarithm * target) * weight))
        .collect();
    let total: f64 = products.iter().sum();
    let output = match options.reduction() {
        LossReduction::None => vec![-stored(total); rows],
        LossReduction::Sum => vec![-stored(total * rows as f64)],
        LossReduction::Mean => vec![stored(-stored(total * rows as f64) / rows as f64)],
    };

    let mut logits_gradient = Vec::new();
    let mut target_gradient = Vec::new();
    let mut weight_gradient = vec![0.0; 4];

    for row in 0..rows {
        let incoming = if options.reduction() == LossReduction::None {
            [0.5, -0.75, 1.25][row % 3]
        } else {
            -0.75
        };
        let scale = -if options.reduction() == LossReduction::Mean {
            stored(incoming / rows as f64)
        } else {
            incoming
        };
        let cotangent: Vec<_> = WEIGHT
            .iter()
            .zip(&targets)
            .map(|(&weight, &target)| stored(stored(scale * weight) * target))
            .collect();
        let total = cotangent.iter().sum::<f64>() as f32;
        let correction = (logarithm as f32).exp() * total;

        for class in 0..4 {
            logits_gradient.push(stored(f64::from(cotangent[class] as f32 - correction)));
            let derivative = stored(stored(scale * WEIGHT[class]) * logarithm);
            target_gradient.push(if smoothing == 0.0 {
                derivative
            } else {
                stored(derivative * (1.0 - smoothing))
            });
            weight_gradient[class] += stored(scale * stored(logarithm * targets[class]));
        }
    }

    [
        output,
        logits_gradient,
        target_gradient,
        weight_gradient.into_iter().map(stored).collect(),
    ]
}

fn check(dtype: &Dtype, rows: usize, options: CrossEntropyOptions) {
    let shape = if rows == 1 { vec![4] } else { vec![rows, 4] };
    let logits = tensor(&vec![0.0; rows * 4], &shape, dtype)
        .requires_grad(true)
        .unwrap();
    let target = tensor(&TARGET.repeat(rows), &shape, dtype)
        .requires_grad(true)
        .unwrap();
    let weight = tensor(&WEIGHT, &[4], dtype).requires_grad(true).unwrap();
    let output = logits
        .cross_entropy_weighted_with(&target, &weight, options)
        .unwrap();

    let [expected, logits_gradient, target_gradient, weight_gradient] =
        definition(dtype, rows, options);

    assert_eq!(
        words(&output),
        words(&tensor(&expected, output.shape(), dtype))
    );

    let seed = if options.reduction() == LossReduction::None {
        (0..rows).map(|row| [0.5, -0.75, 1.25][row % 3]).collect()
    } else {
        vec![-0.75]
    };
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(tensor(&seed, output.shape(), dtype))
                .with_retain(false),
        )
        .unwrap();

    for (leaf, expected) in [
        (&logits, logits_gradient),
        (&target, target_gradient),
        (&weight, weight_gradient),
    ] {
        assert_eq!(
            words(&leaf.grad().unwrap()),
            words(&tensor(&expected, leaf.shape(), dtype))
        );
    }

    if rows == 1 && options.reduction() == LossReduction::None {
        let expected = if dtype == &F16_DTYPE {
            if options.label_smoothing() == 0.0 {
                0x3d8c
            } else {
                0x3d76
            }
        } else if options.label_smoothing() == 0.0 {
            0x3fb1
        } else {
            0x3fae
        };
        assert_eq!(words(&output), [expected]);
    }
}

#[test]
fn half_probability_losses_preserve_composite_publications_and_nonuniform_vjps() {
    let host = CpuFeatures::detect();

    for (path, available) in [
        ("cross_entropy_cpu_scalar", true),
        ("cross_entropy_cpu_sse", host.sse2()),
        ("cross_entropy_cpu_avx2", host.avx2()),
    ] {
        if !available {
            continue;
        }
        for workers in [1, 4] {
            let runtime = Runtime::builder()
                .fusion(false)
                .cpu_features(host)
                .dispatch_mode(DispatchMode::force(path, "1.0.0"))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                for dtype in [&F16_DTYPE, &BF16_DTYPE] {
                    for rows in [1, 3] {
                        for reduction in
                            [LossReduction::None, LossReduction::Sum, LossReduction::Mean]
                        {
                            for smoothing in [0.0, 0.25] {
                                check(
                                    dtype,
                                    rows,
                                    CrossEntropyOptions::new()
                                        .with_reduction(reduction)
                                        .with_label_smoothing(smoothing),
                                );
                            }
                        }
                    }
                }
            });
        }
    }
}
