//! Configuration invariance of weighted logits, target and weight gradients.

use super::{ROWS, tensor};
use crate::kernel::DispatchMode;
use crate::ops::{
    cross_entropy::{CrossEntropyOptions, LossReduction},
    shared::simd::Isa,
};
use crate::runtime::CpuExecutionOptions;
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn forced_bits() -> Vec<Vec<u32>> {
    let classes = 1025;
    let values: Vec<f64> = (0..ROWS * classes)
        .map(|index| (index % 23) as f64 * 0.125)
        .collect();
    let weights: Vec<f64> = (0..classes)
        .map(|class| (class % 5 + 1) as f64 * 0.25)
        .collect();
    let probabilities: Vec<f64> = (0..ROWS * classes)
        .map(|index| (index % 7) as f64 * 0.125)
        .collect();
    let indices = Tensor::from_slice(&[0i64, -100, classes as i64 - 1]).unwrap();
    let mut results = Vec::new();
    for target in [indices, tensor::<f32>(&probabilities, &[ROWS, classes])] {
        let probability = target.dtype().identity() == crate::F32_DTYPE.identity();
        let target = target.requires_grad(probability).unwrap();
        let logits = tensor::<f32>(&values, &[ROWS, classes])
            .requires_grad(true)
            .unwrap();
        let weight = tensor::<f32>(&weights, &[classes])
            .requires_grad(probability)
            .unwrap();

        let output = logits
            .cross_entropy_weighted_with(
                &target,
                &weight,
                CrossEntropyOptions::new()
                    .with_reduction(LossReduction::None)
                    .with_label_smoothing(0.2),
            )
            .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(tensor::<f32>(&[0.375, -0.75, 1.25], &[ROWS])),
                retain: false,
            })
            .unwrap();

        let bits = |tensor: &Tensor| -> Vec<u32> {
            tensor
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };

        results.push(bits(&output));
        results.push(bits(&logits.grad().unwrap()));

        if probability {
            results.push(bits(&target.grad().unwrap()));
            results.push(bits(&weight.grad().unwrap()));
        }
    }

    results
}

pub(super) fn check() {
    let mut reference = None;
    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
    ] {
        if !Isa::optional_available(isa) {
            continue;
        }

        for workers in [1, 4] {
            let runtime = Runtime::builder()
                .dispatch_mode(DispatchMode::force(
                    format!("cross_entropy_cpu_{suffix}"),
                    "1.0.0",
                ))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(forced_bits);

            if let Some(expected) = &reference {
                assert_eq!(&actual, expected);
            } else {
                reference = Some(actual);
            }
        }
    }
}
