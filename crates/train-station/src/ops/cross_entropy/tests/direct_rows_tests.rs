//! Vector forward normalizers and backward rows against the scalar rows, bit for bit.

use crate::ops::{
    cross_entropy::{CrossEntropyOptions, LossReduction},
    shared::tests::test_support::bits,
};
use crate::runtime::{CpuExecutionOptions, CpuFeatures};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

const ROWS: usize = 6;

/// Ordinary logits, with masked (`-inf`) and far-below-maximum classes whose probability is an
/// exact zero, so the sign-recovery path runs inside full and partial registers.
fn logit(index: usize) -> f32 {
    match index % 13 {
        4 => f32::NEG_INFINITY,
        9 => -300.0,
        _ => ((index * 7919 % 65_521) as f32 - 32_760.0) / 4096.0,
    }
}

/// What the loss compares the logits with.
#[derive(Clone, Copy, Debug)]
enum Target {
    Index,
    /// Class indices over `[ROWS, classes, 2]` logits, whose classes lie two elements apart.
    Spatial,
    Weighted,
    Probability,
}

/// The loss bits followed by the logit gradient bits.
fn outcome(
    (features, workers): (CpuFeatures, u32),
    (classes, target): (usize, Target),
    options: CrossEntropyOptions,
) -> Vec<u32> {
    let runtime = Runtime::builder()
        .cpu_features(features)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let spatial = matches!(target, Target::Spatial);
        let positions = if spatial { ROWS * 2 } else { ROWS };
        let (shape, target_shape): (&[usize], &[usize]) = if spatial {
            (&[ROWS, classes, 2], &[ROWS, 2])
        } else {
            (&[ROWS, classes], &[ROWS])
        };
        let logits = Tensor::from_iter((0..positions * classes).map(logit), shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let targets = Tensor::from_iter(
            (0..positions).map(|row| {
                if row == 2 {
                    -100
                } else {
                    (row * 5 % classes) as i64
                }
            }),
            target_shape,
        )
        .unwrap();
        let seed = if options.reduction() == LossReduction::None {
            let seed = (0..positions).map(|row| row as f32 * 0.5 - 1.25);
            Tensor::from_iter(seed, target_shape).unwrap()
        } else {
            Tensor::from_iter([-0.75f32], &[]).unwrap()
        };

        let loss = match target {
            Target::Index | Target::Spatial => logits.cross_entropy_with(&targets, options),
            Target::Weighted => {
                let weight = (0..classes).map(|class| 0.25 + (class % 5) as f32 * 0.5);
                let weight = Tensor::from_iter(weight, &[classes]).unwrap();
                logits.cross_entropy_weighted_with(&targets, &weight, options)
            }
            Target::Probability => {
                let share = (0..ROWS * classes)
                    .map(|index| ((index * 31 % 17) as f32 + 1.0) / (9 * classes) as f32);
                let share = Tensor::from_iter(share, &[ROWS, classes]).unwrap();
                logits.cross_entropy_with(&share, options)
            }
        }
        .unwrap();
        let mut outcome = bits(&loss);
        loss.backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();
        outcome.extend(bits(&logits.grad().unwrap()));

        outcome
    })
}

const SCHEDULES: [(CpuFeatures, u32); 3] = [
    (CpuFeatures::NONE.with_sse2(true), 1),
    (CpuFeatures::ALL, 1),
    (CpuFeatures::ALL, 4),
];

#[test]
fn vector_rows_match_scalar_rows_for_every_register_tail_and_option() {
    let plain = CrossEntropyOptions::new();
    let options = [
        plain,
        plain.with_label_smoothing(0.1),
        plain.with_reduction(LossReduction::Sum),
        plain.with_reduction(LossReduction::None),
        plain
            .with_reduction(LossReduction::None)
            .with_label_smoothing(0.25),
    ];

    for classes in [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 100] {
        for options in options {
            let case = (classes, Target::Index);
            let scalar = outcome((CpuFeatures::NONE, 1), case, options);
            for schedule in SCHEDULES {
                assert_eq!(
                    outcome(schedule, case, options),
                    scalar,
                    "classes {classes}, {options:?}"
                );
            }
        }
    }
}

#[test]
fn weighted_and_probability_rows_match_scalar_rows_across_normalizer_blocks() {
    let plain = CrossEntropyOptions::new();
    let options = [
        plain,
        plain.with_label_smoothing(0.1),
        plain.with_reduction(LossReduction::None),
    ];

    for classes in [2, 7, 9, 33, 1023, 1030, 2500] {
        for target in [Target::Weighted, Target::Probability] {
            for options in options {
                let case = (classes, target);
                let scalar = outcome((CpuFeatures::NONE, 1), case, options);
                for schedule in SCHEDULES {
                    assert_eq!(
                        outcome(schedule, case, options),
                        scalar,
                        "classes {classes}, {target:?}, {options:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn spatial_rows_match_scalar_rows_across_staged_blocks() {
    let plain = CrossEntropyOptions::new();
    let options = [
        plain,
        plain.with_label_smoothing(0.1),
        plain.with_reduction(LossReduction::None),
    ];

    // Class counts on both sides of a staged backward block (256) and a stack row (1024).
    for classes in [2, 7, 9, 255, 257, 600, 1030] {
        for options in options {
            let case = (classes, Target::Spatial);
            let scalar = outcome((CpuFeatures::NONE, 1), case, options);
            for schedule in SCHEDULES {
                assert_eq!(
                    outcome(schedule, case, options),
                    scalar,
                    "classes {classes}, {options:?}"
                );
            }
        }
    }
}
