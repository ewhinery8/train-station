use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

use super::{Provider, apply, with_flat};

fn runtime(workers: u32, features: CpuFeatures) -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .cpu_features(features)
        .dispatch_trace_limit(128)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(Provider)
        .unwrap()
        .build()
        .unwrap()
}

fn tensor(values: &[f64], shape: &[usize], wide: bool) -> Tensor {
    if wide {
        Tensor::from_iter(values.iter().copied(), shape).unwrap()
    } else {
        Tensor::from_iter(values.iter().map(|&value| value as f32), shape).unwrap()
    }
}

fn bits(tensor: &Tensor, wide: bool) -> Vec<u64> {
    if wide {
        tensor
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect()
    } else {
        tensor
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|value| u64::from(value.to_bits()))
            .collect()
    }
}

fn expected_bits(values: &[f64], wide: bool) -> Vec<u64> {
    values
        .iter()
        .map(|&value| {
            if wide {
                value.to_bits()
            } else {
                u64::from((value as f32).to_bits())
            }
        })
        .collect()
}

fn qualify((rows, width, outputs): (usize, usize, usize), (wide, demand): (bool, u8)) {
    // These dyadic products and every full sum fit exactly in F32 as well as F64.
    let x: Vec<_> = (0..rows * width)
        .map(|index| ((index % 11) as f64 - 5.0) / 16.0)
        .collect();
    let w: Vec<_> = (0..outputs * width)
        .map(|index| ((index % 7) as f64 - 3.0) / 8.0)
        .collect();
    let bias_values: Vec<_> = (0..outputs)
        .map(|index| ((index % 3) as f64 - 1.0) / 32.0)
        .collect();
    let seed: Vec<_> = (0..rows * outputs)
        .map(|index| ((index % 7) as f64 - 3.0) / 8.0)
        .collect();

    let input = tensor(&x, &[rows, width], wide)
        .requires_grad(demand & 1 != 0)
        .unwrap();
    let weight = tensor(&w, &[outputs, width], wide)
        .requires_grad(demand & 2 != 0)
        .unwrap();
    let bias = tensor(&bias_values, &[outputs], wide)
        .requires_grad(demand & 4 != 0)
        .unwrap();

    let output = with_flat(|| apply(&input, &weight, Some(&bias))).unwrap();
    let expected_forward: Vec<_> = (0..rows * outputs)
        .map(|index| {
            let row = index / outputs;
            let column = index % outputs;
            (0..width).fold(0.0f64, |sum, k| {
                x[row * width + k] * w[column * width + k] + sum
            }) + bias_values[column]
        })
        .collect();

    assert_eq!(bits(&output, wide), expected_bits(&expected_forward, wide));

    output
        .backward_with(BackwardOptions::new().with_seed(tensor(&seed, &[rows, outputs], wide)))
        .unwrap();

    let dx: Vec<_> = (0..rows * width)
        .map(|index| {
            let row = index / width;
            let column = index % width;
            (0..outputs).fold(0.0f64, |sum, k| {
                seed[row * outputs + k] * w[k * width + column] + sum
            })
        })
        .collect();
    let dw: Vec<_> = (0..outputs * width)
        .map(|index| {
            let output = index / width;
            let column = index % width;
            if rows == 1 {
                seed[output] * x[column]
            } else {
                (0..rows).fold(0.0f64, |sum, row| {
                    seed[row * outputs + output] * x[row * width + column] + sum
                })
            }
        })
        .collect();
    let db: Vec<_> = (0..outputs)
        .map(|output| (0..rows).fold(0.0f64, |sum, row| sum + seed[row * outputs + output]))
        .collect();

    for (ordinal, (leaf, expected)) in [(&input, dx), (&weight, dw), (&bias, db)]
        .into_iter()
        .enumerate()
    {
        if demand & (1 << ordinal) == 0 {
            assert!(leaf.grad().is_none());
        } else {
            assert_eq!(
                bits(&leaf.grad().unwrap(), wide),
                expected_bits(&expected, wide)
            );
        }
    }
}

#[test]
fn flat_linear_frozen_batches_and_all_leaf_seeds_match_independent_exact_math() {
    let runtime = runtime(1, CpuFeatures::ALL);
    runtime.enter(|| {
        for wide in [false, true] {
            for rows in [1, 64] {
                qualify((rows, 784, 128), (wide, 7));
            }
        }
    });
}

#[test]
fn requested_flat_gradients_preserve_demand_and_bits_across_workers_and_isa() {
    for (workers, features) in [(1, CpuFeatures::NONE), (4, CpuFeatures::ALL)] {
        let runtime = runtime(workers, features);
        runtime.enter(|| {
            for wide in [false, true] {
                for rows in [1, 64] {
                    for demand in [1, 2, 4, 7] {
                        qualify((rows, 5, 3), (wide, demand));
                    }
                }
            }
        });
    }
}

fn singleton_inputs(wide: bool) -> (Tensor, Tensor) {
    if wide {
        let input = [
            0u64,
            1 << 63,
            1,
            0x8000000000000001,
            0x7fefffffffffffff,
            0x7ff0000000000000,
            0xfff0000000000000,
            0x7ff8123456789abc,
            0xfff8123456789abc,
            0x7ff0000000000001,
            0xfff0000000000001,
        ];
        let seed = [
            0u64,
            1 << 63,
            0x3fe0000000000000,
            0xbfe0000000000000,
            0x7ff0000000000000,
            0x7ff0000000000001,
        ];
        (
            Tensor::from_iter(input.map(f64::from_bits), &[1, input.len()]).unwrap(),
            Tensor::from_iter(seed.map(f64::from_bits), &[1, seed.len()]).unwrap(),
        )
    } else {
        let input = [
            0u32,
            1 << 31,
            1,
            0x80000001,
            0x7f7fffff,
            0x7f800000,
            0xff800000,
            0x7fc12345,
            0xffc12345,
            0x7f800001,
            0xff800001,
        ];
        let seed = [
            0u32,
            1 << 31,
            0x3f000000,
            0xbf000000,
            0x7f800000,
            0x7f800001,
        ];
        (
            Tensor::from_iter(input.map(f32::from_bits), &[1, input.len()]).unwrap(),
            Tensor::from_iter(seed.map(f32::from_bits), &[1, seed.len()]).unwrap(),
        )
    }
}

#[test]
fn singleton_weight_gradients_keep_incumbent_zero_underflow_infinity_and_nan_bits() {
    let runtime = runtime(1, CpuFeatures::ALL);
    runtime.enter(|| {
        for wide in [false, true] {
            let (input, seed) = singleton_inputs(wide);
            let outputs = seed.shape()[1];
            let width = input.shape()[1];
            let weight = tensor(&vec![0.0; outputs * width], &[outputs, width], wide)
                .requires_grad(true)
                .unwrap();
            let bias = tensor(&vec![0.0; outputs], &[outputs], wide);

            let incumbent = input.linear(&weight, Some(&bias)).unwrap();
            incumbent
                .backward_with(BackwardOptions::new().with_seed(seed.clone()))
                .unwrap();
            let expected = bits(&weight.grad().unwrap(), wide);

            weight.zero_grad().unwrap();
            let trial = with_flat(|| apply(&input, &weight, Some(&bias))).unwrap();
            trial
                .backward_with(BackwardOptions::new().with_seed(seed))
                .unwrap();

            assert_eq!(bits(&weight.grad().unwrap(), wide), expected);
        }
    });
}

#[test]
fn weight_only_trial_uses_one_contraction_with_flattened_row_input_traffic() {
    let runtime = runtime(1, CpuFeatures::NONE);
    runtime.enter(|| {
        let (rows, width, outputs) = (64, 5, 3);
        let input = Tensor::ones(&[rows, width]).unwrap();
        let weight = Tensor::ones(&[outputs, width])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let bias = Tensor::zeros(&[outputs]).unwrap();
        let trial = with_flat(|| apply(&input, &weight, Some(&bias))).unwrap();
        trial.eval().unwrap();

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| path.name == "validation_linear_forward")
        );

        runtime.clear_selected_paths();
        trial
            .backward_with(
                BackwardOptions::new().with_seed(Tensor::ones(&[rows, outputs]).unwrap()),
            )
            .unwrap();

        let paths = runtime.selected_paths();
        let contractions: Vec<_> = paths
            .iter()
            .filter(|path| path.name.starts_with("matmul"))
            .collect();
        assert_eq!(contractions.len(), 1);
        assert_eq!(
            contractions[0].estimated_flops(),
            (2 * rows * width * outputs) as u64
        );
        assert_eq!(
            contractions[0].logical_bytes(),
            (4 * (rows * width + rows * outputs + outputs * width)) as u64
        );
    });
}

#[test]
fn experimental_domain_rejects_broadcast_bias_and_missing_bias_before_recording() {
    let runtime = runtime(1, CpuFeatures::NONE);
    runtime.enter(|| {
        let input = Tensor::ones(&[2, 5]).unwrap();
        let weight = Tensor::ones(&[3, 5]).unwrap();
        let bias = Tensor::zeros(&[1]).unwrap();

        assert!(with_flat(|| apply(&input, &weight, Some(&bias))).is_err());
        assert!(with_flat(|| apply(&input, &weight, None)).is_err());
    });
}
