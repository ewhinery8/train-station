//! Forced hyperbolic kernels use the same bits for offsets, tails and nonuniform seeds.

use std::ops::Range;

use train_station::{
    BackwardOptions, BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, DispatchMode, Runtime,
    SliceRange,
};

use super::{
    Bf16, F16, Retained, Rows, Tables, Tensor, Word, assert_words, retained_f64, table_bf16,
    table_f16, table_f64, tensor, words_of,
};

fn tiers() -> Vec<(&'static str, CpuFeatures)> {
    let host = CpuFeatures::detect();
    let mut tiers = vec![("scalar", CpuFeatures::none())];

    if host.sse2() {
        tiers.push(("sse", CpuFeatures::none().with_sse2(true)));
    }
    if host.avx2() && host.fma() {
        let avx2 = CpuFeatures::none()
            .with_sse2(true)
            .with_avx2(true)
            .with_fma(true);
        tiers.push(("avx2", avx2));

        if host.avx512f() {
            tiers.push(("avx512", avx2.with_avx512f(true)));
        }
    }

    tiers
}

fn runtime<T: Word>(rows: &Rows, tier: (&str, CpuFeatures), workers: u32) -> (String, Runtime) {
    let prefix = if T::NAME == "f64" {
        format!("{}_f64", rows.name)
    } else {
        rows.name.to_string()
    };
    let kernel = format!("{prefix}_cpu_{}", tier.0);
    let runtime = Runtime::builder()
        .fusion(false)
        .cpu_features(tier.1)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_mode(DispatchMode::force(&kernel, "1.0.0"))
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    (kernel, runtime)
}

fn evaluate<T: Word>(rows: &Rows, tables: &Tables, window: Range<usize>) -> (Vec<u64>, Vec<u64>) {
    let count = window.len();
    let offset = window.start;
    let positions: Vec<_> = (0..count + offset)
        .map(|index| index * 7 % tables.values.len())
        .collect();
    let storage: Vec<_> = positions
        .iter()
        .map(|&index| tables.values[index])
        .collect();
    let input = tensor::<T>(&storage, &[storage.len()])
        .slice(0, SliceRange::new(offset, offset + count))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let seed_words: Vec<_> = (0..count)
        .map(|index| tables.seeds[index % tables.seeds.len()])
        .collect();
    let output = (rows.apply)(&input).unwrap();
    let values = words_of::<T>(&output);

    assert_eq!(output.dtype().identity(), input.dtype().identity());
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(tensor::<T>(&seed_words, &[count]))
                .with_retain(false),
        )
        .unwrap();

    let gradient = input.grad().unwrap();
    assert_eq!(gradient.dtype().identity(), input.dtype().identity());
    let gradients = words_of::<T>(&gradient);

    let wanted_values: Vec<_> = positions[offset..]
        .iter()
        .map(|&index| rows.value[index])
        .collect();
    let wanted_gradients: Vec<_> = positions[offset..]
        .iter()
        .enumerate()
        .map(|(index, &position)| rows.grads[index % tables.seeds.len()][position])
        .collect();

    assert_words::<T>(rows.name, (&values, &wanted_values), &|_, _| false);
    assert_words::<T>(
        rows.name,
        (&gradients, &wanted_gradients),
        &|index, actual| {
            T::BITS == 64
                && retained_f64(
                    rows.retained,
                    (storage[index + offset], seed_words[index]),
                    actual,
                )
        },
    );

    (values, gradients)
}

fn check<T: Word>(tables: &Tables) {
    for rows in tables.rows.iter().filter(|rows| {
        matches!(
            rows.name,
            "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh"
        )
    }) {
        let runtimes: Vec<_> = tiers()
            .into_iter()
            .flat_map(|tier| [1, 4].map(|workers| runtime::<T>(rows, tier, workers)))
            .collect();

        for count in [0, 1, 3, 7, 8, 9, 17, 65] {
            for offset in [0, 1] {
                let mut baseline = None;

                for (kernel, runtime) in &runtimes {
                    runtime.clear_selected_paths();
                    let result =
                        runtime.enter(|| evaluate::<T>(rows, tables, offset..offset + count));

                    if count != 0 {
                        assert!(
                            runtime
                                .selected_paths()
                                .iter()
                                .any(|path| path.name == kernel.as_str()),
                            "{kernel} was not executed"
                        );
                    }
                    if let Some(expected) = &baseline {
                        assert_eq!(
                            &result,
                            expected,
                            "{} {kernel} count={count} offset={offset}",
                            T::NAME
                        );
                    } else {
                        baseline = Some(result);
                    }
                }
            }
        }
    }
}

#[test]
fn hyperbolic_forced_kernels_preserve_probe_values_nonuniform_vjps_offsets_and_tails() {
    check::<f64>(&tables!(table_f64, true));
    check::<F16>(&tables!(table_f16, false));
    check::<Bf16>(&tables!(table_bf16, false));
}

#[cfg(feature = "parallel")]
#[test]
fn sinh_f64_team_gradient_fits_debug_worker_stacks() {
    // A three-core host (a macOS ARM64 runner) grants no team of four.
    let probe = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    if probe.cpu_executor().client_worker_limit(probe.cpu_client()) < 4 {
        return;
    }
    for (tier, features) in tiers() {
        let kernel = format!("sinh_f64_cpu_{tier}");
        let runtime = Runtime::builder()
            .fusion(false)
            .cpu_features(features)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .dispatch_mode(DispatchMode::force_schedule(
                (&kernel, "1.0.0"),
                ("team4-scalar-cleanup", 4),
            ))
            .dispatch_trace_limit(16)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for count in [1 << 16, (1 << 16) + 1, 1 << 18] {
                runtime.clear_selected_paths();
                let inputs: Vec<_> = (0..count)
                    .map(|index| (index % 17) as f64 * 0.125 - 1.0)
                    .collect();
                let seeds: Vec<_> = (0..count)
                    .map(|index| if index % 2 == 0 { -0.75 } else { 1.5 })
                    .collect();

                let input = Tensor::from_slice(&inputs)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let output = input.sinh().unwrap();

                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(Tensor::from_slice(&seeds).unwrap())
                            .with_retain(false),
                    )
                    .unwrap();
                let gradient = input.grad().unwrap().to_vec::<f64>().unwrap();

                for ((&input, &seed), &actual) in inputs.iter().zip(&seeds).zip(&gradient) {
                    assert!(
                        super::ulps::<f64>(actual.to_bits(), (seed * input.cosh()).to_bits()) <= 4
                    );
                }

                let paths = runtime.selected_paths();
                for name in [kernel.as_str(), "adjoint_pointwise_cpu"] {
                    assert!(
                        paths
                            .iter()
                            .any(|path| path.name == name && path.workers() == 4),
                        "{name}: team4 was not executed"
                    );
                }
            }
        });
    }
}
