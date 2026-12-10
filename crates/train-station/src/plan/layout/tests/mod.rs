//! Physical representation counterexamples.

pub(super) mod binding;
pub(super) mod packed;
#[cfg(feature = "parallel")]
pub(super) mod team;

use crate::ops::{Add, Matmul, Square};
use crate::plan::compile::tests::{spec, traced_runtime};
use crate::{
    BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, CpuPreparation, CpuThreading, Fusion,
    Runtime, Tensor,
};
pub(super) fn pair(runtime: &Runtime, (left, right): (&Tensor, &Tensor), producer: bool) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let left = builder.input(spec(left)).unwrap();
    let right = builder.input(spec(right)).unwrap();

    let right = if producer {
        builder.operation(Square, &[right]).unwrap()[0]
    } else {
        right
    };

    let first = builder
        .operation(Matmul::new(false, false), &[left, right])
        .unwrap()[0];
    let second = builder
        .operation(Matmul::new(false, false), &[left, right])
        .unwrap()[0];
    let output = builder.operation(Add, &[first, second]).unwrap()[0];
    builder.finish(&[output]).unwrap()
}

#[test]
fn physical_shared_pack_and_producer_rebind_exact_public_bits() {
    for features in [CpuFeatures::none(), CpuFeatures::detect()] {
        let runtime = traced_runtime(features, 2, true);
        runtime.enter(|| {
            for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
                let left =
                    Tensor::from_iter((0..3 * 19).map(|i| (i % 11) as f32 * 0.125 - 0.5), &[3, 19])
                        .unwrap();
                let base =
                    Tensor::from_iter((0..n * 19).map(|i| (i % 13) as f32 * 0.25 - 0.75), &[n, 19])
                        .unwrap();
                let right = base.transpose(0, 1).unwrap();

                for producer in [false, true] {
                    let fusion = pair(&runtime, (&left, &right), producer);
                    let expected = fusion
                        .apply_unfused(&runtime, &[&left, &right])
                        .unwrap()
                        .remove(0);

                    let expected_bits: Vec<_> = expected
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();

                    runtime.clear_selected_paths();
                    let output = fusion.apply(&runtime, &[&left, &right]).unwrap().remove(0);

                    assert_eq!(output.layout(), expected.layout());
                    assert_eq!(
                        output
                            .to_vec::<f32>()
                            .unwrap()
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                        expected_bits,
                        "n={n}, producer={producer}"
                    );

                    let paths = runtime.selected_paths();
                    let prepared = paths
                        .iter()
                        .filter(|path| path.name == "physical_pack")
                        .count();
                    let written = paths
                        .iter()
                        .filter(|path| path.name == "physical_producer")
                        .count();

                    if !producer {
                        assert_eq!(
                            (prepared, written),
                            (0, 0),
                            "tiny direct incumbent: {paths:?}"
                        );
                    }
                    if producer {
                        assert_eq!(prepared, 0);
                        assert!(written <= 1);
                    }

                    assert!(
                        paths
                            .iter()
                            .filter(|path| path.name.starts_with("matmul"))
                            .all(|path| !path.configuration().name().contains("packed"))
                    );

                    let fresh_base = Tensor::from_iter(
                        (0..n * 19).map(|i| (i % 7) as f32 * 0.5 - 1.25),
                        &[n, 19],
                    )
                    .unwrap();
                    let fresh = fresh_base.transpose(0, 1).unwrap();

                    let expected = fusion
                        .apply_unfused(&runtime, &[&left, &fresh])
                        .unwrap()
                        .remove(0)
                        .to_vec::<f32>()
                        .unwrap();
                    let actual = fusion
                        .apply(&runtime, &[&left, &fresh])
                        .unwrap()
                        .remove(0)
                        .to_vec::<f32>()
                        .unwrap();

                    assert_eq!(actual, expected);
                }
            }
        });
    }
}

#[test]
fn physical_signed_zero_stride_offsets_and_special_classes_are_bounded() {
    for features in [CpuFeatures::none(), CpuFeatures::detect()] {
        let runtime = traced_runtime(features, 2, true);
        runtime.enter(|| {
            let left =
                Tensor::from_iter((0..3 * 19).map(|i| (i % 7) as f32 - 3.0), &[3, 19]).unwrap();

            for (row, column, offset) in [(4, -76, 4 + 16 * 76), (-68, 4, 4 + 18 * 68), (0, 4, 4)] {
                let base = Tensor::from_iter(
                    (0..1 + 19 * 17).map(|i| match i % 23 {
                        0 => -0.0,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        3 => f32::NAN,
                        _ => (i % 11) as f32 * 0.125 - 0.5,
                    }),
                    &[1 + 19 * 17],
                )
                .unwrap();

                let layout =
                    crate::Layout::with_offset_strides(&[19, 17], offset, &[row, column], 4)
                        .unwrap();
                let right =
                    Tensor::from_value(crate::execution::Value::alias_layout(base.value(), layout));

                let fusion = pair(&runtime, (&left, &right), false);
                let expected = fusion
                    .apply_unfused(&runtime, &[&left, &right])
                    .unwrap()
                    .remove(0);
                let actual = fusion.apply(&runtime, &[&left, &right]).unwrap().remove(0);

                assert_eq!(actual.layout(), expected.layout());

                for (actual, expected) in actual
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .zip(expected.to_vec::<f32>().unwrap())
                {
                    assert!(
                        actual.to_bits() == expected.to_bits()
                            || actual.is_nan() && expected.is_nan()
                    );
                }

                assert_eq!(right.layout().byte_offset(), offset);
            }
        });
    }
}

#[test]
fn physical_producer_initializes_row_padding_and_keeps_logical_k() {
    let runtime = traced_runtime(CpuFeatures::detect(), 2, true);
    runtime.enter(|| {
        for n in [31, 32, 33] {
            // K terms sit two elements apart with poison between and after them. Readers pack
            // such a left operand on every ISA, so a shared right operand is worth preparing.
            let left_base = Tensor::from_iter(
                (0..131 * 160).map(|i| {
                    if i % 160 < 130 && i % 2 == 0 {
                        (i % 7) as f32 * 0.125 - 0.25
                    } else {
                        f32::INFINITY
                    }
                }),
                &[131, 160],
            )
            .unwrap();

            let layout = crate::Layout::with_offset_strides(&[131, 65], 0, &[640, 8], 4).unwrap();
            let left = Tensor::from_value(crate::execution::Value::alias_layout(
                left_base.value(),
                layout,
            ));
            let right =
                Tensor::from_iter((0..65 * n).map(|i| (i % 5) as f32 * 0.25 - 0.5), &[65, n])
                    .unwrap();

            let fusion = pair(&runtime, (&left, &right), true);
            let expected = fusion
                .apply_unfused(&runtime, &[&left, &right])
                .unwrap()
                .remove(0)
                .to_vec::<f32>()
                .unwrap();

            runtime.clear_selected_paths();
            let output = fusion.apply(&runtime, &[&left, &right]).unwrap().remove(0);

            assert_eq!(output.to_vec::<f32>().unwrap(), expected);

            let paths = runtime.selected_paths();
            assert_eq!(
                paths
                    .iter()
                    .filter(|path| path.name == "physical_producer")
                    .count(),
                1,
                "{paths:?}"
            );
            assert!(!paths.iter().any(|path| path.name == "physical_pack"));

            let trace = paths
                .iter()
                .find(|path| path.name == "physical_producer")
                .unwrap();
            assert_eq!(trace.estimated_bytes(), (65 * n.div_ceil(16) * 64) as u64);
            assert_eq!(trace.logical_bytes(), (65 * n * 4) as u64);
        }
    });

    #[cfg(feature = "parallel")]
    crate::plan::layout::tests::team::check_odd_width_producer();
}

#[test]
fn disabled_preparation_keeps_the_direct_path_and_never_widens_caller_only() {
    let build = |options: CpuExecutionOptions| {
        Runtime::builder()
            .cpu_execution(options)
            .dispatch_trace_limit(128)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap()
    };

    let caller = CpuExecutionOptions::new()
        .with_max_workers(4)
        .with_threading(CpuThreading::CallerOnly);
    let allowed = build(caller.clone());
    let disabled = build(caller.with_preparation(CpuPreparation::Disabled));
    // Disabled preparation is a strict narrowing of a helper-allowed client too.
    let helpers = build(CpuExecutionOptions::new().with_preparation(CpuPreparation::Disabled));

    let mut oracle = Vec::new();
    // A caller-only client never starts a helper; a helper-allowed one may team this product.
    let cases = [
        (&allowed, true, true),
        (&disabled, false, true),
        (&helpers, false, false),
    ];
    for (runtime, plans, caller_only) in cases {
        runtime.enter(|| {
            let left = Tensor::ones(&[65, 65]).unwrap();
            let right = Tensor::ones(&[65, 65]).unwrap().transpose(0, 1).unwrap();

            let fusion = pair(runtime, (&left, &right), false);
            let binding =
                crate::plan::region::bind_nodes(&fusion, vec![spec(&left), spec(&right)]).unwrap();
            let plan = super::compile_physical(runtime, binding.region(&fusion)).unwrap();

            assert_eq!(plan.is_some(), plans);

            runtime.clear_selected_paths();
            let output = fusion.apply(runtime, &[&left, &right]).unwrap().remove(0);
            oracle.push(output.to_vec::<f32>().unwrap());

            assert_eq!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "physical_pack"),
                plans
            );
        });

        if caller_only {
            assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
        }
    }

    assert!(oracle.iter().all(|values| *values == vec![130.0; 65 * 65]));
}

#[test]
#[ignore = "release-only in-process completed-work comparison of resident, churning and disabled retention"]
#[allow(clippy::print_stdout)]
fn resident_versus_churning_and_disabled_retention_timing() {
    use std::time::Instant;
    for (workers, rows, k, n) in [
        (1, 129, 129, 129),
        (2, 129, 129, 129),
        (1, 3, 19, 17),
        (1, 65, 65, 65),
        (1, 257, 257, 257),
    ] {
        // (label, entry limit, byte limit, distinct snapshots cycled per call)
        let modes = [
            ("disabled", 0, 0, 1),
            ("resident", 64, 32 << 20, 1),
            ("two-resident", 64, 32 << 20, 2),
            ("churning", 1, 32 << 20, 2),
        ];

        for round in 0..5 {
            for step in 0..modes.len() {
                let (label, entries, bytes, snapshots) = modes[(step + round) % modes.len()];

                let runtime = Runtime::builder()
                    .packed_cache_limits(entries, bytes)
                    .cpu_features(CpuFeatures::detect())
                    .cpu_execution(
                        CpuExecutionOptions::new()
                            .with_max_workers(workers)
                            .with_threading(if workers == 1 {
                                CpuThreading::CallerOnly
                            } else {
                                CpuThreading::HelpersAllowed
                            }),
                    )
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    let left = Tensor::from_iter(
                        (0..rows * k).map(|i| (i % 11) as f32 * 0.125 - 0.5),
                        &[rows, k],
                    )
                    .unwrap();

                    let rights: Vec<_> = (0..snapshots)
                        .map(|seed| {
                            Tensor::from_iter(
                                (0..n * k).map(|i| ((i + seed) % 13) as f32 * 0.25 - 0.75),
                                &[n, k],
                            )
                            .unwrap()
                            .transpose(0, 1)
                            .unwrap()
                        })
                        .collect();

                    let fusion = pair(&runtime, (&left, &rights[0]), false);

                    for warm in 0..8 {
                        fusion
                            .apply(&runtime, &[&left, &rights[warm % snapshots]])
                            .unwrap()[0]
                            .eval()
                            .unwrap();
                    }

                    let iterations = (40_000_000 / (rows * k * n + 1)).clamp(64, 20_000);
                    let start = Instant::now();
                    for call in 0..iterations {
                        fusion
                            .apply(&runtime, &[&left, &rights[call % snapshots]])
                            .unwrap()[0]
                            .eval()
                            .unwrap();
                    }

                    let stats = runtime.packed_cache_stats();
                    println!(
                        "resident_timing\t{workers}\t{rows}/{k}/{n}\t{label}\t{round}\t{}\thits={}\tmisses={}",
                        start.elapsed().as_nanos() / iterations as u128,
                        stats.hits,
                        stats.misses
                    );
                });
            }
        }
    }
}
