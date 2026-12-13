#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
//! The optional native emitter through its public provider: emitted code runs fresh inputs
//! and equals the strict fallback at every width and tail; guards, instruction tiers, lookalikes
//! and team classes.
mod native_support;
use std::sync::Arc;

use train_station::operation::{Numerics, TensorSpec};
use train_station::ops::{Add, Mul};
use train_station::plan::{
    Choice, CompileOptions, DeclineReason, Dimension, Fusion, MissReason, NativeAddMulProvider,
    NativeProbe, NativeTier, Producer, Specialization,
};
use train_station::runtime::{CPU_DEVICE, CpuFeatures};
use train_station::{F32_DTYPE, Tensor};

use native_support::*;

/// How a test definition chains its three inputs into one output.
type Chain = fn(
    &mut train_station::plan::FusionBuilder,
    &[train_station::plan::Slot],
) -> train_station::plan::Slot;

#[test]
fn emitted_code_serves_every_width_and_tail_and_equals_the_strict_fallback() {
    for (features, tier) in tiers() {
        let probe = NativeProbe::new();
        let provider = rank_two().with_probe(Arc::clone(&probe));
        let runtime = runtime(&provider, features);
        runtime.enter(|| {
            let compiled = runtime
                .compile(&provider.definition(&runtime).unwrap(), everything_served())
                .unwrap();
            let report = compiled.report().unwrap();

            assert_eq!(report.variants().len(), 1, "{tier}");
            assert!(matches!(
                report.variants()[0].producer(),
                Producer::Generator(_)
            ));

            let mut expected_runs = 0;
            for rows in [1usize, 3] {
                for width in (1..=70usize).chain([127, 128, 129, 255, 256, 257, 1000]) {
                    let [x, y, z] = operands(&[rows, width]);
                    let explained = compiled.explain(&[&x, &y, &z]).unwrap();
                    assert!(
                        matches!(explained.choice(), Choice::Variant(_)),
                        "{tier} {rows}x{width}"
                    );

                    runtime.clear_selected_paths();
                    let out = compiled.apply(&[&x, &y, &z]).unwrap();

                    assert_eq!(bits(&out[0]), eager(&x, &y, &z), "{tier} {rows}x{width}");
                    assert_eq!(runtime.selected_paths()[0].name, "generated_native");
                    expected_runs += 1;
                    assert_eq!(
                        probe.tier_runs(tier),
                        expected_runs,
                        "{tier} {rows}x{width}"
                    );
                }
            }

            let other = if tier == NativeTier::Avx2 {
                NativeTier::Sse2
            } else {
                NativeTier::Avx2
            };

            assert_eq!(probe.tier_runs(other), 0, "only the permitted tier ran");
            assert_eq!(probe.generated(), 1, "no regeneration while applying");
        });
    }
}

#[test]
fn offsets_inside_one_buffer_run_in_place() {
    let provider = NativeAddMulProvider::try_new(1).unwrap();
    let probe = NativeProbe::new();
    let provider = provider.with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    runtime.enter(|| {
        let compiled = runtime
            .compile(&provider.definition(&runtime).unwrap(), everything_served())
            .unwrap();

        for count in [1usize, 7, 8, 9, 15, 16, 17, 33] {
            let slice = |scale| ramp(&[count + 9], scale).narrow(0, 5, count).unwrap();
            let (x, y, z) = (slice(0.25), slice(-0.5), slice(0.125));
            let before = probe.runs();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), eager(&x, &y, &z), "offset {count}");
            assert_eq!(
                probe.runs(),
                before + 1,
                "offset views stay on emitted code"
            );
        }
    });
}

#[test]
fn guard_misses_execute_the_whole_definition_and_never_the_emitted_code() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    runtime.enter(|| {
        let compiled = provider.compile(&runtime).unwrap();

        // Below the default minimum, at it and above it.
        for (shape, hit) in [([31usize, 33], false), ([32, 32], true), ([33, 32], true)] {
            let [x, y, z] = operands(&shape);
            let before = probe.runs();
            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            assert_eq!(
                matches!(explained.choice(), Choice::Variant(_)),
                hit,
                "{shape:?}"
            );

            if !hit {
                assert_eq!(explained.miss(), Some(MissReason::BelowMinimum));
            }

            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), eager(&x, &y, &z), "{shape:?}");
            assert_eq!(probe.runs(), before + usize::from(hit), "{shape:?}");
        }

        let before = probe.runs();
        // A broadcast operand does not share the declared runtime labels: the invalid
        // input keeps its ordinary error and no emitted call happens.
        let row = ramp(&[1, 40], 0.5);
        let (x, y) = (ramp(&[30, 40], 0.25), ramp(&[30, 40], -0.5));
        assert_eq!(
            compiled
                .apply(&[&x, &y, &row])
                .err()
                .map(|error| error.kind()),
            Some(train_station::ErrorKind::Shape)
        );

        // Empty inputs run the whole definition too.
        let [x, y, z] = operands(&[0, 5]);
        assert_eq!(
            compiled.explain(&[&x, &y, &z]).unwrap().miss(),
            Some(MissReason::Empty)
        );
        assert_eq!(compiled.apply(&[&x, &y, &z]).unwrap()[0].shape(), &[0, 5]);
        assert_eq!(probe.runs(), before, "no emitted call for a miss");
    });
}

#[test]
fn the_permitted_instruction_set_selects_the_tier_and_none_selects_the_fallback() {
    for (features, tier) in tiers() {
        let probe = NativeProbe::new();
        let provider = rank_two().with_probe(Arc::clone(&probe));
        let runtime = runtime(&provider, features);
        runtime.enter(|| {
            let compiled = provider.compile(&runtime).unwrap();
            let [x, y, z] = operands(&[40, 40]);
            assert_eq!(
                bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
                eager(&x, &y, &z)
            );

            assert_eq!(probe.tier_runs(tier), 1, "{tier}");
            assert_eq!(probe.runs(), 1);
        });
    }

    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, CpuFeatures::none());
    runtime.enter(|| {
        let compiled = provider.compile(&runtime).unwrap();
        let declined = compiled.report().unwrap().declined().iter().any(|record| {
            matches!(
                record.reason(),
                DeclineReason::Generator {
                    reason: "the catalog permits no instruction set the emitter targets",
                    ..
                }
            )
        });

        assert!(
            declined
                || cfg!(not(all(
                    target_os = "linux",
                    target_arch = "x86_64",
                    target_pointer_width = "64",
                    target_abi = ""
                )))
        );

        let [x, y, z] = operands(&[40, 40]);
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            eager(&x, &y, &z)
        );
    });
    assert_eq!(probe.runs(), 0, "no instruction set means no emitted call");
    assert_eq!(probe.mapped(), 0, "and nothing was mapped");
}

#[test]
fn only_the_published_definition_under_strict_numerics_reaches_emitted_code() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    runtime.enter(|| {
        let dimensions = [Dimension::Runtime(0), Dimension::Runtime(1)];

        let make = |chain: Chain| {
            let mut builder = Fusion::builder(&runtime);
            let slots: Vec<_> = (0..3)
                .map(|_| {
                    builder
                        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions)
                        .unwrap()
                })
                .collect();
            let output = chain(&mut builder, &slots);
            builder.finish(&[output]).unwrap()
        };

        let [x, y, z] = operands(&[40, 40]);
        // The same chain built independently has the published identity and is served.
        let same = make(|builder, slots| {
            let sum = builder.operation(Add, &slots[..2]).unwrap()[0];
            builder.operation(Mul, &[sum, slots[2]]).unwrap()[0]
        });
        let compiled = runtime.compile(&same, CompileOptions::new()).unwrap();
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            eager(&x, &y, &z)
        );
        assert_eq!(
            probe.runs(),
            1,
            "an independently built identical chain is served"
        );

        // Lookalikes: other operation order, other operations, rewired operands.
        let lookalikes: [(&str, Chain); 3] = [
            ("mul then add", |builder, slots| {
                let product = builder.operation(Mul, &slots[..2]).unwrap()[0];
                builder.operation(Add, &[product, slots[2]]).unwrap()[0]
            }),
            ("add then add", |builder, slots| {
                let sum = builder.operation(Add, &slots[..2]).unwrap()[0];
                builder.operation(Add, &[sum, slots[2]]).unwrap()[0]
            }),
            ("rewired", |builder, slots| {
                let sum = builder.operation(Add, &[slots[2], slots[1]]).unwrap()[0];
                builder.operation(Mul, &[sum, slots[0]]).unwrap()[0]
            }),
        ];
        for (name, chain) in lookalikes {
            let lookalike = make(chain);
            let compiled = runtime.compile(&lookalike, CompileOptions::new()).unwrap();
            let before = probe.runs();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(probe.runs(), before, "{name} never reaches emitted code");
            let expected = lookalike.apply(&runtime, &[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), bits(&expected[0]), "{name}");
        }
    });

    // A runtime that permits contraction is a numerics mismatch: decline, whole definition.
    let relaxed_probe = NativeProbe::new();
    let relaxed_provider = rank_two().with_probe(Arc::clone(&relaxed_probe));
    let relaxed = builder(host())
        .numerics(Numerics::STRICT.allow_contraction())
        .install(relaxed_provider.clone())
        .unwrap()
        .build()
        .unwrap();
    relaxed.enter(|| {
        // Core refuses a shape class under relaxed numerics before any generator runs; an
        // exact request reaches the generator, which declines the numerics itself.
        let compiled = relaxed_provider.compile(&relaxed).unwrap();
        assert!(compiled.report().unwrap().variants().is_empty());

        let [x, y, z] = operands(&[40, 40]);
        let spec = |tensor: &Tensor| {
            TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout().clone(),
                tensor.device().identity(),
            )
        };

        let exact = CompileOptions::new().specialize(Specialization::Exact(Box::from([
            spec(&x),
            spec(&y),
            spec(&z),
        ])));
        let compiled = relaxed
            .compile(&relaxed_provider.definition(&relaxed).unwrap(), exact)
            .unwrap();

        assert!(
            compiled
                .report()
                .unwrap()
                .declined()
                .iter()
                .any(|record| matches!(
                    record.reason(),
                    DeclineReason::Generator {
                        reason: "numerics are not strict",
                        ..
                    }
                ))
        );

        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            eager(&x, &y, &z)
        );
    });

    assert_eq!(relaxed_probe.runs(), 0);
    assert_eq!(relaxed_probe.mapped(), 0);
}

#[test]
fn team_classes_are_declined_so_sizes_above_their_floor_keep_the_interpreted_team_tiles() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = builder_with_workers(host(), 2)
        .install(provider.clone())
        .unwrap()
        .build()
        .unwrap();
    let teams = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        >= 2;
    runtime.enter(|| {
        let compiled = runtime
            .compile(&provider.definition(&runtime).unwrap(), everything_served())
            .unwrap();

        let producers: Vec<_> = compiled
            .report()
            .unwrap()
            .variants()
            .iter()
            .map(|variant| (variant.workers(), variant.producer()))
            .collect();

        assert!(
            producers
                .iter()
                .any(|(workers, producer)| *workers == 1
                    && matches!(producer, Producer::Generator(_)))
        );
        assert_eq!(
            producers
                .iter()
                .any(|(workers, producer)| *workers > 1 && *producer == Producer::InterpretedTiles),
            teams,
            "{producers:?}"
        );
        assert!(producers.iter().all(
            |(workers, producer)| *workers == 1 || !matches!(producer, Producer::Generator(_))
        ));

        for (shape, native) in [
            ([32usize, 32], true),
            ([128, 128], !teams),
            ([300, 300], !teams),
        ] {
            let [x, y, z] = operands(&shape);
            let before = probe.runs();
            assert_eq!(
                bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
                eager(&x, &y, &z)
            );
            assert_eq!(
                probe.runs() - before,
                usize::from(native),
                "{shape:?} teams {teams}"
            );
        }
    });
}
