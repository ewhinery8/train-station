//! Finite code, variant and cache bounds through the public API: the variant and byte
//! limits of one compilation, owner-local plan-cache retention across many definitions,
//! and steady-state calls that never grow residency. Build and startup time are not
//! asserted here.

use train_station::operation::TensorSpec;
use train_station::ops::Add;
use train_station::plan::{
    CompileLimits, CompileOptions, CompileReport, Dimension, Fusion, Specialization,
    SpecializationPolicy, VariantKind,
};
use train_station::runtime::CPU_DEVICE;
use train_station::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor};

fn runtime(entries: usize, bytes: usize) -> Runtime {
    Runtime::builder()
        .fusion(true)
        .plan_cache_limit(entries, bytes)
        .install(BuiltinCpuProvider)
        .expect("builtin provider")
        .build()
        .expect("freeze catalog")
}

/// `x + y` over one runtime-labelled axis.
fn sum(runtime: &Runtime) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let dimensions = [Dimension::Runtime(0)];
    let representation = (F32_DTYPE.identity(), CPU_DEVICE);
    let x = builder
        .input_dimensions(representation, &dimensions)
        .unwrap();
    let y = builder
        .input_dimensions(representation, &dimensions)
        .unwrap();
    let out = builder.operation(Add, &[x, y]).unwrap()[0];
    builder.finish(&[out]).unwrap()
}

fn ramp(length: usize) -> Tensor {
    Tensor::from_iter((0..length).map(|index| index as f32 + 0.5), &[length]).unwrap()
}

fn expected(length: usize) -> Vec<f32> {
    (0..length)
        .map(|index| 2.0 * (index as f32 + 0.5))
        .collect()
}

fn exact(length: usize) -> Specialization {
    let spec = |tensor: &Tensor| {
        TensorSpec::new(
            tensor.dtype().identity(),
            tensor.layout().clone(),
            tensor.device().identity(),
        )
    };

    let (x, y) = (ramp(length), ramp(length));
    Specialization::Exact(Box::from([spec(&x), spec(&y)]))
}

#[test]
fn the_variant_limit_bounds_requests_and_resident_variants() {
    let runtime = runtime(256, 8 << 20);
    runtime.enter(|| {
        // Two nodes save an intermediate, admitting serial tiles without helpers.
        let mut builder = Fusion::builder(&runtime);
        let dimensions = [Dimension::Runtime(0)];
        let representation = (F32_DTYPE.identity(), CPU_DEVICE);
        let x = builder
            .input_dimensions(representation, &dimensions)
            .unwrap();
        let y = builder
            .input_dimensions(representation, &dimensions)
            .unwrap();
        let added = builder.operation(Add, &[x, y]).unwrap()[0];
        let out = builder.operation(Add, &[added, y]).unwrap()[0];
        let definition = builder.finish(&[out]).unwrap();

        let options = |count: usize| {
            // Extra worker classes or exact requests share the same variant limit.
            (1..count).fold(
                CompileOptions::new().specialize(Specialization::Shape),
                |options, index| options.specialize(exact(2048 << index)),
            )
        };

        for limit in [1usize, 2, 3] {
            let limits = CompileLimits {
                variants: limit,
                ..CompileLimits::DEFAULT
            };

            // At the limit: accepted, bounded and exact.
            let compiled = runtime
                .compile(&definition, options(limit).limits(limits))
                .unwrap();
            let report = compiled.report().unwrap();
            assert!(report.variants().len() <= limit, "{limit}");
            assert!(!report.variants().is_empty(), "{limit}: {report:?}");

            let length = 65_536;
            let (x, y) = (ramp(length), ramp(length));
            assert_eq!(
                compiled.apply(&[&x, &y]).unwrap()[0]
                    .to_vec::<f32>()
                    .unwrap(),
                (0..length)
                    .map(|index| 3.0 * (index as f32 + 0.5))
                    .collect::<Vec<_>>()
            );

            // One past the limit is a catalog refusal, not a silent truncation.
            let error = runtime
                .compile(&definition, options(limit + 1).limits(limits))
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Catalog, "{limit}");
        }

        // The default bound holds for the guarded-shape request too.
        let report = runtime
            .compile(&definition, CompileOptions::new())
            .unwrap()
            .report()
            .unwrap()
            .clone();
        assert!(report.variants().len() <= CompileLimits::DEFAULT.variants);
    });
}

/// Compiles unrestricted, then at zero, one byte short, exactly and one byte above its
/// figure. Every success stays within its limit, zero refuses, and the exact figure still
/// admits every variant the unrestricted compilation kept.
fn assert_boundary(
    runtime: &Runtime,
    definition: &Fusion,
    options: &CompileOptions,
) -> CompileReport {
    let label = format!("{options:?} ({} outputs)", definition.outputs().len());
    let free = runtime.compile(definition, options.clone()).unwrap();
    let free = free.report().unwrap().clone();
    let full = free.bytes();

    assert!(full > 0, "{label}");

    for limit in [0, full - 1, full, full + 1] {
        let limits = CompileLimits {
            bytes: limit,
            ..CompileLimits::DEFAULT
        };

        match runtime.compile(definition, options.clone().limits(limits)) {
            Ok(compiled) => {
                let report = compiled.report().unwrap();

                assert!(
                    report.bytes() <= limit,
                    "{label}: {} > {limit}",
                    report.bytes()
                );
                assert_ne!(limit, 0, "{label}: no artifact fits zero bytes");
                if limit >= full {
                    assert_eq!(report.variants().len(), free.variants().len(), "{label}");
                    assert_eq!(report.bytes(), full, "{label}");
                }

                assert_eq!(
                    report.declined().len() + report.omitted_declines(),
                    free.declined().len() + free.omitted_declines(),
                    "{label}: {limit}"
                );

                if limit == full - 1 && !free.variants().is_empty() && !free.declined().is_empty() {
                    assert_eq!(report.variants().len(), free.variants().len());
                    assert!(report.omitted_declines() > free.omitted_declines());
                }

                // A byte-limited artifact still computes the whole definition.
                let (x, y) = (ramp(4096), ramp(4096));
                let outputs = compiled.apply(&[&x, &y]).unwrap();
                assert_eq!(outputs.len(), definition.outputs().len());
                let source = definition.apply(runtime, &[&x, &y]).unwrap();
                for (output, expected) in outputs.iter().zip(source.iter()) {
                    assert_eq!(
                        output.to_vec::<f32>().unwrap(),
                        expected.to_vec::<f32>().unwrap(),
                        "{label}: {limit}"
                    );
                }
            }
            Err(error) => {
                assert_eq!(error.kind(), ErrorKind::Catalog, "{label}: {limit}");
                assert!(limit < full, "{label}: the exact figure must be admitted");
            }
        }
    }

    free
}

#[test]
fn the_byte_limit_bounds_the_whole_artifact_or_refuses() {
    let runtime = runtime(256, 8 << 20);
    runtime.enter(|| {
        let mut accepted = 0;
        let mut refused = 0;

        for bytes in [1usize, 256, 1024, 4096, 16 << 10, 64 << 10, 1 << 20] {
            let limits = CompileLimits {
                bytes,
                ..CompileLimits::DEFAULT
            };

            match runtime.compile(&sum(&runtime), CompileOptions::new().limits(limits)) {
                Ok(compiled) => {
                    accepted += 1;
                    let report = compiled.report().unwrap();
                    assert!(report.bytes() <= bytes, "{} > {bytes}", report.bytes());

                    let in_variants: usize = report
                        .variants()
                        .iter()
                        .map(|variant| variant.bytes())
                        .sum();
                    assert!(in_variants <= report.bytes(), "{bytes}");

                    // A byte-limited artifact is still correct, with or without variants.
                    let (x, y) = (ramp(4096), ramp(4096));
                    assert_eq!(
                        compiled.apply(&[&x, &y]).unwrap()[0]
                            .to_vec::<f32>()
                            .unwrap(),
                        expected(4096),
                        "{bytes}"
                    );
                }
                Err(error) => {
                    refused += 1;
                    assert_eq!(error.kind(), ErrorKind::Catalog, "{bytes}");
                }
            }
        }

        assert!(accepted >= 1, "the default one MiB figure must be accepted");
        assert!(refused >= 1, "one byte cannot hold any artifact");

        // Zero, one byte short and exact budgets on a definition that builds no variant,
        // on the guarded-shape default, and on exact plus shape requests with declines.
        assert_boundary(
            &runtime,
            &sum(&runtime),
            &CompileOptions::new().policy(SpecializationPolicy::Disabled),
        );
        assert_boundary(&runtime, &sum(&runtime), &CompileOptions::new());

        let mut builder = Fusion::builder(&runtime);
        let spec = (F32_DTYPE.identity(), CPU_DEVICE);
        let dimensions = [Dimension::Runtime(0)];
        let x = builder.input_dimensions(spec, &dimensions).unwrap();
        let y = builder.input_dimensions(spec, &dimensions).unwrap();
        let sum = builder.operation(Add, &[x, y]).unwrap()[0];
        let twice = builder.operation(Add, &[sum, y]).unwrap()[0];
        let chain = builder.finish(&[twice]).unwrap();

        let report = assert_boundary(
            &runtime,
            &chain,
            &CompileOptions::new()
                .specialize(Specialization::Shape)
                .specialize(exact(0))
                .specialize(exact(2048))
                .specialize(exact(4096)),
        );
        assert!(!report.declined().is_empty());

        for kind in [VariantKind::Exact, VariantKind::Shape] {
            assert!(
                report
                    .variants()
                    .iter()
                    .any(|variant| variant.kind() == kind),
                "missing {kind:?}: {report:?}"
            );
        }

        let mut builder = Fusion::builder(&runtime);
        let x = builder.input_dimensions(spec, &dimensions).unwrap();
        let y = builder.input_dimensions(spec, &dimensions).unwrap();
        builder.operation(Add, &[x, y]).unwrap();
        let unprojected = builder.finish(&[]).unwrap();
        assert_boundary(&runtime, &unprojected, &CompileOptions::new());
    });
}

#[test]
fn plan_cache_retention_stays_within_entry_and_byte_limits() {
    for (entries, bytes) in [(3usize, 8usize << 20), (256, 16 << 10)] {
        let runtime = runtime(entries, bytes);
        runtime.enter(|| {
            let held = runtime
                .compile(
                    &sum(&runtime),
                    CompileOptions::new().specialize(exact(2048)),
                )
                .unwrap();

            let mut peak_entries = 0;
            for round in 0..16 {
                // Distinct layouts are distinct identities, so every round is a new entry.
                let compiled = runtime
                    .compile(
                        &sum(&runtime),
                        CompileOptions::new().specialize(exact(2049 + round)),
                    )
                    .unwrap();

                let stats = runtime.plan_cache_stats();
                assert!(stats.entries <= entries, "{entries}/{bytes}: {stats:?}");
                assert!(
                    stats.retained_bytes <= bytes,
                    "{entries}/{bytes}: {stats:?}"
                );
                peak_entries = peak_entries.max(stats.entries);
                drop(compiled);
            }

            let stats = runtime.plan_cache_stats();
            assert!(peak_entries >= 1, "{entries}/{bytes}");
            assert!(
                stats.evictions >= 1,
                "{entries}/{bytes}: bounded retention evicts: {stats:?}"
            );

            // An evicted artifact still runs exactly while a handle holds it.
            let (x, y) = (ramp(2048), ramp(2048));
            assert_eq!(
                held.apply(&[&x, &y]).unwrap()[0].to_vec::<f32>().unwrap(),
                expected(2048)
            );

            runtime.clear_plan_cache();
            let cleared = runtime.plan_cache_stats();
            assert_eq!((cleared.entries, cleared.retained_bytes), (0, 0));
        });
    }
}

#[test]
fn changing_extents_through_one_artifact_do_not_grow_residency() {
    let runtime = runtime(256, 8 << 20);
    runtime.enter(|| {
        let compiled = runtime
            .compile(&sum(&runtime), CompileOptions::new())
            .unwrap();
        let first = runtime.plan_cache_stats();

        // Below, at and above the shape floor, including non-multiples of any lane width.
        for length in (1..=96).map(|index| index * 37) {
            let (x, y) = (ramp(length), ramp(length));
            assert_eq!(
                compiled.apply(&[&x, &y]).unwrap()[0]
                    .to_vec::<f32>()
                    .unwrap(),
                expected(length),
                "{length}"
            );
        }

        let after = runtime.plan_cache_stats();
        assert_eq!(after.entries, first.entries);
        assert_eq!(after.retained_bytes, first.retained_bytes);
        assert_eq!(after.generations, first.generations);
        assert_eq!(after.evictions, first.evictions);
    });
}
