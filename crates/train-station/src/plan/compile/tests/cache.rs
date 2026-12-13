//! Identity sharing, collisions, saturation, eviction and native-entry failure.
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::operation::TensorSpec;
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{
    Choice, CompileLimits, CompileOptions, DeclineReason, Specialization, SpecializationPolicy,
    compile::tests::lifetime::{Probe, native, runtime_with},
    compile::tests::{add_mul, builder_with, ordinary, ramp},
};
use crate::runtime::{CpuFeatures, CpuThreading};
use crate::{BuiltinCpuProvider, ErrorKind, Tensor};

#[test]
fn compiled_policy_matches_cold_in_both_orders() {
    crate::plan::compile::tests::policy_test_support::check_policy_orders();
}

#[test]
fn unsized_attributes_compile_without_cache_retention_and_keep_byte_limits() {
    let runtime = runtime_with(CpuThreading::CallerOnly, |_| {});
    runtime.enter(|| {
        let input = Tensor::ones(&[8, 4]).unwrap();
        let mut builder = crate::plan::Fusion::builder(&runtime);
        let slot = builder
            .input(crate::plan::compile::tests::spec(&input))
            .unwrap();
        let output = builder
            .operation(
                crate::ops::SumDims::new(crate::ReduceOptions::new([1], false)),
                &[slot],
            )
            .unwrap()[0];
        let definition = builder.finish(&[output]).unwrap();
        let limits = CompileLimits {
            declined: 0,
            ..CompileLimits::DEFAULT
        };
        let options = CompileOptions::new().limits(limits);
        let first = runtime.compile(&definition, options.clone()).unwrap();
        let second = runtime.compile(&definition, options.clone()).unwrap();

        assert!(!Arc::ptr_eq(&first, &second));
        assert!(crate::plan::compile::variants::compiled_bytes(&first).is_none());
        let cached = runtime.plan_cache_stats();
        assert_eq!((cached.entries, cached.retained_bytes), (0, 0));

        let limits = CompileLimits {
            bytes: first.report().unwrap().bytes() - 1,
            ..limits
        };
        let error = runtime
            .compile(&definition, options.limits(limits))
            .err()
            .unwrap();

        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert_eq!(
            error.message(),
            "compiled definition exceeds the byte limit before any variant"
        );
    });
}

#[test]
fn equal_compilations_share_one_artifact_and_collisions_never_alias() {
    let runtime = runtime_with(CpuThreading::CallerOnly, |_| {});
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let first = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let generations = runtime.plan_cache_stats().generations;
        let second = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(runtime.plan_cache_stats().generations, generations);

        let other = runtime
            .compile(
                &definition,
                CompileOptions::new().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();

        assert!(!Arc::ptr_eq(&first, &other));
        assert!(other.report().unwrap().variants().is_empty());

        // Force every stored fingerprint equal to the disabled artifact's: both entries are
        // candidates for its lookup and only the exact comparator selects the right one.
        let resolved = crate::plan::compile::Resolved {
            policy: SpecializationPolicy::Disabled,
            limits: CompileLimits::DEFAULT,
            requests: crate::plan::compile::build::Requests {
                exact: Vec::new(),
                shape: true,
            },
        };

        crate::plan::cache::force_collision(
            &runtime,
            &crate::plan::compile::compile_identity(&runtime, &definition, &resolved),
        );

        let hits = runtime.plan_cache_stats().hits;
        let disabled = runtime
            .compile(
                &definition,
                CompileOptions::new().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();

        assert!(Arc::ptr_eq(&other, &disabled));
        assert_eq!(runtime.plan_cache_stats().hits, hits + 1);

        let again = runtime.compile(&definition, CompileOptions::new()).unwrap();
        assert!(!Arc::ptr_eq(&again, &disabled));

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );

        assert_eq!(
            bits(&again.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );
    });
}

#[test]
fn variant_and_byte_saturation_drop_higher_classes_and_record_why() {
    let runtime = runtime_with(CpuThreading::HelpersAllowed, |_| {});
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let full = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let teams = crate::plan::compile::tests::teams(&runtime);

        assert_eq!(
            full.report().unwrap().variants().len(),
            1 + usize::from(teams)
        );

        let limited = runtime
            .compile(
                &definition,
                CompileOptions::new().limits(CompileLimits {
                    variants: 1,
                    ..CompileLimits::DEFAULT
                }),
            )
            .unwrap();

        let report = limited.report().unwrap();
        assert_eq!(report.variants().len(), 1);
        assert_eq!(report.variants()[0].workers(), 1);
        assert_eq!(
            report
                .declined()
                .iter()
                .any(|record| record.reason() == DeclineReason::Variants),
            teams
        );

        let count = 20_000;
        let (x, y, z) = (
            ramp(&[1, count], 0.25),
            ramp(&[1, count], -0.5),
            ramp(&[1, count], 0.125),
        );

        assert!(matches!(
            limited.explain(&[&x, &y, &z]).unwrap().choice(),
            Choice::Variant(0)
        ));

        assert_eq!(
            bits(&limited.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );

        let bare = runtime
            .compile(
                &definition,
                CompileOptions::new().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();
        let base = bare.report().unwrap().bytes();

        let tight = runtime
            .compile(
                &definition,
                CompileOptions::new().limits(CompileLimits {
                    bytes: base + 16,
                    ..CompileLimits::DEFAULT
                }),
            )
            .unwrap();

        let report = tight.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(
            report
                .declined()
                .iter()
                .any(|record| record.reason() == DeclineReason::Bytes)
        );

        assert_eq!(
            bits(&tight.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );

        assert_eq!(
            runtime
                .compile(
                    &definition,
                    CompileOptions::new().limits(CompileLimits {
                        bytes: 64,
                        ..CompileLimits::DEFAULT
                    })
                )
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Catalog
        );

        assert_eq!(
            runtime
                .compile(
                    &definition,
                    CompileOptions::new()
                        .limits(CompileLimits {
                            variants: 1,
                            ..CompileLimits::DEFAULT
                        })
                        .specialize(Specialization::Shape)
                        .specialize(Specialization::Exact(Box::from([])))
                )
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Catalog
        );
    });
}

#[test]
fn evicted_artifacts_keep_variant_code_alive_until_the_last_reference() {
    let probe = Probe::default();
    let mut options = builder_with(CpuThreading::CallerOnly, CpuFeatures::detect())
        .plan_cache_limit(1, 8 * 1024 * 1024)
        .install(BuiltinCpuProvider)
        .unwrap();
    native(&probe, false)(&mut options);
    let runtime = options.build().unwrap();
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let shape = [6usize, 5];
        let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));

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

        let first = runtime.compile(&definition, exact.clone()).unwrap();
        assert_eq!(runtime.plan_cache_stats().entries, 1);

        let variant = match &first.plan.extension {
            crate::plan::Extension::Variants(set) => Arc::clone(&set.variants[0].executable),
            _ => unreachable!(),
        };

        // A second artifact evicts the first from the one-entry cache; drop the caller's handle too.
        let second = runtime
            .compile(&definition, exact.policy(SpecializationPolicy::Disabled))
            .unwrap();

        assert!(runtime.plan_cache_stats().evictions >= 1);
        assert!(!Arc::ptr_eq(&first, &second));
        drop(first);
        assert!(!probe.dropped.load(Ordering::SeqCst));

        let values = crate::execution::bind_executable(&variant, &runtime, &[&x, &y, &z]);
        drop(variant);
        assert!(
            !probe.dropped.load(Ordering::SeqCst),
            "deferred recipe keeps the code"
        );

        let output = Tensor::from_value(Rc::clone(&values.as_ref()[0]));
        assert_eq!(bits(&output), ordinary(&x, &y, &z));
        drop((output, values));
        assert!(probe.dropped.load(Ordering::SeqCst));
    });
}

#[test]
fn the_byte_limit_bounds_opaque_disabled_and_generated_roots() {
    let probe = Probe::default();
    let runtime = runtime_with(CpuThreading::CallerOnly, native(&probe, false));
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let mut opaque = add_mul(&runtime, 2, false);
        opaque.identity = None;

        let shape = [6usize, 5];
        let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));

        let specs: Box<[TensorSpec]> = [&x, &y, &z]
            .map(|tensor| {
                TensorSpec::new(
                    tensor.dtype().identity(),
                    tensor.layout().clone(),
                    tensor.device().identity(),
                )
            })
            .into();

        let exact = CompileOptions::new().specialize(Specialization::Exact(specs));

        let cases = [
            (
                "disabled",
                &definition,
                exact.clone().policy(SpecializationPolicy::Disabled),
            ),
            ("opaque", &opaque, exact.clone()),
            ("generated", &definition, exact),
        ];

        for (label, fusion, options) in cases {
            let free = runtime.compile(fusion, options.clone()).unwrap();
            let full = free.report().unwrap().bytes();

            assert_eq!(
                free.report().unwrap().variants().len(),
                usize::from(label == "generated"),
                "{label}"
            );

            // Zero bytes cannot hold the mandatory root, even when no variant is built.
            let zero = CompileLimits {
                bytes: 0,
                ..CompileLimits::DEFAULT
            };

            assert_eq!(
                runtime
                    .compile(fusion, options.clone().limits(zero))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Catalog,
                "{label}"
            );

            for limit in [full - 1, full, full + 1] {
                let limits = CompileLimits {
                    bytes: limit,
                    ..CompileLimits::DEFAULT
                };

                let compiled = match runtime.compile(fusion, options.clone().limits(limits)) {
                    Ok(compiled) => compiled,
                    Err(error) => {
                        assert_eq!(error.kind(), ErrorKind::Catalog, "{label} {limit}");
                        assert!(limit < full, "{label}: the exact figure fits");
                        continue;
                    }
                };

                let report = compiled.report().unwrap();
                assert!(report.bytes() <= limit, "{label} {limit}: {report:?}");

                let charged: usize = report
                    .variants()
                    .iter()
                    .map(|variant| variant.bytes())
                    .sum();
                assert!(charged <= report.bytes(), "{label} {limit}");

                if limit >= full {
                    assert_eq!(report.bytes(), full, "{label} {limit}");
                } else if label == "generated" {
                    // The counted entry drops; a cheaper producer may still fit.
                    assert!(
                        report.variants().iter().all(|variant| !matches!(
                            variant.producer(),
                            crate::plan::Producer::Generator(_)
                        )),
                        "{limit}: {report:?}"
                    );
                    assert!(probe.dropped.load(Ordering::SeqCst));
                    assert!(
                        report
                            .declined()
                            .iter()
                            .any(|record| record.reason() == DeclineReason::Bytes),
                        "{report:?}"
                    );
                }

                assert_eq!(
                    bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
                    ordinary(&x, &y, &z),
                    "{label} {limit}"
                );
            }
        }
    });
}

#[test]
fn native_entry_failure_runs_once_propagates_and_never_falls_back() {
    let probe = Probe::default();
    let runtime = runtime_with(CpuThreading::CallerOnly, native(&probe, true));
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );

        probe.fail.store(true, Ordering::SeqCst);
        runtime.clear_selected_paths();

        let error = compiled.apply(&[&x, &y, &z]).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert!(error.to_string().contains("injected entry failure"));
        assert_eq!(probe.runs.load(Ordering::SeqCst), 1);

        let names: Vec<_> = runtime
            .selected_paths()
            .iter()
            .map(|path| path.name)
            .collect();
        assert_eq!(names, ["generated_native"]);

        probe.fail.store(false, Ordering::SeqCst);
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );
        assert_eq!(probe.runs.load(Ordering::SeqCst), 2);
    });
}

#[test]
fn one_figure_bounds_compile_limits_and_cache_retention() {
    let runtime = runtime_with(CpuThreading::CallerOnly, |_| {});
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let before = runtime.plan_cache_stats().retained_bytes;
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let bytes = compiled.report().unwrap().bytes();
        let charged = runtime.plan_cache_stats().retained_bytes - before;

        // The cache charges the artifact figure plus its identity key and entry slot.
        assert!(
            charged >= bytes && charged < bytes + 16 * 1024,
            "{charged} {bytes}"
        );
    });

    let small = builder_with(CpuThreading::CallerOnly, CpuFeatures::detect())
        .plan_cache_limit(8, 4096)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    small.enter(|| {
        let compiled = small
            .compile(&add_mul(&small, 2, false), CompileOptions::new())
            .unwrap();

        assert!(compiled.report().unwrap().bytes() > 4096);
        assert_eq!(small.plan_cache_stats().entries, 0);

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );

        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );
    });
}

#[test]
fn clearing_the_plan_cache_empties_residency_and_keeps_live_handles() {
    let runtime = runtime_with(CpuThreading::CallerOnly, |_| {});
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let held = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let before = runtime.plan_cache_stats();
        assert!(before.entries >= 1 && before.retained_bytes > 0);

        let fork = runtime.fork();
        runtime.clear_plan_cache();

        let cleared = runtime.plan_cache_stats();
        assert_eq!((cleared.entries, cleared.retained_bytes), (0, 0));
        assert_eq!(cleared.generations, before.generations);
        assert_eq!(cleared.evictions, before.evictions);
        assert_eq!(fork.plan_cache_stats().entries, 0);

        // The held handle still runs; the same definition now regenerates a distinct artifact.
        let (x, y, z) = (
            ramp(&[8, 8], 0.25),
            ramp(&[8, 8], -0.5),
            ramp(&[8, 8], 0.125),
        );

        assert_eq!(
            bits(&held.apply(&[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );

        let again = runtime.compile(&definition, CompileOptions::new()).unwrap();
        assert!(!Arc::ptr_eq(&held, &again));

        let after = runtime.plan_cache_stats();
        assert_eq!(after.generations, before.generations + 1);
        assert_eq!(after.entries, before.entries);
        assert_eq!(after.retained_bytes, before.retained_bytes);

        // Hits resume against the regenerated entry; clearing an empty cache is a no-op.
        let hits = after.hits;
        let third = runtime.compile(&definition, CompileOptions::new()).unwrap();
        assert!(Arc::ptr_eq(&again, &third));
        assert_eq!(runtime.plan_cache_stats().hits, hits + 1);
        runtime.clear_plan_cache();
        runtime.clear_plan_cache();
        assert_eq!(runtime.plan_cache_stats().entries, 0);
    });
}
