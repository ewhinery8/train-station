//! Generated device entries behind compiled variants: selection for exact and shape classes,
//! equality with the unfused device composition, terminal post-launch failure, complete
//! unfused fallback, ownership through eviction, byte accounting and unchanged CPU compiles.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::operation::TensorSpec;
use train_station::plan::{
    Choice, CompileLimits, CompileOptions, DeclineReason, Producer, Specialization,
    SpecializationPolicy, VariantKind,
};
use train_station::tensor::Layout;
use train_station::{ErrorKind, F32_DTYPE, Tensor};

use super::generated_fixture::{
    IDENTITY, Mode, PENDING, bits, chain, fixture, on, unfused, values,
};
use super::support::FOREIGN;

pub(super) fn served() -> CompileOptions {
    CompileOptions::new().limits(CompileLimits {
        min_elements: 1,
        ..CompileLimits::DEFAULT
    })
}

pub(super) fn spec(count: usize) -> TensorSpec {
    TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(&[count], 4).unwrap(),
        FOREIGN,
    )
}

pub(super) fn operands(device: &train_station::DeviceInstance, count: usize) -> [Tensor; 3] {
    [
        on(device, &values(count, 0)),
        on(device, &values(count, 1)),
        on(device, &values(count, 2)),
    ]
}

#[test]
fn exact_and_shape_classes_are_generated_selected_traced_and_equal_the_unfused_chain() {
    let rig = fixture(8);
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, FOREIGN, false);
        let options = served()
            .specialize(Specialization::Exact(Box::from([
                spec(64),
                spec(64),
                spec(64),
            ])))
            .specialize(Specialization::Shape);
        let compiled = rig.runtime.compile(&definition, options).unwrap();
        let report = compiled.report().unwrap();
        assert_eq!(report.variants().len(), 2, "{:?}", report.declined());
        assert_eq!(report.variants()[0].kind(), VariantKind::Exact);
        assert_eq!(report.variants()[1].kind(), VariantKind::Shape);

        for variant in report.variants() {
            assert_eq!(variant.producer(), Producer::Generator(IDENTITY));
            assert!(variant.bytes() >= 4096, "entry code is charged");
        }

        assert_eq!(rig.probe.count(|probe| &probe.generated), 2);

        let mut expected_runs = 0;
        // 64 hits the exact class; 37, 1 and 1000 the shape class; none run the add/mul kernels.
        for count in [64usize, 37, 1, 1000, 64] {
            let [x, y, z] = operands(&rig.device, count);
            rig.runtime.clear_selected_paths();
            let calls = rig.probe.count(|probe| &probe.kernel_calls);
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            expected_runs += 1;

            let paths = rig.runtime.selected_paths();
            assert_eq!(paths.len(), 1, "{count}: {paths:?}");
            assert_eq!(paths[0].name, "generated_device");
            assert_eq!(
                rig.probe.count(|probe| &probe.runs),
                expected_runs,
                "{count}"
            );
            assert_eq!(rig.probe.count(|probe| &probe.kernel_calls), calls);
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].device().identity(), FOREIGN);
            assert_eq!(
                bits(&rig.runtime, &out[0]),
                unfused(&rig.runtime, [&x, &y, &z])
            );

            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            assert_eq!(
                explained.choice(),
                Choice::Variant(usize::from(count != 64)),
                "{count}"
            );
        }

        // Specialization disabled is the incumbent: the same bits through the two kernels.
        let off = rig
            .runtime
            .compile(
                &chain(&rig.runtime, FOREIGN, false),
                served().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();

        let [x, y, z] = operands(&rig.device, 50);
        let calls = rig.probe.count(|probe| &probe.kernel_calls);

        assert_eq!(
            bits(&rig.runtime, &off.apply(&[&x, &y, &z]).unwrap()[0]),
            unfused(&rig.runtime, [&x, &y, &z]),
        );
        assert_eq!(rig.probe.count(|probe| &probe.runs), expected_runs);
        assert!(rig.probe.count(|probe| &probe.kernel_calls) > calls);

        // A fresh input set after the first retirement reuses the same code.
        let [x, y, z] = operands(&rig.device, 64);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();

        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x, &y, &z])
        );
        assert_eq!(rig.probe.count(|probe| &probe.generated), 2);
    });
}

#[test]
fn a_failure_after_the_call_started_is_terminal_and_never_replayed_or_unfused() {
    for in_wait in [false, true] {
        let rig = fixture(8);
        rig.runtime.enter(|| {
            let compiled = rig
                .runtime
                .compile(&chain(&rig.runtime, FOREIGN, false), served())
                .unwrap();

            let [x, y, z] = operands(&rig.device, 32);
            let calls = rig.probe.count(|probe| &probe.kernel_calls);

            if in_wait {
                rig.probe.fail_wait.store(true, Ordering::SeqCst);
            } else {
                rig.probe.fail_run.store(true, Ordering::SeqCst);
            }

            let error = compiled.apply(&[&x, &y, &z]).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Execution, "{error}");
            assert_eq!(
                rig.probe.count(|probe| &probe.runs),
                1,
                "no replay: {in_wait}"
            );
            assert_eq!(
                rig.probe.count(|probe| &probe.kernel_calls),
                calls,
                "no unfused fallback: {in_wait}"
            );

            // The artifact stays usable for the next invocation.
            rig.probe.fail_run.store(false, Ordering::SeqCst);
            rig.probe.fail_wait.store(false, Ordering::SeqCst);
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(
                bits(&rig.runtime, &out[0]),
                unfused(&rig.runtime, [&x, &y, &z])
            );
            assert_eq!(rig.probe.count(|probe| &probe.runs), 2);
        });
    }
}

#[test]
fn declined_and_failed_generation_run_the_complete_unfused_device_expression() {
    for (mode, expect) in [(Mode::Decline, "decline"), (Mode::Fail, "failed")] {
        let rig = fixture(8);
        rig.probe.set(mode);
        rig.runtime.enter(|| {
            let options = served().specialize(Specialization::Exact(Box::from([
                spec(40),
                spec(40),
                spec(40),
            ])));
            let compiled = rig
                .runtime
                .compile(
                    &chain(&rig.runtime, FOREIGN, false),
                    options.specialize(Specialization::Shape),
                )
                .unwrap();

            let report = compiled.report().unwrap();
            assert!(report.variants().is_empty(), "{expect}");
            assert!(
                report
                    .declined()
                    .iter()
                    .any(|record| match record.reason() {
                        DeclineReason::Generator { identity, reason } =>
                            mode == Mode::Decline
                                && identity == IDENTITY
                                && reason == "injected decline",
                        DeclineReason::GeneratorFailed { identity, kind } =>
                            mode == Mode::Fail
                                && identity == IDENTITY
                                && kind == ErrorKind::Execution,
                        _ => false,
                    }),
                "{expect}: {:?}",
                report.declined()
            );

            let [x, y, z] = operands(&rig.device, 40);
            let before = rig.probe.count(|probe| &probe.kernel_calls);
            rig.runtime.clear_selected_paths();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();

            assert_eq!(
                bits(&rig.runtime, &out[0]),
                unfused(&rig.runtime, [&x, &y, &z])
            );
            assert_eq!(rig.probe.count(|probe| &probe.runs), 0);
            assert!(
                rig.probe.count(|probe| &probe.kernel_calls) >= before + 2,
                "add and mul ran"
            );
            assert!(
                rig.runtime
                    .selected_paths()
                    .iter()
                    .all(|path| path.name != "generated_device")
            );
            assert_eq!(
                rig.probe.count(|probe| &probe.dropped),
                0,
                "nothing was built"
            );
        });
    }
}

#[test]
fn evicting_the_artifact_inside_the_pending_window_keeps_the_entry_until_the_last_owner() {
    let rig = fixture(1);
    rig.runtime.enter(|| {
        let compiled = rig
            .runtime
            .compile(&chain(&rig.runtime, FOREIGN, false), served())
            .unwrap();
        assert_eq!(rig.probe.count(|probe| &probe.generated), 1);
        let [x, y, z] = operands(&rig.device, 48);
        let (runtime, probe) = (rig.runtime.clone(), Arc::clone(&rig.probe));

        // The window runs on the owner thread while the submission is unretired: another
        // definition evicts the first from the one-entry cache and drops its retained copy.
        PENDING.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                assert_eq!(probe.count(|probe| &probe.dropped), 0);
                let before = runtime.plan_cache_stats().evictions;
                let mut builder = train_station::plan::Fusion::builder(&runtime);
                let slots: Vec<_> = (0..2)
                    .map(|_| {
                        builder
                            .input_dimensions(
                                (F32_DTYPE.identity(), FOREIGN),
                                &[train_station::plan::Dimension::Runtime(0)],
                            )
                            .unwrap()
                    })
                    .collect();
                let product = builder.operation(train_station::ops::Mul, &slots).unwrap()[0];
                let other = runtime
                    .compile(&builder.finish(&[product]).unwrap(), served())
                    .unwrap();

                assert!(runtime.plan_cache_stats().evictions > before, "evicted");
                drop(other);
                assert_eq!(
                    probe.count(|probe| &probe.dropped),
                    0,
                    "alive while pending"
                );
            }))
        });

        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(rig.probe.count(|probe| &probe.waits), 1, "the window ran");
        assert!(PENDING.with(|slot| slot.borrow().is_none()));
        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x, &y, &z])
        );
        assert_eq!(
            rig.probe.count(|probe| &probe.dropped),
            0,
            "the caller still owns it"
        );

        drop(compiled);
        drop(out);
        assert_eq!(
            rig.probe.count(|probe| &probe.dropped),
            1,
            "last owner dropped it once"
        );
    });

    assert_eq!(rig.probe.count(|probe| &probe.dropped), 1);
}

#[test]
fn entry_code_bytes_are_charged_against_the_compile_limit_and_dropped_when_over() {
    let rig = fixture(8);
    rig.runtime.enter(|| {
        let compiled = rig
            .runtime
            .compile(&chain(&rig.runtime, FOREIGN, false), served())
            .unwrap();

        let charged = compiled.report().unwrap().variants()[0].bytes();
        assert!((4096..1 << 20).contains(&charged), "{charged}");
        let total = compiled.report().unwrap().bytes();
        assert!(total >= charged, "the artifact figure includes the code");
    });

    // Code alone above the default 1 MiB limit: the variant is dropped (and its entry
    // released) at once, recorded as a byte decline, and the definition still runs unfused.
    let big = fixture(8);
    big.probe.code_bytes.store(1 << 20, Ordering::SeqCst);
    big.runtime.enter(|| {
        let compiled = big
            .runtime
            .compile(&chain(&big.runtime, FOREIGN, false), served())
            .unwrap();

        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty());
        assert!(
            report
                .declined()
                .iter()
                .any(|record| record.reason() == DeclineReason::Bytes),
            "{:?}",
            report.declined()
        );

        assert_eq!(big.probe.count(|probe| &probe.generated), 1);
        assert_eq!(big.probe.count(|probe| &probe.dropped), 1);

        let [x, y, z] = operands(&big.device, 24);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(
            bits(&big.runtime, &out[0]),
            unfused(&big.runtime, [&x, &y, &z])
        );
        assert_eq!(big.probe.count(|probe| &probe.runs), 0);
    });
}
