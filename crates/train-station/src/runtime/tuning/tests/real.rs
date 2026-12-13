//! Built-in kernels under the default policy and the real clock: whatever the timings
//! decide, every published result matches an untuned runtime bit for bit.

use super::super::{TuningDecline, TuningMode, TuningPolicy};
use crate::kernel::{DispatchMode, SelectionKind};
use crate::ops::shared::tests::test_support::bits;
use crate::runtime::{
    tests::support::builtin_runtime,
    tuning::tests::kit_tests_support::{
        BASE, FAST, Probe, eager, last, probe, runtime_shared, runtime_with, tune,
    },
};
use crate::{ReduceOptions, Runtime, Tensor};

fn untuned() -> Runtime {
    Runtime::builder()
        .tuning(TuningPolicy::new().with_mode(TuningMode::Disabled))
        .install(crate::BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime")
}

fn values(numel: usize, round: usize) -> Vec<f32> {
    (0..numel)
        .map(|index| ((index * 31 + round * 17) % 977) as f32 * 0.25 - 100.0)
        .collect()
}

#[test]
fn builtin_add_matches_an_untuned_runtime_through_a_whole_session() {
    let (tuned, plain) = (builtin_runtime(), untuned());
    for round in 0..80 {
        let left = values(100_000, round);
        let right = values(100_000, round + 5);
        let expected = plain.enter(|| {
            let sum = Tensor::from_slice(&left)
                .expect("left")
                .add(&Tensor::from_slice(&right).expect("right"))
                .expect("add");
            bits(&sum)
        });
        let actual = tuned.enter(|| {
            let sum = Tensor::from_slice(&left)
                .expect("left")
                .add(&Tensor::from_slice(&right).expect("right"))
                .expect("add");
            bits(&sum)
        });
        assert_eq!(actual, expected, "round {round}");
    }

    let stats = tuned.tuning_stats();
    assert!(
        stats.promotions() >= 1,
        "an above-gate repeated shape earns a session"
    );
    assert_eq!((stats.quarantined(), stats.trial_failures()), (0, 0));
    assert_eq!(tuned.memory_stats().requested_live_bytes(), 0);
}

#[test]
fn builtin_matmul_and_a_shared_attribute_reduction_tune_without_changing_bits() {
    let (tuned, plain) = (builtin_runtime(), untuned());
    let options = ReduceOptions::new(vec![1isize], false);
    for round in 0..60 {
        let matrix = values(128 * 128, round);
        let vector = values(128 * 128, round + 3);
        let run = |runtime: &Runtime| {
            runtime.enter(|| {
                let left = Tensor::from_slice(&matrix)
                    .expect("left")
                    .reshape(&[128, 128])
                    .expect("shape");
                let right = Tensor::from_slice(&vector)
                    .expect("right")
                    .reshape(&[128, 128])
                    .expect("shape");
                let product = left.matmul(&right).expect("matmul");
                let reduced = Tensor::from_slice(&values(1 << 18, round))
                    .expect("flat")
                    .reshape(&[512, 512])
                    .expect("shape")
                    .sum_dims(&options)
                    .expect("sum");
                (bits(&product), bits(&reduced))
            })
        };
        assert_eq!(run(&tuned), run(&plain), "round {round}");
    }

    let stats = tuned.tuning_stats();
    assert!(
        stats.promotions() >= 2,
        "matmul and the reduction each earn a session"
    );
    assert_eq!((stats.quarantined(), stats.trial_failures()), (0, 0));
}

#[test]
fn forced_dispatch_and_relaxed_numerics_never_tune() {
    let forced = Runtime::builder()
        .tuning(eager())
        .tuning_clock(crate::runtime::tuning::tests::kit_tests_support::fake_clock)
        .dispatch_mode(DispatchMode::force("probe_cpu", "1.0.0"))
        .install(crate::BuiltinCpuProvider)
        .expect("builtin")
        .install(
            crate::runtime::tuning::tests::kit_tests_support::ProbeProvider::new(vec![BASE, FAST]),
        )
        .expect("probe")
        .build()
        .expect("runtime");

    for _ in 0..30 {
        probe::<0>(&forced, 64);
    }
    assert_eq!(
        forced
            .tuning_stats()
            .declined(TuningDecline::ForcedDispatch),
        30
    );
    assert_eq!(forced.tuning_stats().sessions(), 0);

    let relaxed = Runtime::builder()
        .tuning(eager())
        .tuning_clock(crate::runtime::tuning::tests::kit_tests_support::fake_clock)
        .numerics(crate::operation::Numerics::strict().allow_contraction())
        .install(crate::BuiltinCpuProvider)
        .expect("builtin")
        .install(
            crate::runtime::tuning::tests::kit_tests_support::ProbeProvider::new(vec![BASE, FAST]),
        )
        .expect("probe")
        .build()
        .expect("runtime");

    for _ in 0..30 {
        probe::<0>(&relaxed, 64);
    }
    assert_eq!(relaxed.tuning_stats().declined(TuningDecline::Numerics), 30);
    assert_eq!(relaxed.tuning_stats().sessions(), 0);
}

#[test]
fn a_key_over_one_kibibyte_is_declined_without_a_record() {
    let runtime = runtime_with(vec![BASE, FAST], eager());
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32])
            .expect("scalar")
            .reshape(&[1; 40])
            .expect("rank 40");
        for _ in 0..12 {
            input
                .apply(Probe::<0>)
                .expect("apply")
                .eval()
                .expect("eval");
        }
    });

    let stats = runtime.tuning_stats();
    assert_eq!(stats.declined(TuningDecline::KeyTooLarge), 12);
    assert_eq!((stats.records(), stats.sessions()), (0, 0));
}

#[test]
fn records_survive_a_topology_refresh_that_finds_the_same_machine() {
    let shared = std::sync::Arc::new(
        crate::runtime::CpuExecutor::try_new(
            crate::runtime::CpuExecutionOptions::new().with_max_workers(2),
        )
        .expect("executor"),
    );
    let runtime = runtime_shared(
        crate::runtime::tuning::tests::kit_tests_support::ProbeProvider::new(vec![BASE, FAST]),
        eager(),
        (std::sync::Arc::clone(&shared), None),
    );
    tune(&runtime, 64, 200);
    let before = shared.topology_epoch();
    shared.refresh_topology().expect("refresh");
    assert!(shared.topology_epoch() > before, "the epoch moved");

    let path = last(&probe::<0>(&runtime, 64));
    assert_eq!(
        path.selection(),
        SelectionKind::Measured,
        "equal fingerprint, same record"
    );
}

#[test]
fn a_prepared_executable_serves_fresh_inputs_from_its_record() {
    let runtime = runtime_with(vec![BASE, FAST], eager().with_mode(TuningMode::Explicit));

    let executable = runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; 64]).expect("input");
        let deferred = input.apply(Probe::<0>).expect("apply");
        let executable = deferred.executable().expect("executable");
        runtime.prepare(&executable, &[&input]).expect("prepare");
        executable
    });

    let trials = runtime.tuning_stats().trial_runs();
    runtime.clear_selected_paths();

    runtime.enter(|| {
        let fresh = Tensor::from_slice(&values(64, 9)).expect("fresh");
        let outputs = runtime.with_dispatch_trace(8, || {
            let outputs = executable.run(&runtime, &[&fresh]).expect("run");
            outputs[0].to_vec::<f32>().expect("values")
        });
        assert!(
            outputs
                .iter()
                .zip(values(64, 9))
                .all(|(got, source)| *got == source * 2.0)
        );
    });

    assert_eq!(
        last(&runtime.selected_paths()).selection(),
        SelectionKind::Measured
    );
    assert_eq!(
        runtime.tuning_stats().trial_runs(),
        trials,
        "a hit never retimes"
    );
}

#[test]
fn explicit_preparation_reports_actual_outcome() {
    crate::runtime::tuning::tests::subject_kit_tests_support::alone(
        "tests::real::explicit_preparation_reports_actual_outcome",
        || {
            preparation_reuses_only_a_compatible_measured_binding();
            preparation_remeasures_an_incompatible_import();
            preparation_reports_analytical_and_inconclusive_choices();
            preparation_reports_declines_and_preserves_disabled_errors();
        },
    );
}

fn preparation_reuses_only_a_compatible_measured_binding() {
    use super::super::PreparationOutcome;

    let policy = eager().with_mode(TuningMode::Explicit);
    let runtime = runtime_with(vec![BASE, FAST], policy);
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
        let output = input.apply(Probe::<0>).unwrap();
        let executable = output.executable().unwrap();
        assert_eq!(runtime.tuning_stats().trial_runs(), 0);
        let report = runtime.prepare_report(&executable, &[&input]).unwrap();
        assert_eq!(report.outcome(), PreparationOutcome::Measured);
        assert!(report.is_measured());
        assert!(report.trial_runs() > 1);
        assert_eq!(report.trial_runs(), runtime.tuning_stats().trial_runs());
        let retained = runtime.prepare_report(&executable, &[&input]).unwrap();
        assert_eq!(retained.outcome(), PreparationOutcome::Reused);
        assert_eq!(retained.trial_runs(), 0);
        assert!(runtime.tuning().preparation.get().is_none());
        assert_eq!(
            last(&probe::<0>(&runtime, 64)).selection(),
            SelectionKind::Measured
        );
        assert_eq!(
            last(&runtime.selected_paths()).configuration().name(),
            "probe-fast"
        );
        assert!(runtime.tuning().preparation.get().is_none());
        assert_eq!(runtime.tuning_stats().trial_runs(), report.trial_runs());

        let matrix = input.reshape(&[8, 8]).unwrap();
        let changed = matrix.apply(Probe::<0>).unwrap().executable().unwrap();
        let before = runtime.tuning_stats().trial_runs();
        let report = runtime.prepare_report(&changed, &[&matrix]).unwrap();
        assert_eq!(report.outcome(), PreparationOutcome::Measured);
        assert_eq!(
            report.trial_runs(),
            runtime.tuning_stats().trial_runs() - before
        );
        assert!(report.trial_runs() > 0, "changed layout has its own key");
        let before = runtime.tuning_stats().trial_runs();
        assert!(runtime.prepare_report(&executable, &[&matrix]).is_err());
        assert_eq!(runtime.tuning_stats().trial_runs(), before);
        assert!(runtime.tuning().preparation.get().is_none());
    });

    let imported = runtime_with(vec![BASE, FAST], policy);
    assert_eq!(
        imported.import_tuning(&runtime.export_tuning()).accepted(),
        2
    );
    imported.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
        let executable = input.apply(Probe::<0>).unwrap().executable().unwrap();
        let report = imported.prepare_report(&executable, &[&input]).unwrap();
        assert_eq!(report.outcome(), PreparationOutcome::Reused);
        assert_eq!(report.trial_runs(), 0);
        assert_eq!(
            last(&probe::<0>(&imported, 64)).selection(),
            SelectionKind::Measured
        );
        assert_eq!(imported.tuning_stats().trial_runs(), 0);
    });
}

fn preparation_remeasures_an_incompatible_import() {
    use super::super::PreparationOutcome;

    let policy = eager().with_mode(TuningMode::Explicit);
    let source = runtime_with(vec![BASE, FAST], policy);
    source.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
        let executable = input.apply(Probe::<0>).unwrap().executable().unwrap();
        assert!(
            source
                .prepare_report(&executable, &[&input])
                .unwrap()
                .is_measured()
        );
    });

    let mut blob = source.export_tuning();
    let needle = b"probe-fast";
    let at = blob
        .windows(needle.len())
        .position(|part| part == needle)
        .unwrap();
    blob[at..at + needle.len()].copy_from_slice(b"probe-ghos");
    let runtime = runtime_with(vec![BASE, FAST], policy);
    assert_eq!(
        runtime
            .import_tuning(&crate::runtime::tuning::tests::transfer_tests::reseal(blob))
            .accepted(),
        1
    );

    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
        let executable = input.apply(Probe::<0>).unwrap().executable().unwrap();
        let report = runtime.prepare_report(&executable, &[&input]).unwrap();
        assert_eq!(report.outcome(), PreparationOutcome::Measured);
        assert!(
            report.trial_runs() > 1,
            "an incompatible import cannot count as reuse"
        );
        assert_eq!(report.trial_runs(), runtime.tuning_stats().trial_runs());
        assert_eq!(runtime.tuning_stats().import_ineligible(), 1);
        assert_eq!(
            last(&probe::<0>(&runtime, 64)).configuration().name(),
            "probe-fast"
        );
        assert!(runtime.tuning().preparation.get().is_none());
    });
}

fn preparation_reports_analytical_and_inconclusive_choices() {
    use std::time::Duration;

    use super::super::{PreparationOutcome, Rigor};
    use crate::runtime::tuning::tests::kit_tests_support::SLOW;

    let explicit = eager().with_mode(TuningMode::Explicit);

    for (script, policy, expected, selection) in [
        (
            vec![BASE, FAST],
            explicit.with_rigor(Rigor::Estimate),
            PreparationOutcome::Estimate,
            SelectionKind::Analytical,
        ),
        (
            vec![BASE, SLOW],
            explicit,
            PreparationOutcome::Inconclusive,
            SelectionKind::Inconclusive,
        ),
        (
            vec![BASE, FAST],
            explicit.with_record_entries(4).with_record_bytes(4),
            PreparationOutcome::Inconclusive,
            SelectionKind::Analytical,
        ),
        (
            vec![BASE, FAST],
            explicit
                .with_trial_ceiling(Duration::from_nanos(1000))
                .with_prepare_budget(Duration::from_nanos(1000)),
            PreparationOutcome::Inconclusive,
            SelectionKind::Inconclusive,
        ),
    ] {
        let runtime = runtime_with(script, policy);
        runtime.enter(|| {
            let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
            let executable = input.apply(Probe::<0>).unwrap().executable().unwrap();
            let report = runtime.prepare_report(&executable, &[&input]).unwrap();
            assert_eq!(report.outcome(), expected);
            assert!(!report.is_measured());
            assert_eq!(report.trial_runs(), runtime.tuning_stats().trial_runs());
            if policy.rigor() == Rigor::Estimate {
                assert_eq!(report.trial_runs(), 0);
            } else if policy.prepare_budget() == Duration::from_nanos(1000) {
                assert_eq!(report.trial_runs(), 1, "budget ends after the reference");
                assert_eq!(runtime.tuning_stats().timed_out(), 1);
            } else {
                assert!(report.trial_runs() > 1);
            }
            assert_eq!(last(&probe::<0>(&runtime, 64)).selection(), selection);
            assert_eq!(
                last(&runtime.selected_paths()).configuration().name(),
                "probe-base"
            );
            assert!(runtime.tuning().preparation.get().is_none());
        });
    }
}

fn preparation_reports_declines_and_preserves_disabled_errors() {
    use super::super::PreparationOutcome;

    let explicit = eager().with_mode(TuningMode::Explicit);
    for (script, policy, reason) in [
        (vec![BASE], explicit, TuningDecline::NoCandidates),
        (
            vec![BASE, FAST],
            explicit.with_scratch_bytes(1),
            TuningDecline::Memory,
        ),
    ] {
        let runtime = runtime_with(script, policy);
        runtime.enter(|| {
            let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
            let executable = input.apply(Probe::<0>).unwrap().executable().unwrap();
            let report = runtime.prepare_report(&executable, &[&input]).unwrap();
            assert_eq!(report.outcome(), PreparationOutcome::Declined(reason));
            assert_eq!(report.trial_runs(), 0);
            assert_eq!(runtime.tuning_stats().trial_runs(), 0);
            assert_eq!(runtime.tuning_stats().declined(reason), 1);
            let retained = runtime.prepare_report(&executable, &[&input]).unwrap();
            assert_eq!(retained, report);
            assert_eq!(
                last(&probe::<0>(&runtime, 64)).selection(),
                SelectionKind::Analytical
            );
        });
    }

    let runtime = runtime_with(vec![BASE, FAST], explicit);
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
        let executable = input.apply(Probe::<0>).unwrap().executable().unwrap();
        let tracked = input.requires_grad(true).unwrap();
        let report = runtime.prepare_report(&executable, &[&tracked]).unwrap();
        assert_eq!(
            report.outcome(),
            PreparationOutcome::Declined(TuningDecline::TrackedInputs)
        );
        assert_eq!(report.trial_runs(), 0);
        assert_eq!(runtime.tuning_stats().trial_runs(), 0);
        assert!(tracked.grad().is_none());
    });

    let disabled = runtime_with(vec![BASE, FAST], explicit.with_mode(TuningMode::Disabled));
    disabled.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; 64]).unwrap();
        let executable = input.apply(Probe::<0>).unwrap().executable().unwrap();
        let original = disabled.prepare(&executable, &[&input]).unwrap_err();
        let reported = disabled.prepare_report(&executable, &[&input]).unwrap_err();
        assert_eq!(original.kind(), reported.kind());
        assert_eq!(original.to_string(), reported.to_string());
        assert_eq!(disabled.tuning_stats().trial_runs(), 0);
        assert!(disabled.tuning().preparation.get().is_none());
    });
}
