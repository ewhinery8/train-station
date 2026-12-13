//! Public-API acceptance of bounded autotuning: a custom kernel provider with scripted
//! schedules (correct, faster, wrong bits, slower, non-replayable operations) driven
//! through disabled, first-use analytical, repeated tuning, explicit preparation,
//! quarantine, decline, export and import into a fresh runtime, smaller worker
//! limits and concurrent owners. Timings are real: every schedule busy-waits for its
//! scripted duration, so the winner is decided by the engine's own clock.
mod scripted;

use std::sync::Arc;

use train_station::kernel::SelectionKind;
use train_station::runtime::{
    CpuExecutionOptions, CpuExecutor, HardwareProfile, ImportOutcome, QuarantineReason, Rigor,
    TuningDecline, TuningMode, TuningPolicy,
};
use train_station::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

use scripted::{
    BASE, ELEMENTS, FAST, SLOW, Scale, ScaleProvider, Schedule, WRONG, call, eager, measured,
    reseal, runtime, tune,
};

const SCRIPT: [Schedule; 4] = [BASE, FAST, WRONG, SLOW];

#[test]
fn disabled_mode_is_analytical_and_never_tunes() {
    let provider = ScaleProvider::new(&SCRIPT);
    let runtime = runtime(&provider, eager().with_mode(TuningMode::Disabled));

    for _ in 0..60 {
        let (name, selection) = call::<0>(&runtime, ELEMENTS);
        assert_eq!(name.as_deref(), Some("scripted-base"));
        assert_eq!(selection, SelectionKind::Disabled);
    }

    let stats = runtime.tuning_stats();
    assert_eq!(
        (stats.sessions(), stats.trial_runs(), stats.hits()),
        (0, 0, 0)
    );

    assert_eq!(provider.runs_of(&FAST), 0, "no trial ever ran");
    assert_eq!(provider.runs_of(&WRONG) + provider.runs_of(&SLOW), 0);

    let executable = runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; ELEMENTS]).unwrap();
        input.apply(Scale::<0>).unwrap().executable().unwrap()
    });

    let error = runtime
        .prepare(
            &executable,
            &[&Tensor::from_slice(&[1.0f32; ELEMENTS]).unwrap()],
        )
        .expect_err("prepare needs a tuning policy");

    assert_eq!(error.kind(), ErrorKind::Catalog);
}

#[test]
fn first_use_is_analytical_and_repetition_selects_the_measured_winner() {
    let provider = ScaleProvider::new(&SCRIPT);
    let runtime = runtime(&provider, eager());

    let (name, selection) = call::<0>(&runtime, ELEMENTS);
    assert_eq!(
        (name.as_deref(), selection),
        (Some("scripted-base"), SelectionKind::Analytical),
        "the first call runs the analytical schedule and starts no search"
    );
    assert_eq!(runtime.tuning_stats().sessions(), 0);

    let calls = tune(&runtime, 600);
    let stats = runtime.tuning_stats();
    assert_eq!(
        (stats.measured(), stats.quarantined()),
        (1, 1),
        "{stats:?} after {calls} calls"
    );

    let (winner, selection) = call::<0>(&runtime, ELEMENTS);
    assert_eq!(
        (winner.as_deref(), selection),
        (Some("scripted-fast"), SelectionKind::Measured)
    );

    let runs = stats.trial_runs();
    let (fast, wrong, slow) = (
        provider.runs_of(&FAST),
        provider.runs_of(&WRONG),
        provider.runs_of(&SLOW),
    );

    for _ in 0..50 {
        let (winner, selection) = call::<0>(&runtime, ELEMENTS);
        assert_eq!(
            (winner.as_deref(), selection),
            (Some("scripted-fast"), SelectionKind::Measured)
        );
    }

    let after = runtime.tuning_stats();
    assert_eq!(after.trial_runs(), runs, "a record hit retimes nothing");
    assert!(after.hits() >= 50);

    assert_eq!(
        provider.runs_of(&WRONG),
        wrong,
        "a quarantined schedule never runs again"
    );
    assert_eq!(provider.runs_of(&SLOW), slow);
    assert_eq!(
        provider.runs_of(&FAST),
        fast + 50,
        "one production run per hit"
    );

    let diagnostics = runtime.tuning_diagnostics();
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(diagnostics[0].reason(), QuarantineReason::WrongBits);
    assert_eq!(diagnostics[0].configuration().name(), "scripted-wrong");

    assert!(
        after.validated() > 0,
        "candidates were compared bit for bit: {after:?}"
    );

    let payback = after.payback().expect("a measured winner has a payback");
    assert!(payback.saving_nanos() > 0 && payback.extra_cost_nanos() > 0);
    assert!(payback.net_nanos(10_000) > 0, "{payback:?}");
}

#[test]
fn explicit_mode_tunes_only_when_prepared() {
    let provider = ScaleProvider::new(&SCRIPT);
    let runtime = runtime(&provider, eager().with_mode(TuningMode::Explicit));

    for _ in 0..40 {
        call::<0>(&runtime, ELEMENTS);
    }

    assert_eq!(
        runtime.tuning_stats().sessions(),
        0,
        "automatic search is off"
    );

    let (executable, input) = runtime.enter(|| {
        let input = Tensor::from_slice(&[1.5f32; ELEMENTS]).unwrap();
        (
            input.apply(Scale::<0>).unwrap().executable().unwrap(),
            input,
        )
    });

    let before = input.to_vec::<f32>().unwrap();
    runtime.prepare(&executable, &[&input]).expect("prepare");

    let stats = runtime.tuning_stats();
    assert_eq!((stats.sessions(), stats.measured()), (1, 1), "{stats:?}");
    assert_eq!(
        input.to_vec::<f32>().unwrap(),
        before,
        "prepare leaves inputs alone"
    );

    let (winner, selection) = call::<0>(&runtime, ELEMENTS);
    assert_eq!(
        (winner.as_deref(), selection),
        (Some("scripted-fast"), SelectionKind::Measured)
    );

    assert_eq!(
        runtime.tuning_stats().sessions(),
        1,
        "the hit starts no session"
    );
}

#[test]
fn estimate_rigor_runs_no_trials_and_exhaustive_stays_bounded() {
    let provider = ScaleProvider::new(&SCRIPT);
    let estimate = runtime(&provider, eager().with_rigor(Rigor::Estimate));

    for _ in 0..60 {
        call::<0>(&estimate, ELEMENTS);
    }

    assert_eq!(estimate.tuning_stats().trial_runs(), 0);

    let exhaustive = runtime(&provider, eager().with_rigor(Rigor::Exhaustive));
    tune(&exhaustive, 800);
    let stats = exhaustive.tuning_stats();

    assert!(
        stats.trial_runs() > 0 && stats.trial_runs() <= 24 * 2 * 6 + 6,
        "{stats:?}"
    );
}

#[test]
fn non_replayable_operations_decline_and_are_never_replayed() {
    let provider = ScaleProvider::new(&SCRIPT);
    let runtime = runtime(&provider, eager());

    for _ in 0..80 {
        call::<1>(&runtime, ELEMENTS);
        call::<2>(&runtime, ELEMENTS);
    }

    let stats = runtime.tuning_stats();
    assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0), "{stats:?}");
    assert!(stats.declined(TuningDecline::NotReplayable) >= 160);

    assert_eq!(
        provider.runs_of(&FAST) + provider.runs_of(&WRONG) + provider.runs_of(&SLOW),
        0
    );
}

#[test]
fn excluding_every_alternative_keeps_the_incumbent_without_trials() {
    let unsafe_to_replay = Schedule {
        name: "scripted-effect",
        workers: 1,
        spin_micros: 1,
        wrong: false,
        replay: false,
    };

    let provider = ScaleProvider::new(&[BASE, unsafe_to_replay]);
    let runtime = runtime(&provider, eager());

    for _ in 0..80 {
        let (name, selection) = call::<0>(&runtime, ELEMENTS);
        assert_eq!(name.as_deref(), Some("scripted-base"));
        assert_eq!(selection, SelectionKind::Analytical);
    }

    let stats = runtime.tuning_stats();
    assert_eq!((stats.sessions(), stats.trial_runs()), (0, 0), "{stats:?}");
    assert_eq!(stats.declined(TuningDecline::NoCandidates), 1, "{stats:?}");
    assert_eq!(stats.declined(TuningDecline::NotReplayable), 0, "{stats:?}");
    assert_eq!((stats.records(), stats.omitted()), (1, 1));

    assert_eq!(provider.runs_of(&unsafe_to_replay), 0);
}

#[test]
fn a_below_gate_call_and_a_one_shot_shape_pay_no_search() {
    let provider = ScaleProvider::new(&SCRIPT);
    let gated = runtime(&provider, TuningPolicy::new());

    for _ in 0..80 {
        call::<0>(&gated, ELEMENTS);
    }

    let stats = gated.tuning_stats();
    assert_eq!((stats.sessions(), stats.records(), stats.hits()), (0, 0, 0));

    let shapes = runtime(&provider, eager());
    for elements in 1..=60 {
        call::<0>(&shapes, elements);
    }

    let stats = shapes.tuning_stats();
    assert_eq!((stats.sessions(), stats.records()), (0, 0), "{stats:?}");
}

#[test]
fn exported_records_select_the_same_schedule_in_a_fresh_runtime_with_no_trials() {
    let provider = ScaleProvider::new(&SCRIPT);
    let source = measured(&provider);
    let blob = source.export_tuning();
    assert_eq!(blob, source.export_tuning(), "export is canonical");

    let fresh = runtime(&provider, eager());
    let report = fresh.import_tuning(&blob);
    assert_eq!(
        (report.outcome(), report.accepted()),
        (ImportOutcome::Accepted, 1)
    );

    let (winner, selection) = call::<0>(&fresh, ELEMENTS);
    assert_eq!(
        (winner.as_deref(), selection),
        (Some("scripted-fast"), SelectionKind::Measured)
    );

    let stats = fresh.tuning_stats();
    assert_eq!(
        (stats.sessions(), stats.trial_runs(), stats.imported()),
        (0, 0, 1)
    );

    assert_eq!(
        fresh.export_tuning(),
        blob,
        "the revalidated record exports unchanged"
    );
}

#[test]
fn corrupt_foreign_stale_and_forged_records_are_ignored() {
    let provider = ScaleProvider::new(&SCRIPT);
    let blob = measured(&provider).export_tuning();
    let fresh = runtime(&provider, eager());

    let mut flipped = blob.clone();
    flipped[blob.len() / 2] ^= 0x10;

    assert_eq!(
        fresh.import_tuning(&flipped).outcome(),
        ImportOutcome::Corrupt
    );
    assert_eq!(
        fresh.import_tuning(&blob[..blob.len() - 1]).outcome(),
        ImportOutcome::Corrupt
    );

    // The same machine with another catalog (the scripted provider is absent): stale.
    let other_catalog = Runtime::builder()
        .tuning(eager())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let report = other_catalog.import_tuning(&blob);
    assert_eq!(
        (report.outcome(), report.accepted()),
        (ImportOutcome::Stale, 0)
    );

    // Another hardware profile: the same machine restricted to one allowed processor.
    let one_processor = HardwareProfile::detect().allowed_cpus()[0];
    let restricted = CpuExecutionOptions::new().with_allowed_cpus(&[one_processor]);
    let narrow = Runtime::builder()
        .tuning(eager())
        .cpu_executor(Arc::new(CpuExecutor::try_new(restricted.clone()).unwrap()))
        .cpu_execution(restricted)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(provider.clone())
        .unwrap()
        .build()
        .unwrap();
    let report = narrow.import_tuning(&blob);
    assert_eq!(
        (report.outcome(), report.accepted()),
        (ImportOutcome::Foreign, 0)
    );

    let stats = fresh.tuning_stats();
    assert_eq!((stats.import_corrupt(), stats.records()), (2, 0));
    assert_eq!(other_catalog.tuning_stats().import_stale(), 1);
    assert_eq!(narrow.tuning_stats().import_foreign(), 1);

    // A forged winner with a valid checksum: the stored schedule name is rewritten to one
    // no kernel offers. The record is accepted as imported, then dropped by the first
    // call's revalidation, which runs no trial.
    let needle = FAST.name.as_bytes();
    let at = blob
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("the winner's name is stored");

    let mut forged = blob.clone();
    forged[at..at + needle.len()].copy_from_slice(b"scripted-ghos");
    let report = fresh.import_tuning(&reseal(forged));
    assert_eq!(
        (report.outcome(), report.accepted()),
        (ImportOutcome::Accepted, 1)
    );

    let (winner, selection) = call::<0>(&fresh, ELEMENTS);
    assert_eq!(
        (winner.as_deref(), selection),
        (Some("scripted-base"), SelectionKind::Analytical),
        "the forged winner is not a legal candidate"
    );

    let stats = fresh.tuning_stats();
    assert_eq!(
        (
            stats.import_ineligible(),
            stats.sessions(),
            stats.trial_runs()
        ),
        (1, 0, 0)
    );
}

#[test]
fn a_smaller_worker_limit_keeps_the_key_apart_and_the_grant_legal() {
    let team = Schedule {
        name: "scripted-team2",
        workers: 2,
        spin_micros: 2,
        wrong: false,
        replay: true,
    };

    let provider = ScaleProvider::new(&[BASE, team]);
    let wide = Runtime::builder()
        .tuning(eager())
        .dispatch_trace_limit(64)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(provider.clone())
        .unwrap()
        .build()
        .unwrap();

    tune(&wide, 600);
    assert_eq!(
        wide.tuning_stats().measured(),
        1,
        "{:?}",
        wide.tuning_stats()
    );

    let (winner, _) = call::<0>(&wide, ELEMENTS);
    assert_eq!(winner.as_deref(), Some("scripted-team2"));

    let blob = wide.export_tuning();
    let ran = provider.runs_of(&team);

    // A one-worker owner has another key: the two-worker record is never used, and no
    // schedule wider than its grant ever runs.
    let narrow = runtime(&provider, eager());
    assert_eq!(
        narrow.import_tuning(&blob).outcome(),
        ImportOutcome::Accepted
    );

    for _ in 0..30 {
        let (name, selection) = call::<0>(&narrow, ELEMENTS);
        assert_eq!(name.as_deref(), Some("scripted-base"), "{selection:?}");
    }

    assert_eq!(provider.runs_of(&team), ran);

    let stats = narrow.tuning_stats();
    assert_eq!(
        (stats.sessions(), stats.trial_runs(), stats.imported()),
        (0, 0, 1)
    );
    assert_eq!(stats.declined(TuningDecline::NoCandidates), 1, "{stats:?}");
}

#[test]
fn concurrent_owners_tune_independently_and_leave_nothing_running() {
    let provider = ScaleProvider::new(&SCRIPT);
    let executor = Arc::new(
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(4)).expect("executor"),
    );

    std::thread::scope(|scope| {
        for _ in 0..4 {
            let (provider, executor) = (provider.clone(), Arc::clone(&executor));
            scope.spawn(move || {
                let runtime = Runtime::builder()
                    .tuning(eager())
                    .dispatch_trace_limit(64)
                    .cpu_executor(executor)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .install(provider)
                    .unwrap()
                    .build()
                    .unwrap();

                tune(&runtime, 800);

                for _ in 0..40 {
                    call::<0>(&runtime, ELEMENTS);
                }

                let stats = runtime.tuning_stats();
                assert_eq!(stats.trial_failures(), 0, "{stats:?}");
                assert_eq!(
                    stats.sessions(),
                    stats.measured() + stats.inconclusive() + stats.abandoned(),
                    "{stats:?}"
                );
            });
        }
    });

    assert_eq!(
        CpuExecutor::process_active(),
        0,
        "no trial or production worker stays live"
    );
}
