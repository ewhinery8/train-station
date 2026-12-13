//! Declines, budgets, rigor bounds, collisions, retention and stale confidence.

use std::time::Duration;

use super::super::key::FORCE_COLLISION;
use super::super::{Rigor, TuningDecline, TuningMode, TuningPolicy};
use crate::Tensor;
use crate::kernel::SelectionKind;
use crate::runtime::tuning::tests::kit_tests_support::{
    BASE, FAST, SLOW, Spec, eager, faster, last, probe, runtime_with, scale_fast, tune,
};

const NUMEL: usize = 64;

#[test]
fn minimum_reuse_honors_configured_threshold() {
    for mode in [
        TuningMode::Automatic,
        TuningMode::Explicit,
        TuningMode::Disabled,
    ] {
        for minimum in [0, 256, 1000, u32::MAX] {
            let policy = eager().with_mode(mode).with_minimum_reuse(minimum);
            assert_eq!(
                policy.validate().expect_err("unsupported threshold").kind(),
                crate::ErrorKind::Catalog
            );

            let error = crate::Runtime::builder()
                .tuning(policy)
                .build()
                .err()
                .expect("build rejects threshold");
            assert_eq!(error.kind(), crate::ErrorKind::Catalog);
            assert!(error.message().contains("minimum reuse must be in 1..=255"));
        }
    }

    for minimum in [254, 255] {
        let runtime = runtime_with(vec![BASE, FAST], eager().with_minimum_reuse(minimum));
        for numel in 100..1100 {
            probe::<0>(&runtime, numel);
        }

        let stats = runtime.tuning_stats();
        assert_eq!(
            (stats.promotions(), stats.sessions(), stats.trial_runs()),
            (0, 0, 0)
        );
        runtime.clear_tuning_records();

        for _ in 1..minimum {
            probe::<0>(&runtime, NUMEL);
            let stats = runtime.tuning_stats();
            assert_eq!(
                (stats.promotions(), stats.sessions(), stats.trial_runs()),
                (0, 0, 0)
            );
        }

        probe::<0>(&runtime, NUMEL);
        let stats = runtime.tuning_stats();
        assert_eq!((stats.promotions(), stats.sessions()), (1, 1));
    }
}

#[test]
fn minimum_reuse_preserves_explicit_and_disabled() {
    for mode in [TuningMode::Explicit, TuningMode::Disabled] {
        let policy = eager().with_mode(mode).with_minimum_reuse(255);
        let runtime = runtime_with(vec![BASE, FAST], policy);

        for _ in 0..1000 {
            probe::<0>(&runtime, NUMEL);
        }

        let stats = runtime.tuning_stats();
        assert_eq!(
            (stats.promotions(), stats.sessions(), stats.trial_runs()),
            (0, 0, 0)
        );

        if mode == TuningMode::Explicit {
            prepare_probe(&runtime, NUMEL);
            assert_eq!(runtime.tuning_stats().sessions(), 1);
            assert!(runtime.tuning_stats().trial_runs() > 0);
        }
    }
}

#[test]
fn effects_randomness_and_fallible_contents_never_replay() {
    let runtime = runtime_with(vec![BASE, FAST], eager());

    for _ in 0..30 {
        probe::<2>(&runtime, NUMEL);
        probe::<1>(&runtime, NUMEL);
    }

    let stats = runtime.tuning_stats();
    assert_eq!(stats.declined(TuningDecline::NotReplayable), 60);
    assert_eq!(
        (stats.sessions(), stats.records(), stats.trial_runs()),
        (0, 0, 0)
    );
}

#[test]
fn a_non_replayable_incumbent_declines_each_call() {
    let unsafe_spec = Spec {
        replay: false,
        ..BASE
    };
    let runtime = runtime_with(vec![unsafe_spec, FAST], eager());

    for _ in 0..40 {
        probe::<0>(&runtime, NUMEL);
    }

    let stats = runtime.tuning_stats();
    assert_eq!(stats.declined(TuningDecline::NotReplayable), 40);
    assert_eq!(
        (stats.records(), stats.trial_runs(), stats.sessions()),
        (0, 0, 0)
    );
    assert_eq!(
        last(&probe::<0>(&runtime, NUMEL)).selection(),
        SelectionKind::Analytical
    );
}

#[test]
fn a_gradient_recorded_call_is_never_replayed() {
    let runtime = crate::runtime::tests::support::builtin_runtime();

    runtime.enter(|| {
        let left = Tensor::from_slice(&vec![1.0f32; 100_000])
            .expect("left")
            .requires_grad(true)
            .expect("leaf");
        let right = Tensor::from_slice(&vec![2.0f32; 100_000]).expect("right");

        for _ in 0..30 {
            left.add(&right).expect("add").eval().expect("eval");
        }
    });

    let stats = runtime.tuning_stats();
    assert!(stats.declined(TuningDecline::TrackedInputs) >= 30);
    assert_eq!(
        (stats.sessions(), stats.trial_runs(), stats.records()),
        (0, 0, 0)
    );
}

#[test]
fn a_baseline_beyond_the_ceiling_is_declined_once() {
    let policy = eager()
        .with_trial_ceiling(Duration::from_nanos(500))
        .with_session_budget(Duration::from_micros(50));
    let runtime = runtime_with(vec![BASE, FAST], policy);

    tune(&runtime, NUMEL, 100);
    let stats = runtime.tuning_stats();
    assert_eq!(stats.declined(TuningDecline::TooLong), 1);
    assert!(
        stats.trial_runs() <= 2,
        "one baseline run finds it: {}",
        stats.trial_runs()
    );

    let before = stats.trial_runs();
    for _ in 0..10 {
        probe::<0>(&runtime, NUMEL);
    }
    assert_eq!(runtime.tuning_stats().trial_runs(), before);
}

#[test]
fn memory_variant_and_time_budgets_stop_a_session() {
    let memory = runtime_with(vec![BASE, FAST], eager().with_scratch_bytes(8));

    for _ in 0..30 {
        probe::<0>(&memory, NUMEL);
    }

    let stats = memory.tuning_stats();
    assert_eq!(stats.declined(TuningDecline::Memory), 1);
    assert_eq!(
        stats.trial_runs(),
        0,
        "no private block is checked out over budget"
    );

    let variants = runtime_with(vec![BASE, FAST, SLOW], eager().with_candidates(1));
    for _ in 0..30 {
        probe::<0>(&variants, NUMEL);
    }

    let stats = variants.tuning_stats();
    assert_eq!(stats.declined(TuningDecline::NoCandidates), 1);
    assert!(
        stats.omitted() >= 2,
        "bounded candidates are counted: {}",
        stats.omitted()
    );

    let tight = eager()
        .with_trial_ceiling(Duration::from_nanos(1500))
        .with_session_budget(Duration::from_nanos(6000));
    let timed = runtime_with(vec![BASE, FAST], tight);

    tune(&timed, NUMEL, 100);
    let stats = timed.tuning_stats();
    assert_eq!(
        (stats.timed_out(), stats.measured(), stats.inconclusive()),
        (1, 0, 1)
    );
    assert!(
        stats.trial_nanos() <= 6000 + 2800,
        "no submission after the budget"
    );

    let held = timed.tuning_stats().trial_runs();
    for _ in 0..10 {
        probe::<0>(&timed, NUMEL);
    }

    assert_eq!(
        timed.tuning_stats().trial_runs(),
        held,
        "a stopped session submits nothing"
    );
    assert_eq!(
        timed.memory_stats().requested_live_bytes(),
        0,
        "every private block returned"
    );
}

#[test]
fn the_owner_budget_ends_automatic_tuning() {
    let policy = eager()
        .with_trial_ceiling(Duration::from_nanos(2000))
        .with_session_budget(Duration::from_micros(10))
        .with_owner_budget(Duration::from_micros(15));
    let runtime = runtime_with(vec![BASE, FAST], policy);

    for numel in [64, 96, 128, 160] {
        for _ in 0..40 {
            probe::<0>(&runtime, numel);
        }
    }

    let stats = runtime.tuning_stats();
    assert!(stats.owner_budget_exhausted() >= 1);
    assert!(stats.declined(TuningDecline::BudgetExhausted) >= 1);
    assert!(
        stats.trial_nanos() <= 15_000 + 2800,
        "lifetime spend is bounded: {}",
        stats.trial_nanos()
    );
}

#[test]
fn each_rigor_level_respects_its_run_bound() {
    let estimate = runtime_with(vec![BASE, FAST], eager().with_rigor(Rigor::Estimate));

    for _ in 0..30 {
        probe::<0>(&estimate, NUMEL);
    }
    assert_eq!(estimate.tuning_stats().trial_runs(), 0);

    let mut script = vec![BASE];
    script.extend(faster(5));
    let measure = runtime_with(script, eager());
    tune(&measure, NUMEL, 300);

    let runs = measure.tuning_stats().trial_runs();
    assert_eq!(measure.tuning_stats().measured(), 1);
    assert!((60..=78).contains(&runs), "Measure runs {runs}");

    let mut script = vec![BASE];
    script.extend(faster(30));
    let exhaustive = runtime_with(script, eager().with_rigor(Rigor::Exhaustive));
    tune(&exhaustive, NUMEL, 600);

    let runs = exhaustive.tuning_stats().trial_runs();
    assert_eq!(exhaustive.tuning_stats().measured(), 1);
    assert!((79..=294).contains(&runs), "Exhaustive runs {runs}");
    assert!(
        exhaustive.tuning_stats().omitted() >= 7,
        "the 31 proposals were cut to 24"
    );
}

#[test]
fn estimate_prepare_publishes_the_analytical_choice_without_a_run() {
    let policy = eager()
        .with_mode(TuningMode::Explicit)
        .with_rigor(Rigor::Estimate);
    let runtime = runtime_with(vec![BASE, FAST], policy);

    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32; NUMEL]).expect("input");
        let deferred = input
            .apply(crate::runtime::tuning::tests::kit_tests_support::Probe::<0>)
            .expect("apply");
        runtime
            .prepare(&deferred.executable().expect("executable"), &[&input])
            .expect("prepare");
    });

    let stats = runtime.tuning_stats();
    assert_eq!((stats.trial_runs(), stats.records()), (0, 1));
    assert_eq!(
        last(&probe::<0>(&runtime, NUMEL)).selection(),
        SelectionKind::Analytical
    );
}

#[test]
fn a_forced_fingerprint_collision_never_returns_a_wrong_hit() {
    FORCE_COLLISION.store(true, std::sync::atomic::Ordering::Relaxed);

    let runtime = runtime_with(vec![BASE, FAST], eager());
    tune(&runtime, 64, 200);

    assert_eq!(
        last(&probe::<0>(&runtime, 64)).selection(),
        SelectionKind::Measured
    );

    // A different shape has the same fingerprint, and a different key.
    let other = last(&probe::<0>(&runtime, 96));
    assert_eq!(
        other.selection(),
        SelectionKind::Analytical,
        "exact bytes decide a hit"
    );
    tune(&runtime, 96, 200);

    assert_eq!(
        last(&probe::<0>(&runtime, 96)).selection(),
        SelectionKind::Measured
    );
    assert_eq!(
        last(&probe::<0>(&runtime, 64)).selection(),
        SelectionKind::Measured
    );
    assert_eq!(
        runtime.tuning_stats().records(),
        2,
        "colliding keys share a set"
    );

    FORCE_COLLISION.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn changing_shapes_keep_bounded_retention() {
    let policy = eager().with_record_entries(8).with_record_bytes(4096);
    let runtime = runtime_with(vec![BASE, FAST], policy);

    for numel in (64..200).step_by(8) {
        for _ in 0..60 {
            probe::<0>(&runtime, numel);
        }
    }

    let stats = runtime.tuning_stats();
    assert!(stats.measured() >= 10, "{}", stats.measured());
    assert!(stats.records() <= 8, "entries {}", stats.records());
    assert!(
        stats.record_bytes() <= 4096,
        "bytes {}",
        stats.record_bytes()
    );
    assert!(stats.evictions() > 0);
    assert!(runtime.tuning().table_capacity() <= 8);
}

#[test]
fn a_call_below_the_work_gate_never_touches_the_table() {
    let runtime = runtime_with(vec![BASE, FAST], TuningPolicy::new());

    for _ in 0..50 {
        probe::<0>(&runtime, NUMEL);
    }

    assert!(runtime.tuning().table_untouched());
    let stats = runtime.tuning_stats();
    assert_eq!(
        (stats.hits(), stats.promotions(), stats.records()),
        (0, 0, 0)
    );
}

#[test]
fn a_slower_value_distribution_turns_a_measured_record_stale_with_equal_bits() {
    let policy = eager()
        .with_stale_period(2)
        .with_stale_window(2)
        .with_cooldown_calls(1000);
    let runtime = runtime_with(vec![BASE, FAST], policy);

    tune(&runtime, NUMEL, 200);
    assert_eq!(
        last(&probe::<0>(&runtime, NUMEL)).selection(),
        SelectionKind::Measured
    );

    scale_fast(400);

    let mut kinds = Vec::new();
    for _ in 0..12 {
        // `probe` asserts the doubled values bit for bit on every call.
        kinds.push(last(&probe::<0>(&runtime, NUMEL)).selection());
    }

    assert!(kinds.contains(&SelectionKind::Stale), "{kinds:?}");
    assert_eq!(*kinds.last().expect("calls"), SelectionKind::Stale);
    let stale = last(&probe::<0>(&runtime, NUMEL));
    assert_eq!(
        stale.configuration().name(),
        "probe-base",
        "stale falls back to the incumbent"
    );
    assert!(runtime.tuning_stats().stale_marks() >= 1);
    assert_eq!(
        runtime.tuning_stats().sessions(),
        1,
        "no retune before the cooldown"
    );

    scale_fast(100);
}

/// Explicitly prepares the probe at `numel`; the session is local to the call.
fn prepare_probe(runtime: &crate::Runtime, numel: usize) {
    runtime.enter(|| {
        let input = Tensor::from_slice(&vec![1.0f32; numel]).expect("input");
        let deferred = input
            .apply(crate::runtime::tuning::tests::kit_tests_support::Probe::<0>)
            .expect("apply");
        runtime
            .prepare(&deferred.executable().expect("executable"), &[&input])
            .expect("prepare");
    });
}

#[test]
fn evicting_a_live_sessions_record_does_not_lose_or_corrupt_it() {
    let policy = eager()
        .with_stale_period(1)
        .with_stale_window(1)
        .with_cooldown_calls(3)
        .with_record_entries(4);
    let runtime = runtime_with(vec![BASE, FAST], policy);
    tune(&runtime, NUMEL, 200);
    scale_fast(400);

    for _ in 0..40 {
        if runtime.tuning_stats().retunes() == 1 {
            break;
        }
        probe::<0>(&runtime, NUMEL);
    }

    assert_eq!(runtime.tuning_stats().retunes(), 1, "the cooldown elapsed");
    assert!(runtime.tuning().session_live(), "the retune is in flight");

    // Five more keys fill the four-way table; the stale record is evicted.
    for numel in [96, 128, 160, 192, 224] {
        prepare_probe(&runtime, numel);
    }

    assert!(runtime.tuning_stats().evictions() >= 1);
    assert!(
        runtime.tuning().session_live(),
        "eviction leaves the session alone"
    );

    let before = runtime.tuning_stats().inconclusive() + runtime.tuning_stats().measured();
    for _ in 0..80 {
        probe::<0>(&runtime, NUMEL);
    }

    let stats = runtime.tuning_stats();
    assert!(
        stats.inconclusive() + stats.measured() > before,
        "the session concluded"
    );
    assert_eq!(stats.abandoned(), 0);
    assert!(!runtime.tuning().session_live());

    scale_fast(100);
    assert_eq!(
        last(&probe::<0>(&runtime, NUMEL)).configuration().name(),
        "probe-base"
    );
}

#[test]
fn a_session_is_abandoned_after_too_many_foreign_calls() {
    let runtime = runtime_with(vec![BASE, FAST], eager());
    for _ in 0..12 {
        probe::<0>(&runtime, 64);
    }

    assert!(runtime.tuning().session_live());
    for _ in 0..300 {
        probe::<0>(&runtime, 96);
    }

    let stats = runtime.tuning_stats();
    assert_eq!(stats.abandoned(), 1);
    assert!(
        stats.measured() + stats.inconclusive() >= 2,
        "the other key then tuned"
    );
}

#[test]
fn a_retune_does_not_run_a_quarantined_schedule_again() {
    let policy = eager()
        .with_stale_period(1)
        .with_stale_window(1)
        .with_cooldown_calls(2);
    let runtime = runtime_with(
        vec![
            BASE,
            crate::runtime::tuning::tests::kit_tests_support::WRONG,
            FAST,
        ],
        policy,
    );
    tune(&runtime, NUMEL, 200);
    assert_eq!(runtime.tuning_stats().quarantined(), 1);
    scale_fast(400);

    for _ in 0..60 {
        probe::<0>(&runtime, NUMEL);
    }

    let stats = runtime.tuning_stats();
    assert!(stats.retunes() >= 1, "the stale record was retuned");
    assert_eq!(
        stats.quarantined(),
        1,
        "the quarantine bit carried into the retune"
    );

    scale_fast(100);
}
