//! Device candidate tuning of generated schedules on the real driver: legality pruning,
//! fenced end-to-end trials, disabled and inconclusive behaviour, quarantine of a wrong
//! schedule, export and import with target invalidation, guard misses, ownership through
//! eviction, post-launch failure, event timing evidence and the graph policy. Timing here
//! is functional evidence only; the default schedule is made the slowest by a deterministic
//! handicap (it launches twice) so a measured winner never depends on machine noise.
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::kernel::DispatchMode;
use crate::plan::{CompileLimits, CompileOptions, DeviceEntry, Executable, Specialization};
use crate::runtime::{CpuExecutionOptions, CpuThreading, TuningMode, TuningPolicy};
use crate::{BuiltinCpuProvider, Runtime, Tensor};

use crate::cuda::CudaFusedProvider;
use crate::cuda::CudaProvider;
use crate::cuda::fused::entry::FusedEntry;
use crate::cuda::fused::load::{configurations, load_schedules};
use crate::cuda::fused::options::FusedOptions;
use crate::cuda::fused::probe::FusedProbe;
use crate::cuda::fused::provider::tests::support::*;
use crate::cuda::fused::ptx::{Count, FusedNode, FusedOp, Operand};
use crate::cuda::fused::schedule::{name, schedules, useful};

/// Elements of a call large enough that the handicap is a clear share of its time.
pub(in super::super) const LARGE: usize = 1 << 18;
/// Extra default launches: several times a neighbour's end-to-end time in a dev build, so the
/// verdict does not depend on host jitter.
pub(in super::super) const HANDICAP: u32 = 200;
pub(in super::super) const DEFAULT: (u32, u32) = (256, 4);

pub(in super::super) fn policy() -> TuningPolicy {
    TuningPolicy::default()
        .with_mode(TuningMode::Explicit)
        .with_gate_issued_bytes(1)
        .with_gate_flops(1)
        .with_candidates(9)
        .with_scratch_bytes(64 << 20)
        .with_trial_ceiling(Duration::from_millis(200))
        .with_session_budget(Duration::from_secs(10))
        .with_owner_budget(Duration::from_secs(120))
        .with_prepare_budget(Duration::from_secs(60))
}

/// A runtime with the CUDA and fused providers, `policy`, a plan cache of `entries`, and a
/// chance to alter the fused provider (for example its target key).
pub(in super::super) fn build(
    options: FusedOptions,
    (policy, entries): (TuningPolicy, usize),
    tweak: impl FnOnce(&mut CudaFusedProvider),
) -> Rig {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(DispatchMode::automatic())
        .dispatch_trace_limit(256)
        .plan_cache_limit(entries, 8 * 1024 * 1024)
        .tuning(policy)
        .install(BuiltinCpuProvider)
        .unwrap();

    let provider = CudaProvider::try_new(0, LABEL).unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let probe = FusedProbe::new();
    let mut fused = CudaFusedProvider::try_new(&provider)
        .unwrap()
        .options(options)
        .unwrap()
        .with_probe(Arc::clone(&probe));
    tweak(&mut fused);

    // Each test thread starts with an ordinary source; handicapped tests slow it below.
    crate::cuda::fused::probe::SOURCE_EXTRA.with(|extra| extra.set(0));
    let runtime = builder.install(fused).unwrap().build().unwrap();

    Rig {
        runtime,
        device,
        probe,
        provider,
    }
}

/// Makes the default schedule and the unfused source slow by `HANDICAP` repeated launches
/// each, so a neighbouring generated schedule is the deterministic winner. The source's
/// repeats are per thread (the test's own).
pub(in super::super) fn handicap(rig: &Rig) {
    rig.probe
        .inject
        .handicap_default
        .store(HANDICAP, Ordering::SeqCst);
    crate::cuda::fused::probe::SOURCE_EXTRA.with(|extra| extra.set(HANDICAP));
}

pub(in super::super) fn rig(policy: TuningPolicy) -> Rig {
    build(FusedOptions::new(), (policy, 64), |_| {})
}

pub(in super::super) fn compile(rig: &Rig, floor: usize) -> Arc<Executable> {
    let definition = chain(&rig.runtime, rig.device.identity(), (1, HEADLINE));
    let options = CompileOptions::new()
        .limits(CompileLimits {
            min_elements: floor,
            ..CompileLimits::DEFAULT
        })
        .specialize(Specialization::Shape);
    rig.runtime.compile(&definition, options).unwrap()
}

pub(in super::super) fn inputs(
    rig: &Rig,
    count: usize,
    salt: usize,
) -> (Vec<Vec<u32>>, [Tensor; 3]) {
    let cols = columns(3, count, salt);
    let tensors = [0, 1, 2].map(|column| on(&rig.device, &cols[column]));
    (cols, tensors)
}

pub(in super::super) fn expect(cols: &[Vec<u32>]) -> Vec<u32> {
    (0..cols[0].len())
        .map(|row| expected(HEADLINE, &[cols[0][row], cols[1][row], cols[2][row]]))
        .collect()
}

/// Applies on fresh values and returns the schedule name the trace recorded.
pub(in super::super) fn apply_fresh(
    rig: &Rig,
    compiled: &Arc<Executable>,
    (count, salt): (usize, usize),
) -> &'static str {
    let (cols, [x, y, z]) = inputs(rig, count, salt);
    rig.runtime.clear_selected_paths();
    let out = compiled.apply(&[&x, &y, &z]).unwrap();
    assert_same(&bits(&out[0], &rig.runtime), &expect(&cols), "fresh values");

    let paths = rig.runtime.selected_paths();
    let path = paths.last().expect("a traced path");
    assert_eq!(path.name, "generated_device", "{paths:?}");
    path.configuration().name()
}

pub(in super::super) fn ordinal_of(name_: &str) -> usize {
    schedules(DEFAULT, true)
        .iter()
        .position(|&(block, width)| name(block, width) == Some(name_))
        .unwrap_or_else(|| panic!("{name_} is not a published schedule"))
}

pub(in super::super) fn launches_by_schedule(rig: &Rig) -> [usize; 8] {
    std::array::from_fn(|ordinal| rig.probe.schedule_launches(ordinal))
}

/// The most trial runs a preparation makes over `lanes` measured lanes.
pub(in super::super) fn bound(policy: &TuningPolicy, lanes: u64) -> u64 {
    1 + 2
        * (lanes * u64::from(policy.warmup_pairs() + policy.measured_pairs())
            + u64::from(policy.confirmation_pairs()))
}

/// An entry with the headline chain loaded on the rig's context and a fixed 60-SM target.
pub(in super::super) fn entry(rig: &Rig, count: Count) -> FusedEntry {
    let nodes = [
        FusedNode {
            op: FusedOp::Add,
            left: Operand::Input(0),
            right: Operand::Input(1),
        },
        FusedNode {
            op: FusedOp::Mul,
            left: Operand::Previous,
            right: Operand::Input(2),
        },
    ];

    let loaded = load_schedules(
        (&rig.provider.context, None),
        (&nodes, count),
        (
            schedules(DEFAULT, true),
            crate::cuda::fused::load::Supply::Emit,
        ),
    )
    .unwrap();
    let configurations = configurations(&loaded.schedules, (1, 16, 16, 0)).unwrap();

    FusedEntry {
        bytes: 0,
        modules: loaded.modules,
        schedules: loaded.schedules,
        spec: loaded.spec,
        graphs: false,
        timing: false,
        configurations,
        target: [60, 0],
        probe: None,
    }
}

#[test]
fn legality_prunes_deterministically_by_extent_blocks_and_grid() {
    // The pure rule: a candidate needs a full block of vectors, and width 8 a block per SM.
    for (block, width, sms, elements, want) in [
        (256, 4, 60, 1023, false),
        (256, 4, 60, 1024, true),
        (512, 4, 60, 2047, false),
        (256, 8, 60, 59 * 2048, false),
        (256, 8, 60, 59 * 2048 + 1, true),
        (128, 8, 60, 59 * 1024, false),
        (128, 8, 60, 59 * 1024 + 1, true),
        (256, 1, 60, 256, true),
        (256, 1, 60, 255, false),
        (256, 8, 1, 2048, true),
        (256, 8, 2, 2048, false),
    ] {
        assert_eq!(
            useful((block, width), sms, elements),
            want,
            "b{block} v{width} sms {sms} n {elements}"
        );
    }

    // The published list: the default, then the neighbours without repeating it.
    assert_eq!(schedules(DEFAULT, true).len(), 8);
    assert_eq!(schedules(DEFAULT, true)[0], DEFAULT);
    assert_eq!(schedules(DEFAULT, false), [DEFAULT]);
    let moved = schedules((512, 2), true);
    assert_eq!((moved[0], moved.len()), ((512, 2), 8));
    assert_eq!(moved.iter().filter(|pair| **pair == (512, 2)).count(), 1);

    // The entry's rule on the real module set, with a fixed 60-multiprocessor target.
    let rig = build(FusedOptions::new(), (policy(), 4), |_| {});
    let shape = entry(&rig, Count::Runtime);
    let admitted =
        |elements: usize| -> Vec<bool> { (0..9).map(|k| shape.admits(k, elements)).collect() };

    assert_eq!(admitted(0), [false; 9]);
    assert_eq!(
        admitted(1),
        [true, false, false, false, false, false, false, false, false]
    );
    assert_eq!(
        admitted(1024),
        [true, false, true, false, false, true, true, true, false]
    );
    assert_eq!(
        admitted(1 << 20),
        [true, true, true, true, true, true, true, true, false]
    );
    assert_eq!(
        admitted(59 * 2048),
        [true, true, true, false, true, true, true, true, false]
    );

    // The scalar grid must hold for every schedule: 128-thread blocks overflow first.
    assert!(shape.admits(0, 1 << 30) && !shape.admits(0, 1 << 40));
    let exact = entry(&rig, Count::Exact(4096));
    assert!(exact.admits(0, 4096) && !exact.admits(0, 4097) && !exact.admits(1, 4097));
    assert_eq!(exact.configurations().len(), 8);
    assert_eq!(exact.code_bytes(), 0);
}

#[test]
fn every_schedule_computes_the_bit_rule_through_run_with_its_ordinal() {
    let rig = rig(policy());
    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);

        assert_eq!(
            rig.probe.modules_live(),
            3,
            "blocks 256, 512 and 128 of one variant"
        );

        for ordinal in 0..8usize {
            rig.probe
                .inject
                .force_schedule
                .store(ordinal as u32 + 1, Ordering::SeqCst);

            for count in [1usize, 2, 3, 4, 7, 8, 9, 37, 4097, 70_001] {
                let before = rig.probe.schedule_launches(ordinal);
                let used = apply_fresh(&rig, &compiled, (count, ordinal + count));
                let (block, width) = schedules(DEFAULT, true)[ordinal];

                assert_eq!(
                    used,
                    name(DEFAULT.0, DEFAULT.1).unwrap(),
                    "core traces its own choice"
                );
                assert_eq!(rig.probe.schedule_launches(ordinal), before + 1);
                assert_eq!(rig.probe.selected_block(), block);
                assert_eq!(
                    rig.probe.selected_width(),
                    if count >= width as usize { width } else { 1 }
                );
            }
        }

        rig.probe.inject.force_schedule.store(0, Ordering::SeqCst);
    });
}

#[test]
fn disabled_tuning_keeps_the_analytical_default_and_launches_nothing_extra() {
    let rig = rig(policy().with_mode(TuningMode::Disabled));
    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let (_, [x, y, z]) = inputs(&rig, LARGE, 0);
        let error = rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap_err();
        assert_eq!(error.kind(), crate::ErrorKind::Catalog);

        for round in 0..3 {
            assert_eq!(apply_fresh(&rig, &compiled, (LARGE, round)), "cuda-b256-v4");
        }

        assert_eq!(
            rig.probe.launches(),
            3,
            "one launch per call, none for tuning"
        );
        assert_eq!(launches_by_schedule(&rig), [3, 0, 0, 0, 0, 0, 0, 0]);

        let stats = rig.runtime.tuning_stats();
        assert_eq!(
            (stats.sessions(), stats.trial_runs(), stats.records()),
            (0, 0, 0)
        );
    });
}

#[test]
fn explicit_calls_and_automatic_calls_below_either_gate_launch_no_trials() {
    let reuse = 4;
    let automatic = policy()
        .with_mode(TuningMode::Automatic)
        .with_minimum_reuse(reuse);

    for (policy, calls) in [
        (automatic.with_mode(TuningMode::Explicit), reuse + 1),
        (
            automatic
                .with_gate_issued_bytes(u64::MAX)
                .with_gate_flops(u64::MAX),
            reuse + 1,
        ),
        (automatic, reuse - 1),
    ] {
        let rig = rig(policy);
        rig.runtime.enter(|| {
            let compiled = compile(&rig, 1);

            for round in 0..calls {
                assert_eq!(
                    apply_fresh(&rig, &compiled, (4097, round as usize)),
                    "cuda-b256-v4"
                );
            }

            assert_eq!(rig.probe.launches(), calls as usize);
            assert_eq!(
                launches_by_schedule(&rig),
                [calls as usize, 0, 0, 0, 0, 0, 0, 0]
            );

            let stats = rig.runtime.tuning_stats();
            assert_eq!(
                (stats.sessions(), stats.trial_runs(), stats.records()),
                (0, 0, 0),
                "mode {:?}, calls {calls}",
                policy.mode()
            );
            assert_eq!(rig.probe.timed_flights(), 0);
        });

        let probe = Arc::clone(&rig.probe);
        drop(rig);
        assert_eq!(probe.modules_live(), 0);
    }
}

#[test]
#[allow(clippy::print_stderr)] // Prints the event and fenced times.
fn event_timing_is_evidence_only_free_when_off_and_bounded_by_the_fenced_call_when_on() {
    let off = rig(policy());
    off.runtime.enter(|| {
        let compiled = compile(&off, 1);

        for round in 0..3 {
            apply_fresh(&off, &compiled, (1 << 16, round));
        }

        assert_eq!(off.probe.launches(), 3);
        assert_eq!(
            (
                off.probe.timed_flights(),
                off.probe.timed(),
                off.probe.timing_errors()
            ),
            (0, 0, 0),
            "no event timing call without the option"
        );
        assert_eq!(off.probe.gpu_nanos(), 0);
    });

    let on = build(
        FusedOptions::new().with_timing(true),
        (policy(), 64),
        |_| {},
    );
    on.runtime.enter(|| {
        let compiled = compile(&on, 1);
        let (_, [x, y, z]) = inputs(&on, LARGE * 2, 0);
        compiled.apply(&[&x, &y, &z]).unwrap();
        let (mut kernel, mut fenced) = (0, 0);

        for _ in 0..5 {
            let started = Instant::now();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            fenced = u64::try_from(started.elapsed().as_nanos()).unwrap();
            kernel = on.probe.last_gpu_nanos();
            drop(out);

            assert!(
                kernel > 0 && kernel < fenced,
                "event {kernel} ns, fenced {fenced} ns"
            );
        }

        assert_eq!((on.probe.timed_flights(), on.probe.timing_errors()), (6, 0));
        assert_eq!(on.probe.timed(), 6);

        eprintln!("timing evidence: event kernel {kernel} ns, fenced end-to-end {fenced} ns");
    });
}

#[test]
fn tuning_trials_under_the_graph_policy_stay_correct_and_within_the_instance_pool() {
    let rig = build(
        FusedOptions::new().with_graphs(true),
        (policy(), 64),
        |_| {},
    );
    handicap(&rig);
    rig.runtime.enter(|| {
        let compiled = compile(&rig, 1);
        let (_, [x, y, z]) = inputs(&rig, LARGE, 0);
        rig.runtime.prepare(&compiled, &[&x, &y, &z]).unwrap();

        let stats = rig.runtime.tuning_stats();
        assert_eq!(stats.quarantined(), 0, "graph launches validate bitwise");
        assert_eq!(stats.measured() + stats.inconclusive(), 1);
        assert!(
            rig.probe.graph_launches() > 0,
            "trials used graph instances"
        );
        assert!(
            rig.probe.graph_instances_live() <= 4,
            "the pool bound holds"
        );

        apply_fresh(&rig, &compiled, (LARGE, 1));
        assert!(rig.probe.graph_instances_live() <= 4);
    });

    let probe = Arc::clone(&rig.probe);
    drop(rig);
    assert_eq!((probe.modules_live(), probe.graph_instances_live()), (0, 0));
}
