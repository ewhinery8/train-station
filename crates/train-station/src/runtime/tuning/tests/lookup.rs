//! Tracked lookup can consume only a local measured record and never advances tuning.

use super::super::candidates::Call;
use super::super::key::{AttributeKey, KeyFacts};
use super::super::observe::{Follow, Resolution};
use super::super::operation_case::OperationCase;
use super::super::record::{Candidate, Foreign, Record, RecordState, Wire};
use super::super::subject::{KeyCache, Subject};
use crate::kernel::{
    ConfigurationQuery, KernelSignature, SelectedSchedule, SelectionKind, select_kernel,
};
use crate::operation::{Numerics, TensorSpec};
use crate::ops::Add;
use crate::runtime::{CpuExecutionOptions, CpuThreading, HardwareFingerprint, TuningPolicy};
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, F32_DTYPE, Runtime};

fn runtime() -> Runtime {
    Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_threading(CpuThreading::CallerOnly)
                .with_max_workers(1),
        )
        .tuning(
            TuningPolicy::new()
                .with_gate_issued_bytes(1)
                .with_gate_flops(1)
                .with_minimum_reuse(1),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn with_call<T>(
    runtime: &Runtime,
    layout: &Layout,
    body: impl for<'call> FnOnce(Call<'call>, SelectedSchedule<'call>) -> T,
) -> T {
    let descriptor = runtime.catalog().operation_for::<Add>().unwrap();
    let spec = TensorSpec::new(F32_DTYPE.identity(), layout, crate::runtime::CPU_DEVICE);
    let inputs = [spec, spec];
    let outputs = [spec];
    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };

    let hardware = runtime.cpu_hardware();
    let selected = select_kernel(
        runtime.catalog(),
        (descriptor.id(), &()),
        ConfigurationQuery::new(signature, Some(&hardware), 1),
    )
    .unwrap();

    body(
        Call {
            runtime,
            descriptor,
            operation: descriptor.id(),
            attributes: &(),
            signature,
            hardware: &hardware,
            worker_limit: 1,
            tracked: true,
        },
        selected,
    )
}

fn record(runtime: &Runtime, layout: &Layout, state: RecordState) -> Record {
    with_call(runtime, layout, |call, selected| {
        let case = OperationCase {
            call: &call,
            facts: KeyFacts::of(&call, AttributeKey::Unit),
            key: KeyCache::new(),
        };
        let subject: &dyn Subject = &case;
        let (fingerprint, key) = subject.owned().unwrap();

        let winner = Candidate::incumbent(selected.kernel_index, selected.configuration);
        let mut record = Record::new(fingerprint, key, winner);
        record.state.set(state);

        if state == RecordState::Imported {
            record.foreign = Some(Box::new(Foreign {
                winner: Wire::of(&winner),
                ladder: Box::new([]),
            }));
        }

        record
    })
}

fn resolve(runtime: &Runtime, layout: &Layout) -> Resolution {
    let before = runtime.tuning_stats();
    let resolution = with_call(runtime, layout, |call, mut selected| {
        let original = selected.configuration;
        let resolution =
            runtime.with_tracked_tuning_lookup(|| runtime.tuning().resolve(|| call, &mut selected));

        if resolution.winner.is_none() {
            assert_eq!(selected.configuration, original);
        }

        resolution
    });

    assert_eq!(
        runtime.tuning_stats(),
        before,
        "lookup changes neither counters nor retained records"
    );
    assert_eq!(resolution.follow, Follow::Nothing);
    assert!(resolution.slot.is_none());
    assert!(runtime.tuning().session.borrow().is_none());

    resolution
}

#[test]
fn tracked_lookup_reuses_a_measured_equal_winner_without_replay_or_sampling() {
    let runtime = runtime();
    let layout = Layout::from_shape(&[17], 4).unwrap();
    let missing = resolve(&runtime, &layout);
    assert!(missing.winner.is_none());
    assert_eq!(runtime.tuning_stats().records(), 0);
    assert_eq!(runtime.tuning().table.borrow().hardware(), None);

    let record = record(&runtime, &layout, RecordState::Measured);
    let expected = record.winner;
    runtime.tuning().bind_hardware(&runtime);
    runtime.tuning().store(record);

    for _ in 0..1024 {
        let found = resolve(&runtime, &layout);
        assert_eq!(found.selection, SelectionKind::Measured);
        assert_eq!(found.winner, Some(expected));
    }

    assert_eq!(runtime.tuning_stats().trial_runs(), 0);
    assert_eq!(runtime.tuning_stats().sessions(), 0);
}

#[test]
fn tracked_lookup_preserves_stale_imported_missing_layout_and_hardware_dispositions() {
    let runtime = runtime();
    let layout = Layout::from_shape(&[17], 4).unwrap();
    runtime.tuning().bind_hardware(&runtime);

    for state in [
        RecordState::Stale,
        RecordState::Imported,
        RecordState::Inconclusive,
        RecordState::Analytical,
    ] {
        runtime.tuning().store(record(&runtime, &layout, state));
        assert!(resolve(&runtime, &layout).winner.is_none(), "{state:?}");
    }

    runtime
        .tuning()
        .store(record(&runtime, &layout, RecordState::Measured));
    let changed = Layout::from_shape(&[1, 17], 4).unwrap();
    assert!(resolve(&runtime, &changed).winner.is_none());
    assert!(resolve(&runtime, &layout).winner.is_some());

    let hardware = runtime.cpu_hardware().fingerprint();
    let other = HardwareFingerprint::from_digest(hardware.digest() ^ 1);
    runtime.tuning().table.borrow_mut().bind(other);
    runtime
        .tuning()
        .store(record(&runtime, &layout, RecordState::Measured));
    assert!(resolve(&runtime, &layout).winner.is_none());
    assert_eq!(runtime.tuning_stats().records(), 1);
    assert_eq!(
        runtime.tuning().table.borrow().hardware(),
        Some(other),
        "lookup must not rebind the table"
    );
}

#[test]
fn tracked_lookup_scope_restores_nested_state_after_unwind() {
    let runtime = runtime();
    runtime.with_tracked_tuning_lookup(|| {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.with_tracked_tuning_lookup(|| panic!("aborted tracked request"));
        }));
        assert!(result.is_err());
        assert!(runtime.tuning().lookup_existing.get());
    });

    assert!(!runtime.tuning().lookup_existing.get());

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.with_tracked_tuning_lookup(|| panic!("aborted outer request"));
    }));
    assert!(result.is_err());
    assert!(!runtime.tuning().lookup_existing.get());
    assert!(!runtime.fork().tuning().lookup_existing.get());
}

#[test]
fn tracked_lookup_selects_the_recorded_schedule_and_preserves_seeded_gradients() {
    use crate::{BackwardOptions, Tensor};

    let runtime = runtime();
    let layout = Layout::from_shape(&[17], 4).unwrap();

    let record = with_call(&runtime, &layout, |call, selected| {
        let incumbent = Candidate::incumbent(selected.kernel_index, selected.configuration);
        let proposals = super::super::candidates::operation_proposals(&call, incumbent);
        let winner = proposals
            .candidates
            .into_iter()
            .find(|candidate| {
                candidate.kernel_index != incumbent.kernel_index
                    || candidate.configuration != incumbent.configuration
            })
            .expect("supported host offers an independent Add configuration");

        let case = OperationCase {
            call: &call,
            facts: KeyFacts::of(&call, AttributeKey::Unit),
            key: KeyCache::new(),
        };
        let subject: &dyn Subject = &case;
        let (fingerprint, key) = subject.owned().unwrap();
        let record = Record::new(fingerprint, key, winner);
        record.state.set(RecordState::Measured);
        record
    });

    let expected = record.winner;
    runtime.tuning().bind_hardware(&runtime);
    runtime.tuning().store(record);

    let found = resolve(&runtime, &layout);
    assert_eq!(found.winner, Some(expected));

    let before = runtime.tuning_stats();
    let seed: Vec<_> = (0..17).map(|index| (index as f32 - 8.0) / 8.0).collect();

    runtime.with_tracked_tuning_lookup(|| {
        runtime.enter(|| {
            let left = Tensor::from_slice(&seed)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = Tensor::from_slice(&[0.25f32; 17])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = left.add(&right).unwrap();
            assert_eq!(
                output.to_vec::<f32>().unwrap(),
                seed.iter().map(|value| value + 0.25).collect::<Vec<_>>()
            );
            output
                .backward_with(BackwardOptions::new().with_seed(Tensor::from_slice(&seed).unwrap()))
                .unwrap();
            assert_eq!(left.grad().unwrap().to_vec::<f32>().unwrap(), seed);
            assert_eq!(right.grad().unwrap().to_vec::<f32>().unwrap(), seed);
        })
    });

    assert_eq!(runtime.tuning_stats(), before);
}

#[test]
fn correctness_fixture_lookup_is_exact_analytical_bounded_and_absent_from_exports() {
    let runtime = runtime();
    let layout = Layout::from_shape(&[17], 4).unwrap();
    let export = runtime.export_tuning();
    let before = runtime.tuning_stats();

    let expected = runtime.with_tuning_fixture_capture(|| {
        with_call(&runtime, &layout, |call, mut selected| {
            let expected = Candidate::incumbent(selected.kernel_index, selected.configuration);
            let resolution = runtime.tuning().resolve(|| call, &mut selected);
            assert_eq!(resolution.selection, SelectionKind::Analytical);
            assert!(resolution.winner.is_none());
            assert_eq!(resolution.follow, Follow::Nothing);
            expected
        })
    });

    assert_eq!(runtime.tuning_stats(), before);
    assert_eq!(runtime.export_tuning(), export);
    assert_eq!(runtime.tuning_fixture_hits(), 0);
    let table = runtime.tuning().fixture_table.borrow();
    assert_eq!(table.entries(), 1);
    assert!(table.records().all(|record| {
        record.state.get() == RecordState::Analytical && record.evidence.samples == 0
    }));
    drop(table);

    let found = resolve(&runtime, &layout);
    assert_eq!(found.selection, SelectionKind::Analytical);
    assert_eq!(found.winner, Some(expected));
    assert_eq!(runtime.tuning_fixture_hits(), 1);
    assert!(
        resolve(&runtime, &Layout::from_shape(&[1, 17], 4).unwrap())
            .winner
            .is_none()
    );
    assert_eq!(runtime.tuning_fixture_hits(), 1);

    let hardware = runtime.cpu_hardware().fingerprint();
    runtime
        .tuning()
        .fixture_table
        .borrow_mut()
        .bind(HardwareFingerprint::from_digest(hardware.digest() ^ 1));
    assert!(resolve(&runtime, &layout).winner.is_none());
    assert_eq!(runtime.tuning_fixture_hits(), 1);
    assert_eq!(runtime.fork().tuning().fixture_table.borrow().entries(), 0);
    assert_eq!(runtime.export_tuning(), export);
}

#[test]
fn fixture_capture_restores_nested_state_after_unwind() {
    let runtime = runtime();

    runtime.with_tuning_fixture_capture(|| {
        assert!(runtime.tuning().fixture_capture.get());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                runtime.with_tuning_fixture_capture(|| panic!("aborted fixture setup"));
            }))
            .is_err()
        );
        assert!(runtime.tuning().fixture_capture.get());
    });

    assert!(!runtime.tuning().fixture_capture.get());
}
