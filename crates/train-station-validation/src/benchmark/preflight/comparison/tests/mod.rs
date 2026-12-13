use super::{Comparator, work_item};
use crate::worker::{CandidateRegistry, RunKind, TimingScope};

#[test]
fn frozen_comparison_builds_timed_lifecycles_without_relabeling_proofs() {
    let registry = CandidateRegistry::seed().unwrap();
    for scope in [
        TimingScope::ForwardWarm,
        TimingScope::ForwardCold,
        TimingScope::ProcessCold,
    ] {
        let original = super::super::frozen::staged(
            (format!("compare-{scope:?}"), "add"),
            crate::worker::stages::Stage::new(
                vec![],
                super::super::frozen::values_fixture(&[vec![2], vec![2]], ("f32", 0), false),
                None,
            ),
            (
                train_station::runtime::CpuThreading::CallerOnly,
                crate::worker::TimingTicket::new(scope, 1, 1).with_tracking(0),
            ),
        )
        .unwrap();
        let item = work_item(&original, &registry, false).unwrap();
        assert_eq!(item.scope, scope);
        assert_eq!(item.exact.as_ref().unwrap().run_kind(), RunKind::Forward);
        assert_eq!(original.run_kind(), RunKind::DispatchProof);
        let request = crate::benchmark::timing::request(&item, (7, 3, 0));
        assert_eq!(request.timing().unwrap().iterations(), 7);
        assert_eq!(request.run_kind(), RunKind::Forward);

        let normalized = work_item(&original, &registry, true).unwrap();
        assert_eq!(normalized.shape_class(), "contiguous-same");
    }
    assert_ne!(
        Comparator::Native.engine_id(),
        Comparator::Python.engine_id()
    );
}

#[test]
fn generated_backward_admission_keeps_fixtures_unmaterialized() {
    use crate::worker::{CaseRequest, TimingTicket};

    let registry = CandidateRegistry::seed().unwrap();
    for scope in [
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let original = CaseRequest::new(
            "generated-admission",
            ("graph_probe", "1.0.0"),
            (super::super::frozen::words(&[6, 0]), vec![]),
        )
        .with_timing(
            TimingTicket::new(scope, 1, 1)
                .with_tracking(3)
                .with_shape((2, [3, 5, 1]), (2, [3, 5, 1])),
        );
        let item = work_item(&original, &registry, false).unwrap();
        let timed = crate::benchmark::timing::request(&item, (1, 0, 0));
        assert!(timed.fixture().is_empty());
        assert!(timed.seed().is_none());
        assert_eq!(timed.run_kind(), RunKind::Vjp);
        assert_eq!(timed.timing().unwrap().scope(), scope);
        let capsule = crate::worker::admission::Admission::for_request(&timed).unwrap();
        assert!(capsule.stages.is_empty());
        capsule
            .validate(&registry, crate::worker::WorkerRole::Candidate)
            .unwrap();
    }
}
