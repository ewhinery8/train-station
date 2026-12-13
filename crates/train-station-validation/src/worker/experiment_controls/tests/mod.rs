use super::Control;
use crate::worker::{
    CandidateRegistry, CaseRequest, ForcePath, RunKind, TimingScope, TimingTicket, WorkerOutcome,
};

#[test]
fn controls_reject_renamed_versions_unknown_budgets_and_kernel_schedules() {
    for name in [
        "arm-shell-on",
        "arm-shell-off",
        "arm-memo-on",
        "arm-memo-off",
        "arm-spin-0",
        "arm-spin-64",
        "arm-spin-256",
        "arm-spin-1024",
        "arm-backward-indexed",
        "arm-backward-control",
        "arm-linear-flat",
        "arm-linear-control",
        "arm-conv-pack-run",
        "arm-conv-pack-control",
        "arm-tuning-existing",
        "arm-tuning-control",
        "arm-team-gate-8192",
        "arm-team-gate-16384",
        "arm-team-gate-32768",
        "arm-team-gate-65536",
        "arm-team-gate-control",
        "arm-cache-64",
        "arm-cache-256",
        "arm-cache-512",
        "arm-cache-control",
        "arm-ceiling-8",
        "arm-ceiling-16",
        "arm-ceiling-32",
        "arm-ceiling-control",
        "arm-placement-unpinned",
        "arm-placement-pinned",
        "arm-placement-control",
        "arm-destination-reuse",
        "arm-destination-control",
        "arm-epilogue-fused",
        "arm-epilogue-control",
        "arm-stream-store",
        "arm-stream-control",
        "arm-step-stages",
        "arm-step-control",
        "arm-native-pack",
        "arm-native-pack-control",
        "arm-cache-detect-cpuid",
        "arm-cache-detect-control",
    ] {
        assert!(
            Control::parse(Some(&ForcePath::new(name, "1.0.0")))
                .unwrap()
                .is_some()
        );
        assert!(
            Control::parse(Some(
                &ForcePath::new(name, "1.0.0").with_schedule("serial", 1)
            ))
            .is_err()
        );
    }

    assert!(Control::parse(Some(&ForcePath::new("arm-spin-65", "1.0.0"))).is_err());
    assert_eq!(
        Control::parse(Some(&ForcePath::new("add_cpu_scalar", "1.0.0"))).unwrap(),
        None
    );
}

#[test]
fn immutable_controls_complete_the_same_forward_and_seeded_backward_work() {
    let registry = CandidateRegistry::seed().unwrap();
    for scope in [
        TimingScope::ForwardCold,
        TimingScope::ForwardWarm,
        TimingScope::ForwardBackward,
        TimingScope::BackwardOnly,
        TimingScope::RetainedBackward,
    ] {
        let backward = matches!(
            scope,
            TimingScope::ForwardBackward
                | TimingScope::BackwardOnly
                | TimingScope::RetainedBackward
        );

        let (operation, shape) = if scope == TimingScope::RetainedBackward {
            ("mul", (1, [1025, 1, 1]))
        } else {
            ("add", (2, [2, 3, 1]))
        };

        let request = CaseRequest::new(
            "arm-control-consumer",
            (operation, "1.0.0"),
            (vec![], vec![]),
        )
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(
            TimingTicket::new(scope, 2, 1)
                .with_warmup(1)
                .with_shape(shape, shape)
                .with_tracking(if backward { 3 } else { 0 }),
        );
        let expected = publications(&registry, &request);

        for control in [
            "arm-shell-on",
            "arm-shell-off",
            "arm-memo-on",
            "arm-memo-off",
            "arm-spin-0",
            "arm-spin-64",
            "arm-spin-256",
            "arm-spin-1024",
            "arm-backward-indexed",
            "arm-backward-control",
            "arm-linear-flat",
            "arm-linear-control",
            "arm-conv-pack-run",
            "arm-conv-pack-control",
            "arm-tuning-existing",
            "arm-tuning-control",
            "arm-team-gate-8192",
            "arm-team-gate-control",
            "arm-cache-256",
            "arm-cache-control",
        ] {
            let forced = request.clone().with_force_path(control, "1.0.0");
            let frame = forced
                .encode(crate::worker::ProtocolLimits::DEFAULT)
                .unwrap();
            let (_, payload) = crate::worker::decode_frame(&frame).unwrap();
            let decoded =
                CaseRequest::decode(payload, crate::worker::ProtocolLimits::DEFAULT).unwrap();

            assert_eq!(decoded.force_path(), forced.force_path());
            assert_eq!(
                publications(&registry, &decoded),
                expected,
                "{control} {scope:?}"
            );
        }

        let unknown = request.with_force_path("arm-renamed-incumbent", "1.0.0");
        assert!(crate::worker::probe_candidate_timed(&registry, &unknown).is_err());
    }
}

#[test]
fn retained_identity_add_vjp_completes_without_claiming_a_kernel_dispatch() {
    use crate::worker::PublicationRole;

    let registry = CandidateRegistry::seed().unwrap();
    let ticket = TimingTicket::new(TimingScope::RetainedBackward, 2, 1)
        .with_warmup(1)
        .with_shape((2, [2, 3, 1]), (2, [2, 3, 1]))
        .with_tracking(3);

    for control in [
        "arm-memo-on",
        "arm-memo-off",
        "arm-backward-indexed",
        "arm-backward-control",
    ] {
        let request = CaseRequest::new("arm-identity-adjoint", ("add", "1.0.0"), (vec![], vec![]))
            .with_run_kind(RunKind::DispatchProof)
            .with_timing(ticket)
            .with_force_path(control, "1.0.0");
        let WorkerOutcome::Completed {
            facts,
            publications,
            paths,
        } = crate::worker::probe_candidate_timed(&registry, &request).unwrap()
        else {
            panic!("retained identity adjoint must complete");
        };

        facts.verify(ticket).unwrap();
        assert_eq!(facts.owner_calls(), &[2]);

        let gradients: Vec<_> = facts
            .slots()
            .iter()
            .filter(|slot| slot.role() == PublicationRole::InputGradient)
            .collect();
        assert_eq!(gradients.len(), 2);

        for slot in gradients {
            let payload = slot.payload().expect("requested gradient publication") as usize;
            assert_eq!(
                publications[payload].bytes(),
                1.0f32.to_le_bytes().repeat(6)
            );
        }

        assert!(
            paths.is_empty(),
            "same-shape Add VJP only detaches the seed; {control}"
        );
    }
}

#[test]
fn immutable_controls_complete_prepared_update_setup_observation_and_retirement() {
    use crate::worker::stages::{Stage, StageSet};
    use train_station::runtime::CpuThreading;

    let source = crate::developer::optimizer::frozen_adamw::request(1, 3).unwrap();
    let fixture = crate::Fixture::decode(source.fixture()).unwrap();
    let registry = CandidateRegistry::seed().unwrap();
    for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
        let ticket = TimingTicket::new(scope, 2, 1)
            .with_warmup(1)
            .with_tracking(0);

        let stages = StageSet::new(
            CpuThreading::CallerOnly,
            vec![Stage::new(
                source.attributes().to_vec(),
                fixture.clone(),
                None,
            )],
        );

        let request = CaseRequest::new(
            "arm-stateful-control",
            ("graph_probe", "1.0.0"),
            (
                source.attributes().to_vec(),
                stages
                    .encode(ticket, crate::worker::ProtocolLimits::DEFAULT)
                    .unwrap(),
            ),
        )
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);
        let expected = publications(&registry, &request);

        for control in [
            "arm-shell-on",
            "arm-shell-off",
            "arm-memo-on",
            "arm-memo-off",
            "arm-backward-indexed",
            "arm-backward-control",
            "arm-tuning-existing",
            "arm-tuning-control",
        ] {
            assert_eq!(
                publications(
                    &registry,
                    &request.clone().with_force_path(control, "1.0.0")
                ),
                expected,
                "{control} {scope:?}"
            );
        }

        assert!(
            crate::worker::probe_candidate_timed(
                &registry,
                &request.with_force_path("unbound-control", "1.0.0")
            )
            .is_err()
        );
    }
}

fn publications(
    registry: &CandidateRegistry,
    request: &CaseRequest,
) -> Vec<crate::worker::EncodedTensor> {
    let WorkerOutcome::Completed {
        facts,
        publications,
        paths,
    } = crate::worker::probe_candidate_timed(registry, request).unwrap()
    else {
        panic!("experiment must complete real work without a clock");
    };

    facts.verify(request.timing().unwrap()).unwrap();
    assert_eq!(facts.owner_calls(), &[2]);
    assert!(facts.output_bytes() > 0);

    if !crate::worker::timed::is_prepared_stateful(request) {
        assert!(
            !paths.is_empty(),
            "{} {:?} {:?}",
            request.operation_name(),
            request.timing(),
            request.force_path()
        );
    }

    publications
}

#[test]
fn experimental_ceiling_preserves_the_declared_budget_and_helper_permission() {
    use train_station::runtime::{AffinityPolicy, CpuExecutionOptions, CpuThreading};

    for budget in [0, 1, 4, 16, 32] {
        for ceiling in [8, 16, 32] {
            let options = CpuExecutionOptions::new()
                .with_max_workers(budget)
                .with_threading(CpuThreading::CallerOnly)
                .with_affinity(AffinityPolicy::Unpinned);
            let options = Control::Ceiling(Some(ceiling)).options(options);
            assert_eq!(options.max_workers(), Some(budget.min(ceiling)));
            assert_eq!(options.threading(), CpuThreading::CallerOnly);
            assert_eq!(options.affinity(), AffinityPolicy::Unpinned);
        }
    }

    let automatic = Control::Ceiling(Some(8)).options(CpuExecutionOptions::new());
    assert_eq!(automatic.max_workers(), Some(8));
    let control = Control::Ceiling(None).options(CpuExecutionOptions::new());
    assert_eq!(control.max_workers(), None);
}
