//! Forward and forward+backward timing scopes of the workload recipe: intake, wire output,
//! matched retirement and fault sensitivity, without starting a timing block.
use super::super::{materialize, operands_from};
use crate::ml_workload::{Scope, WorkloadSpec, words_to_bytes};
use crate::worker::{CandidateRegistry, CaseRequest, TimingMutant, WorkerOutcome};

const SCOPES: [Scope; 2] = [Scope::Forward, Scope::ForwardBackward];

fn scoped(request: &CaseRequest, spec: &WorkloadSpec, scope: Scope) -> CaseRequest {
    CaseRequest::new(
        "literal-mlp-scope",
        ("graph_probe", "1.0.0"),
        (
            words_to_bytes(&spec.to_scoped_words(scope).unwrap()),
            request.fixture().to_vec(),
        ),
    )
    .with_timing(request.timing().unwrap())
}

#[test]
fn scoped_mlp_intake_accepts_the_same_inputs_as_the_complete_update() {
    let (request, spec) = super::super::literal_mlp_request();
    let ticket = request.timing().unwrap();
    for scope in SCOPES {
        let scoped = scoped(&request, &spec, scope);
        let fixture = super::super::literal_workload_fixture(&scoped, ticket).unwrap();
        assert_eq!(
            fixture,
            Some(crate::Fixture::decode(request.fixture()).unwrap())
        );
    }
}

#[test]
fn scoped_mlp_work_matches_the_candidate_recipe_and_retires_its_buffers() {
    let (request, spec) = super::super::literal_mlp_request();
    let registry = CandidateRegistry::seed().unwrap();
    let runtime = super::super::super::runtime_for(1).unwrap();
    for scope in SCOPES {
        let scoped = scoped(&request, &spec, scope);
        let ticket = scoped.timing().unwrap();
        let operands = operands_from(&registry, &scoped, ticket).unwrap();

        runtime.enter(|| {
            let tensors = materialize(&operands).unwrap();
            let initial = runtime.memory_stats().requested_live_bytes();
            let expected = crate::ml_workload::pack_scope(&spec, scope, &tensors).unwrap();
            assert_eq!(expected.len(), spec.scope_len(scope));

            let words = crate::contract::GraphWords::decode(scoped.attributes()).unwrap();
            for _ in 0..3 {
                let wire = crate::ml_workload::apply(&words, &tensors).unwrap();
                let bits = wire.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits);
                assert!(bits.eq(expected.iter().map(|value| value.to_bits())));
                drop(wire);
                assert_eq!(runtime.memory_stats().requested_live_bytes(), initial);
            }
            drop(tensors);
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        });
        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);

        let WorkerOutcome::Timed { facts, .. } =
            super::super::super::execute(&registry, &scoped).unwrap()
        else {
            panic!("timed scoped MLP")
        };
        assert_eq!(facts.output_bytes(), spec.scope_len(scope) as u64 * 4);
        assert!(facts.fence_observed() && !facts.work_skipped() && !facts.materialized_inside());
    }
}

#[test]
fn scoped_mlp_timing_receipts_reject_missing_work_fence_and_escapes() {
    let (request, spec) = super::super::literal_mlp_request();
    let registry = CandidateRegistry::seed().unwrap();
    for scope in SCOPES {
        let scoped = scoped(&request, &spec, scope);
        for mutant in [
            TimingMutant::SkipWork,
            TimingMutant::ReuseReady,
            TimingMutant::OmitFence,
            TimingMutant::MaterializeInsideTimer,
        ] {
            let ticket = scoped.timing().unwrap().with_mutant(mutant);
            let WorkerOutcome::Timed { facts, .. } =
                super::super::super::execute(&registry, &scoped.clone().with_timing(ticket))
                    .unwrap()
            else {
                panic!("timed scoped MLP")
            };

            let verdict = crate::benchmark::judge(crate::benchmark::Gate {
                skipped: facts.work_skipped(),
                reused_ready: facts.reused_ready(),
                fence_omitted: !facts.fence_observed(),
                materialized_inside: facts.materialized_inside(),
                ..crate::benchmark::Gate::clear()
            });

            assert!(
                !verdict.speed_eligible && !verdict.oracle_eligible,
                "{scope:?} {mutant:?}"
            );
        }
    }
}
