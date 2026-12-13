//! Forward and forward+backward scopes of the MLP recipe on the native reference: each shorter
//! scope is a bitwise slice of the native complete update, and the candidate's scopes agree
//! with the native scopes. Tolerances are a sanity gate; the complete update keeps its budgets.
use train_station_validation::ml_workload::{Scope, Workload, WorkloadSpec, words_to_bytes};
use train_station_validation::worker::{IsolatedWorker, WorkerRole};

use super::data::Data;
use super::rows::{self, IGNORING_LABELS, SEEDS};
use super::{LIMITS, candidate_path, reference_path, spawn, values32};
use crate::common::selection_rows::{Case, Expect, Outcome};

const SCOPES: [Scope; 2] = [Scope::Forward, Scope::ForwardBackward];
const CANDIDATE_TOLERANCE: f32 = 1e-4;

fn spec() -> WorkloadSpec {
    let body = rows::mlp(train_station_examples::layers::Activation::Gelu, vec![2, 3]);
    rows::workload(Workload::Mlp(body))
}

fn scoped(
    worker: &mut IsolatedWorker,
    scope: Scope,
    (spec, data): (&WorkloadSpec, &Data),
) -> Vec<f32> {
    let case = Case {
        name: "mlp-scope",
        operation: "graph_probe",
        attributes: words_to_bytes(&spec.to_scoped_words(scope).unwrap()),
        inputs: data.inputs(),
        seed: None,
        expect: Expect::Values,
    };
    let length = spec.scope_len(scope);
    values32(
        crate::common::selection_rows::run(worker, &case, LIMITS),
        length,
    )
}

/// The first update of the complete recipe over update `step`'s data with the initial
/// parameters, cut to the groups `scope` packs.
fn update_slice(
    worker: &mut IsolatedWorker,
    scope: Scope,
    (spec, data, step): (&WorkloadSpec, &Data, usize),
) -> Vec<f32> {
    let parameters = data.shapes.len() - spec.steps * 4;
    let mut shapes = data.shapes[..parameters].to_vec();
    let mut values = data.values[..parameters].to_vec();
    for _ in 0..spec.steps {
        shapes.extend_from_slice(&data.shapes[parameters + step * 4..][..4]);
        values.extend_from_slice(&data.values[parameters + step * 4..][..4]);
    }
    let reference = Data { shapes, values };
    let update = scoped(worker, Scope::Update, (spec, &reference));
    let mut offset = 0;
    let mut slice = Vec::new();
    for segment in spec.layout().iter().filter(|segment| segment.step == 0) {
        if scope.includes(segment.group) {
            slice.extend_from_slice(&update[offset..offset + segment.len]);
        }
        offset += segment.len;
    }
    slice
}

#[test]
fn native_scopes_slice_the_native_update_and_the_candidate_agrees() {
    let spec = spec();
    let data = super::data::generate(&spec, SEEDS[0], IGNORING_LABELS);
    let mut reference = spawn(&reference_path(), WorkerRole::Reference, 1);
    let mut candidate = spawn(&candidate_path(), WorkerRole::Candidate, 1);
    for scope in SCOPES {
        let native = scoped(&mut reference, scope, (&spec, &data));
        let ours = scoped(&mut candidate, scope, (&spec, &data));
        let length = spec.scope_len(scope) / spec.steps;
        for step in 0..spec.steps {
            let range = step * length..(step + 1) * length;
            let expected = update_slice(&mut reference, scope, (&spec, &data, step));
            let bits = |values: &[f32]| {
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                bits(&native[range.clone()]),
                bits(&expected),
                "{scope:?} update {step}"
            );
        }
        for (index, (ours, native)) in ours.iter().zip(&native).enumerate() {
            let allowed = CANDIDATE_TOLERANCE * (1.0 + native.abs());
            assert!(
                (ours - native).abs() <= allowed,
                "{scope:?} value {index}: {ours} vs {native}"
            );
        }
    }
}

#[test]
fn native_scheduled_shorter_scopes_match_candidate_without_optimizer_updates() {
    let mut spec = spec();
    spec.steps = 4;
    let Workload::Mlp(mlp) = &mut spec.workload else {
        unreachable!()
    };
    mlp.batches.clear();
    mlp.update_batches = vec![5, 3, 5, 1];
    mlp.skip_zero_grad = false;
    let data = super::data::generate(&spec, SEEDS[0], IGNORING_LABELS);
    let mut reference = spawn(&reference_path(), WorkerRole::Reference, 1);
    let mut candidate = spawn(&candidate_path(), WorkerRole::Candidate, 1);
    for scope in SCOPES {
        let native = scoped(&mut reference, scope, (&spec, &data));
        let ours = scoped(&mut candidate, scope, (&spec, &data));
        assert_eq!(native.len(), spec.scope_len(scope));
        assert_eq!(ours.len(), native.len());
        for (index, (ours, native)) in ours.iter().zip(&native).enumerate() {
            assert!(
                (ours - native).abs() <= CANDIDATE_TOLERANCE * (1.0 + native.abs()),
                "scheduled {scope:?} value {index}: {ours} vs {native}"
            );
        }
    }
}

#[test]
fn native_shorter_scopes_refuse_other_workloads_and_both_scope_bits() {
    let mut reference = spawn(&reference_path(), WorkerRole::Reference, 1);
    let class = rows::workload(Workload::ClassLoss(rows::class(0.0, false)));
    let data = super::data::generate(&class, SEEDS[0], IGNORING_LABELS);
    let words = class.to_scoped_words(Scope::Forward).unwrap();
    let mut both = spec().to_words().unwrap();
    both[6] |= 4_194_304 | 8_388_608;
    let mlp = super::data::generate(&spec(), SEEDS[0], IGNORING_LABELS);
    for (attributes, data, reason) in [
        (words, data, "only the MLP workload"),
        (both, mlp, "one scope"),
    ] {
        let case = Case {
            name: "refused-scope",
            operation: "graph_probe",
            attributes: words_to_bytes(&attributes),
            inputs: data.inputs(),
            seed: None,
            expect: Expect::Values,
        };
        match crate::common::selection_rows::run(&mut reference, &case, LIMITS) {
            Outcome::Failed { message, .. } => assert!(message.contains(reason), "{message}"),
            Outcome::Done(_) => panic!("the shim accepted a refused scope"),
        }
    }
}
