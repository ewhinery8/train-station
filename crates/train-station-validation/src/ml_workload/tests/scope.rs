//! Forward and forward+backward scopes: wire round trip and byte-exact slices of the update.
use train_station::Tensor;

use super::super::*;
use crate::ml_workload::tests::inputs;

fn mlp_spec(batches: Vec<usize>) -> WorkloadSpec {
    let mut spec = crate::ml_workload::tests::mlp_for_scopes(batches);
    let Workload::Mlp(mlp) = &mut spec.workload else {
        unreachable!()
    };
    mlp.skip_zero_grad = false;
    spec
}

/// The values of one update's record that `scope` packs, split out of an update-scope pack.
fn scope_slice(spec: &WorkloadSpec, scope: Scope, update: &[f32]) -> Vec<f32> {
    let mut offset = 0;
    let mut values = Vec::new();
    for segment in spec.layout().iter().filter(|segment| segment.step == 0) {
        if scope.includes(segment.group) {
            values.extend_from_slice(&update[offset..offset + segment.len]);
        }
        offset += segment.len;
    }

    values
}

#[test]
fn scope_words_round_trip_and_reject_both_scopes() {
    let spec = mlp_spec(vec![2, 3]);

    for scope in [Scope::Update, Scope::Forward, Scope::ForwardBackward] {
        let words =
            GraphWords::decode(&words_to_bytes(&spec.to_scoped_words(scope).unwrap())).unwrap();
        match Request::decode(&words).unwrap() {
            Request::Run(decoded) => assert_eq!((*decoded, Scope::Update), (spec.clone(), scope)),
            Request::Scoped(decoded, decoded_scope) => {
                assert_eq!((*decoded, decoded_scope), (spec.clone(), scope));
            }
            Request::Ping => panic!("a run request"),
        }
    }

    let mut words = spec.to_words().unwrap();
    words[6] |= 4_194_304 | 8_388_608;
    let both = GraphWords::decode(&words_to_bytes(&words)).unwrap();
    assert!(Request::decode(&both).is_err());
}

#[test]
fn shorter_scopes_pack_each_update_as_a_slice_of_the_update_record() {
    let spec = mlp_spec(vec![2, 3]);
    let data = inputs(&spec);
    let parameters = spec.input_specs().len() - spec.steps * 4;

    for scope in [Scope::Forward, Scope::ForwardBackward] {
        let scoped = pack_scope(&spec, scope, &data).unwrap();
        let length = spec.scope_len(scope) / spec.steps;
        assert_eq!(scoped.len(), spec.scope_len(scope));
        assert!(scoped.len() < spec.pack_len());

        // Parameters never change under a shorter scope, so update `k` equals the first update
        // of the complete recipe run on update `k`'s data.
        for step in 0..spec.steps {
            let mut reference: Vec<Tensor> = data[..parameters].to_vec();
            for _ in 0..spec.steps {
                reference.extend_from_slice(&data[parameters + step * 4..][..4]);
            }
            let update = pack(&spec, &reference).unwrap();
            let expected = scope_slice(&spec, scope, &update);
            let actual = &scoped[step * length..(step + 1) * length];
            let bits = |values: &[f32]| {
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(actual), bits(&expected), "{scope:?} update {step}");
        }
    }
}

#[test]
fn shorter_scopes_replay_bitwise() {
    let spec = mlp_spec(vec![2, 3]);
    let data = inputs(&spec);

    for scope in [Scope::Forward, Scope::ForwardBackward] {
        let first = pack_scope(&spec, scope, &data).unwrap();
        assert_eq!(first, pack_scope(&spec, scope, &data).unwrap());
        assert!(first.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn shorter_scopes_refuse_other_workloads_and_gradient_accumulation() {
    let class = crate::ml_workload::tests::class_loss_for_scopes();
    let mut accumulating = mlp_spec(vec![2]);
    let Workload::Mlp(mlp) = &mut accumulating.workload else {
        unreachable!()
    };
    mlp.skip_zero_grad = true;

    for scope in [Scope::Forward, Scope::ForwardBackward] {
        assert!(pack_scope(&class, scope, &inputs(&class)).is_err());
        let data = inputs(&accumulating);
        let refused = pack_scope(&accumulating, scope, &data).unwrap_err();
        assert!(refused.to_string().contains("accumulation"));
    }
}
