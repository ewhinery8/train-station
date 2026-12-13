//! Per-update batch geometry is distinct from repeated microbatch accumulation.

use super::super::{Group, Request, Scope, Workload, WorkloadSpec, pack_scope, words_to_bytes};
use crate::contract::GraphWords;
use crate::ml_workload::tests::inputs;

fn scheduled() -> WorkloadSpec {
    let mut spec = crate::ml_workload::tests::mlp_for_scopes(Vec::new());
    spec.steps = 4;
    let Workload::Mlp(mlp) = &mut spec.workload else {
        unreachable!()
    };
    mlp.update_batches = vec![4, 2, 4, 1];
    mlp.skip_zero_grad = false;
    spec
}

#[test]
fn update_batches_round_trip_without_reinterpreting_legacy_words() {
    let legacy = crate::ml_workload::tests::mlp_for_scopes(vec![2, 3]);
    let words = legacy.to_words().unwrap();
    assert_eq!(words[2], 1);
    assert_eq!(&words[11..13], &[2, 3]);
    assert_eq!(words.len(), 18);
    assert_eq!(
        Request::decode(&GraphWords::decode(&words_to_bytes(&words)).unwrap()).unwrap(),
        Request::Run(Box::new(legacy))
    );

    let spec = scheduled();
    for scope in [Scope::Update, Scope::Forward, Scope::ForwardBackward] {
        let words = spec.to_scoped_words(scope).unwrap();
        assert_eq!(words[2], 14);
        assert_eq!(&words[11..13], &[0, 0]);
        assert_eq!(&words[18..], &[4, 2, 4, 1]);
        let decoded =
            Request::decode(&GraphWords::decode(&words_to_bytes(&words)).unwrap()).unwrap();
        match decoded {
            Request::Run(decoded) => assert_eq!((*decoded, scope), (spec.clone(), Scope::Update)),
            Request::Scoped(decoded, actual) => {
                assert_eq!((*decoded, actual), (spec.clone(), scope))
            }
            Request::Ping => panic!("scheduled MLP is a run"),
        }
    }

    let specs = spec.input_specs();
    assert_eq!(specs.len(), 5 + 8);
    for (step, rows) in [4, 2, 4, 1].into_iter().enumerate() {
        assert_eq!(specs[5 + 2 * step].shape, [rows, 3]);
        assert_eq!(specs[6 + 2 * step].shape, [rows, 2]);
    }
}

#[test]
fn scheduled_scopes_publish_each_batch_and_advance_all_optimizer_clocks() {
    let spec = scheduled();
    let data = inputs(&spec);
    for scope in [Scope::Update, Scope::Forward, Scope::ForwardBackward] {
        let values = pack_scope(&spec, scope, &data).unwrap();
        assert_eq!(values.len(), spec.scope_len(scope));
        assert_eq!(values, pack_scope(&spec, scope, &data).unwrap());
        assert!(values.iter().all(|value| value.is_finite()));

        let mut offset = 0;
        for segment in spec
            .layout()
            .iter()
            .filter(|segment| scope.includes(segment.group))
        {
            let actual = &values[offset..offset + segment.len];
            if segment.group == Group::Output {
                assert_eq!(segment.len, [4, 2, 4, 1][segment.step] * 2);
            }
            if segment.group == Group::Count {
                assert_eq!(
                    actual,
                    &[if segment.name == "unused" {
                        0.0
                    } else {
                        segment.step as f32 + 1.0
                    }]
                );
            }
            offset += segment.len;
        }
    }
}

#[test]
fn scheduled_batches_reject_ambiguous_truncated_empty_and_wrong_update_count() {
    let spec = scheduled();
    let words = spec.to_words().unwrap();
    let mut extra = words.clone();
    extra.push(1);

    for invalid in [words[..words.len() - 1].to_vec(), extra] {
        assert!(Request::decode(&GraphWords::decode(&words_to_bytes(&invalid)).unwrap()).is_err());
    }

    for index in [11, 18] {
        let mut invalid = words.clone();
        invalid[index] = if index == 11 { 1 } else { 0 };
        assert!(Request::decode(&GraphWords::decode(&words_to_bytes(&invalid)).unwrap()).is_err());
    }

    let mut ambiguous = spec.clone();
    let Workload::Mlp(mlp) = &mut ambiguous.workload else {
        unreachable!()
    };
    mlp.batches = vec![2];
    assert!(ambiguous.to_words().is_err());
    let Workload::Mlp(mlp) = &mut ambiguous.workload else {
        unreachable!()
    };
    mlp.batches.clear();
    mlp.update_batches.pop();
    assert!(ambiguous.to_words().is_err());
}
