pub(super) mod construction_linspace;
pub(super) mod construction_normal;
pub(super) mod construction_randint_tests;
pub(super) mod construction_randperm_tests;
pub(super) mod construction_typed;
pub(super) mod construction_uniform;
#[cfg(feature = "libtorch-reference")]
pub(super) mod empty_extents_native;

use super::gradient_state::compare_state;
use crate::correctness::derivatives::encoded_f32;
use crate::correctness::{CheckStatus, ComparisonPolicy, compare_grads, f32_bytes};
use crate::worker::GradSlot;

use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture(values: &[f32], exponent: Option<f32>, tracked: bool) -> Fixture {
    let mut bases = Vec::new();
    let mut inputs = Vec::new();
    for (name, data) in std::iter::once(("input", values.to_vec()))
        .chain(exponent.map(|value| ("exponent", vec![value; values.len()])))
    {
        bases.push(StorageBase::new(name, vec![data.len()], f32_bytes(&data)));
        inputs.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape: vec![data.len()],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: tracked.then(|| format!("leaf-{name}")),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }
    Fixture::new(bases, inputs)
}

#[test]
fn numeric_failures_do_not_fail_gradient_presence_or_shape() {
    let fixture = fixture(&[1.0, 2.0], None, true);
    let left = [GradSlot::Defined(encoded_f32(vec![2], &[9.0, f32::NAN]))];
    let right = [GradSlot::Defined(encoded_f32(vec![2], &[1.0, 2.0]))];

    assert_eq!(
        compare_grads(&left, &right, ComparisonPolicy::F32_IEEE).status(),
        CheckStatus::Fail
    );
    assert_eq!(
        compare_state(&fixture, &left, &right).status(),
        CheckStatus::Pass
    );
    assert_eq!(
        compare_state(&fixture, &[GradSlot::Unused], &[GradSlot::Unused]).status(),
        CheckStatus::Pass
    );
}

#[test]
fn state_rejects_arity_unrequested_defined_unused_zero_and_storage_shape() {
    let tracked = fixture(&[1.0, 2.0], None, true);
    let untracked = fixture(&[1.0, 2.0], None, false);
    let zero = [GradSlot::Defined(encoded_f32(vec![2], &[0.0, 0.0]))];

    assert_eq!(
        compare_state(&tracked, &zero, &[]).status(),
        CheckStatus::Fail
    );
    assert_eq!(
        compare_state(&untracked, &zero, &zero).status(),
        CheckStatus::Fail
    );

    for (left, right) in [
        (&zero[..], &[GradSlot::Unused][..]),
        (&[GradSlot::Unused][..], &zero[..]),
    ] {
        assert_eq!(
            compare_state(&tracked, left, right).status(),
            CheckStatus::Fail
        );
    }

    let wrong_shape = [GradSlot::Defined(encoded_f32(vec![1, 2], &[0.0, 0.0]))];
    assert_eq!(
        compare_state(&tracked, &wrong_shape, &wrong_shape).status(),
        CheckStatus::Fail
    );

    let wrong_length = [GradSlot::Defined(encoded_f32(vec![2], &[0.0]))];
    assert_eq!(
        compare_state(&tracked, &wrong_length, &wrong_length).status(),
        CheckStatus::Fail
    );
}

#[test]
fn view_gradient_state_uses_storage_leaf_shape_instead_of_logical_view_shape() {
    let fixture = Fixture::new(
        vec![StorageBase::new(
            "input",
            vec![3],
            f32_bytes(&[1.0, 2.0, 3.0]),
        )],
        vec![FixtureTensor::new(
            "input",
            TensorLayout {
                shape: vec![2],
                byte_strides: vec![4],
                byte_offset: 4,
            },
            TensorIdentity {
                base_id: "input".to_string(),
                leaf_id: Some("leaf-input".to_string()),
                view_recipe: ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: 3,
                },
            },
        )],
    );
    fixture.encode().unwrap();

    let storage = [GradSlot::Defined(encoded_f32(vec![3], &[0.0, 1.0, 1.0]))];
    let logical = [GradSlot::Defined(encoded_f32(vec![2], &[1.0, 1.0]))];
    assert_eq!(
        compare_state(&fixture, &storage, &storage).status(),
        CheckStatus::Pass
    );
    assert_eq!(
        compare_state(&fixture, &logical, &logical).status(),
        CheckStatus::Fail
    );
}
