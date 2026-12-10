use crate::worker::{CaseRequest, TimingPattern, TimingScope, TimingTicket};
#[test]
fn snapshot_has_literal_values_exact_strides_and_leaf_identities() {
    for (operation, width, unit) in [
        ("add", 4, 1f32.to_le_bytes().to_vec()),
        ("add_f64", 8, 1f64.to_le_bytes().to_vec()),
        ("logical_and", 4, 1f32.to_le_bytes().to_vec()),
    ] {
        let request = CaseRequest::new("snapshot", (operation, "1.0.0"), (vec![], vec![]))
            .with_timing(
                TimingTicket::new(TimingScope::ForwardWarm, 1, 1)
                    .with_shape((2, [3, 3, 1]), (2, [3, 3, 1]))
                    .with_pattern(TimingPattern::Transposed)
                    .with_tracking(1),
            );

        let (fixture, seed) = super::super::fixture_snapshot(&request, false).unwrap();

        assert!(seed.is_none());
        assert_eq!(fixture.tensors().len(), 2);
        assert_eq!(fixture.bases()[0].bytes(), unit.repeat(9));
        assert_eq!(fixture.tensors()[0].shape(), [3, 3]);
        assert_eq!(fixture.tensors()[0].byte_strides(), [width, 3 * width]);
        assert!(fixture.tensors()[0].leaf_id().is_some());
        assert!(fixture.tensors()[1].leaf_id().is_none());
    }
}

#[test]
fn shared_stage_snapshot_preserves_literals_and_binds_typed_backward_seed() {
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let bases = [1.25f64, -2.5]
        .into_iter()
        .enumerate()
        .map(|(ordinal, value)| {
            StorageBase::typed(
                format!("literal-{ordinal}"),
                "f64",
                (vec![3], value.to_le_bytes().repeat(3)),
            )
        })
        .collect();
    let tensors = (0..2)
        .map(|ordinal| {
            let name = format!("literal-{ordinal}");
            FixtureTensor::new(
                &name,
                TensorLayout {
                    shape: vec![3],
                    byte_strides: vec![8],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: name.clone(),
                    leaf_id: None,
                    view_recipe: ViewRecipe::Identity,
                },
            )
        })
        .collect();

    let fixture = Fixture::new(bases, tensors);

    for scope in [TimingScope::ForwardWarm, TimingScope::ForwardBackward] {
        let backward = scope == TimingScope::ForwardBackward;
        let ticket = TimingTicket::new(scope, 1, 1)
            .with_shape((1, [3, 1, 1]), (1, [3, 1, 1]))
            .with_tracking(if backward { 3 } else { 0 });

        let request = CaseRequest::new(
            "literal-stage",
            ("mul", "1.0.0"),
            (vec![], fixture.encode().unwrap()),
        )
        .with_timing(ticket);

        let stage = super::stage_snapshot(&request).unwrap();
        assert_eq!(stage.inputs().bases(), fixture.bases());
        for tensor in stage.inputs().tensors() {
            assert_eq!(tensor.leaf_id().is_some(), backward);
        }

        if backward {
            let seed = stage.seed().unwrap();
            assert_eq!(seed.bases()[0].dtype(), "f64");
            assert_eq!(seed.bases()[0].bytes(), 1f64.to_le_bytes().repeat(3));
            assert_eq!(seed.tensors()[0].shape(), [3]);
        } else {
            assert!(stage.seed().is_none());
        }
    }
}
