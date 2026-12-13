//! Seed cases for the select and unfold views; the joins and compact live in `join`.

use super::fixture_parts::words;
use super::spec;
use crate::contract::ValidationOperation;
use crate::contract::{SelectValidation, UnfoldValidation};
use crate::correctness::CheckKind;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed, packed_one};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ViewRecipe,
};

pub(in crate::correctness) fn select_cases() -> Result<Vec<SeedCase>, crate::ValidationError> {
    let fixture = packed_one("input", &[2, 2], &[1.0, 2.0, 3.0, 4.0])?;
    let mut cases = axis_cases(
        SelectValidation::contract(),
        ("select", "select_view", "negative_index"),
        (&fixture, &[1.0, 1.0], words(&[0, -1])),
    );
    cases.extend(crate::correctness::cases::tracked_views::cases("select"));

    Ok(cases)
}

pub(in crate::correctness) fn unfold_cases() -> Result<Vec<SeedCase>, crate::ValidationError> {
    let fixture = packed_one("input", &[5], &[0.0, 1.0, 2.0, 3.0, 4.0])?;
    let mut cases = axis_cases(
        UnfoldValidation::contract(),
        ("unfold", "unfold_view", "width_three"),
        (&fixture, &[1.0; 9], words(&[0, 3, 1])),
    );

    let offset = offset_line()?;
    let nonuniform = [1.0f32, 0.0, 2.0, 3.0, 4.0, 0.0, 5.0, 6.0, 7.0];
    cases.extend(axis_cases(
        UnfoldValidation::contract(),
        ("unfold", "unfold_view", "offset_nonuniform"),
        (&offset, &nonuniform, words(&[0, 3, 1])),
    ));

    let empty = packed_one("input", &[0], &[])?;
    cases.extend(axis_cases(
        UnfoldValidation::contract(),
        ("unfold", "unfold_view", "empty"),
        (&empty, &[], words(&[0, 0, 1])),
    ));

    cases.extend(crate::correctness::cases::tracked_views::cases("unfold"));

    Ok(cases)
}

pub(super) fn transposed_matrix(
    id: &str,
    values: [f32; 6],
) -> Result<(crate::StorageBase, FixtureTensor), ValidationError> {
    let stored = packed(id, (&[2, 3], &values), (false, ViewRecipe::Identity))?;
    let tensor = FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![3, 2],
            byte_strides: vec![4, 12],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: id.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    );

    Ok((stored.0, tensor))
}

pub(super) fn offset_line() -> Result<Fixture, ValidationError> {
    let values = [0.0f32, 10.0, 20.0, 30.0, 40.0, 50.0];
    let stored = packed("input", (&[6], &values), (false, ViewRecipe::Identity))?;

    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![5],
            byte_strides: vec![4],
            byte_offset: 4,
        },
        TensorIdentity {
            base_id: "input".to_string(),
            leaf_id: Some("leaf-input".to_string()),
            view_recipe: ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: 6,
            },
        },
    );

    Ok(Fixture::new(vec![stored.0], vec![tensor]))
}

pub(super) fn axis_cases(
    contract: OperationContract,
    names: (&str, &str, &str),
    body: (&crate::Fixture, &[f32], Vec<u8>),
) -> Vec<SeedCase> {
    let (family, path, scenario) = names;
    let (fixture, seed, attributes) = body;

    vec![
        order_case(
            contract,
            (family, path, scenario),
            spec(
                fixture,
                (attributes.clone(), 0, None, false),
                (FORWARD, EquivalenceKind::Direct),
            ),
        ),
        order_case(
            contract,
            (family, path, scenario),
            spec(
                fixture,
                (attributes, 1, Some(seed.to_vec()), false),
                (GRADED, EquivalenceKind::Direct),
            ),
        ),
    ]
}

pub(super) const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];

const GRADED: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];

pub(super) const OMIT: i64 = i64::MIN;

pub(super) fn spec_words(specs: &[[i64; 4]]) -> Vec<u8> {
    let mut values = vec![specs.len() as i64];
    for spec in specs {
        values.extend_from_slice(spec);
    }

    words(&values)
}
