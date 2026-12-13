//! Packed Identity fixtures and public-API view/alias graphs for seed cases.

use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError, ViewRecipe,
};

mod packed_bool;

pub(super) use self::packed_bool::{
    offset_bool_one, offset_bool_pair, packed_bool, packed_bool_one, packed_bool_pair,
};

pub(super) fn packed_pair(
    left: (&[usize], &[f32]),
    right: (&[usize], &[f32]),
) -> Result<Fixture, ValidationError> {
    packed_pair_tracking(left, right, (true, true))
}

pub(super) fn packed_pair_tracking(
    left: (&[usize], &[f32]),
    right: (&[usize], &[f32]),
    tracked: (bool, bool),
) -> Result<Fixture, ValidationError> {
    let left_t = packed("left", left, (tracked.0, ViewRecipe::Identity))?;
    let right_t = packed("right", right, (tracked.1, ViewRecipe::Identity))?;
    Ok(Fixture::new(
        vec![left_t.0, right_t.0],
        vec![left_t.1, right_t.1],
    ))
}

pub(super) fn packed_one(
    id: &str,
    shape: &[usize],
    values: &[f32],
) -> Result<Fixture, ValidationError> {
    let tensor = packed(id, (shape, values), (true, ViewRecipe::Identity))?;
    Ok(Fixture::new(vec![tensor.0], vec![tensor.1]))
}

pub(super) fn packed(
    id: &str,
    body: (&[usize], &[f32]),
    view: (bool, ViewRecipe),
) -> Result<(StorageBase, FixtureTensor), ValidationError> {
    let (shape, values) = body;
    let (leaf, view) = view;
    let numel: usize = shape.iter().product();

    if numel != values.len() {
        return Err(ValidationError::setup("fixture numel mismatch"));
    }

    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    let mut strides = vec![4isize; shape.len()];
    let mut acc = 4isize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= isize::try_from(shape[axis]).unwrap_or(0);
    }

    let base = StorageBase::new(id, shape.to_vec(), bytes);
    let tensor = FixtureTensor::new(
        id,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides,
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: id.to_string(),
            leaf_id: leaf.then(|| format!("leaf-{id}")),
            view_recipe: view,
        },
    );

    Ok((base, tensor))
}

pub(super) fn offset_pair(width: usize) -> Result<Fixture, ValidationError> {
    let storage = width + 1;
    let left_vals: Vec<f32> = (0..storage).map(|index| index as f32 * 0.25).collect();
    let right_vals: Vec<f32> = (0..storage).map(|index| index as f32 * -0.5).collect();
    offset_from_storage((&left_vals, &right_vals), 1)
}

pub(super) fn offset_one(width: usize) -> Result<Fixture, ValidationError> {
    let storage = width + 1;
    let values: Vec<f32> = (0..storage)
        .map(|index| (index as f32).mul_add(0.5, -1.0))
        .collect();
    let base = packed(
        "input",
        (&[storage], &values),
        (false, ViewRecipe::Identity),
    )?;
    let tensor = sliced_vector(("input", "input"), (1, storage));
    Ok(Fixture::new(vec![base.0], vec![tensor]))
}

fn offset_from_storage(values: (&[f32], &[f32]), start: usize) -> Result<Fixture, ValidationError> {
    let left_len = values.0.len();
    let right_len = values.1.len();
    let left = packed(
        "left",
        (&[left_len], values.0),
        (false, ViewRecipe::Identity),
    )?;
    let right = packed(
        "right",
        (&[right_len], values.1),
        (false, ViewRecipe::Identity),
    )?;
    Ok(Fixture::new(
        vec![left.0, right.0],
        vec![
            sliced_vector(("left", "left"), (start, left_len)),
            sliced_vector(("right", "right"), (start, right_len)),
        ],
    ))
}

pub(super) fn transposed_view(id: &str, base_id: &str) -> FixtureTensor {
    FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![3, 2],
            byte_strides: vec![4, 12],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: base_id.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    )
}

/// Dest Identity plus a public `slice` of a longer source (overlapping leaf graph).
pub(super) fn copy_alias_graph() -> Result<Fixture, ValidationError> {
    let dest = packed("dest", (&[2], &[1.0, -3.0]), (true, ViewRecipe::Identity))?;
    let source_base = packed(
        "source",
        (&[4], &[0.0, 4.0, 5.0, 9.0]),
        (false, ViewRecipe::Identity),
    )?;
    let source = sliced_vector(("source", "source"), (1, 3));
    Ok(Fixture::new(
        vec![dest.0, source_base.0],
        vec![dest.1, source],
    ))
}

/// Public `slice` dest of a longer packed base (overlapping leaf graph).
pub(super) fn fill_alias_graph() -> Result<Fixture, ValidationError> {
    let dest_base = packed(
        "dest",
        (&[4], &[1.0, -3.0, 8.0, 2.0]),
        (false, ViewRecipe::Identity),
    )?;
    let dest = sliced_vector(("dest", "dest"), (1, 3));
    Ok(Fixture::new(vec![dest_base.0], vec![dest]))
}

pub(super) fn sliced_vector(names: (&str, &str), span: (usize, usize)) -> FixtureTensor {
    let (id, base_id) = names;
    let (start, end) = span;
    FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![end - start],
            byte_strides: vec![4],
            byte_offset: start * 4,
        },
        TensorIdentity {
            base_id: base_id.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: ViewRecipe::Slice { dim: 0, start, end },
        },
    )
}

pub(super) fn packed_i64_one(values: &[i64]) -> Result<Fixture, ValidationError> {
    let shape = vec![values.len()];
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    let strides = vec![8isize];
    let base = StorageBase::typed("input", "i64", (shape.clone(), bytes));
    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape,
            byte_strides: strides,
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    );

    Ok(Fixture::new(vec![base], vec![tensor]))
}

/// Shared-leaf diamond: one packed base used as both addends (accumulation).
pub(super) fn diamond_pair(values: &[f32]) -> Result<Fixture, ValidationError> {
    let (base, left) = packed(
        "shared",
        (&[values.len()], values),
        (true, ViewRecipe::Identity),
    )?;
    let right = FixtureTensor::new(
        "right",
        TensorLayout {
            shape: left.shape().to_vec(),
            byte_strides: left.byte_strides().to_vec(),
            byte_offset: left.byte_offset(),
        },
        TensorIdentity {
            base_id: "shared".to_string(),
            leaf_id: Some("leaf-shared".to_string()),
            view_recipe: ViewRecipe::Identity,
        },
    );
    Ok(Fixture::new(vec![base], vec![left, right]))
}

/// `x[..n] / x[1..]`: one storage leaf, two overlapping slices. An interior element is a dividend
/// and a divisor at once, so its gradient sums two different partials (a pair of the whole leaf
/// would give `x / x`, whose gradient cancels to zero and has no ULP scale to score).
pub(super) fn shifted_quotient_pair(values: &[f32]) -> Result<Fixture, ValidationError> {
    let (base, _) = packed(
        "shared",
        (&[values.len()], values),
        (false, ViewRecipe::Identity),
    )?;

    let count = values.len() - 1;
    let slice = |id: &str, start: usize| {
        FixtureTensor::new(
            id,
            TensorLayout {
                shape: vec![count],
                byte_strides: vec![4],
                byte_offset: start * 4,
            },
            TensorIdentity {
                base_id: "shared".to_string(),
                leaf_id: Some("leaf-shared".to_string()),
                view_recipe: ViewRecipe::Slice {
                    dim: 0,
                    start,
                    end: start + count,
                },
            },
        )
    };

    Ok(Fixture::new(
        vec![base],
        vec![slice("left", 0), slice("right", 1)],
    ))
}

/// `x + x.t()`: one storage leaf, two views. The gradient is the storage tensor.
pub(super) fn transpose_add_pair() -> Result<Fixture, ValidationError> {
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let (base, left) = packed("shared", (&[2, 2], &values), (true, ViewRecipe::Identity))?;
    let right = FixtureTensor::new(
        "transposed",
        TensorLayout {
            shape: vec![2, 2],
            byte_strides: vec![4, 8],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "shared".to_string(),
            leaf_id: Some("leaf-shared".to_string()),
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    );
    Ok(Fixture::new(vec![base], vec![left, right]))
}

/// Detach alias of a graded leaf: forward values match, no gradient for the detach.
pub(super) fn detach_alias_pair() -> Result<Fixture, ValidationError> {
    let (base, left) = packed("left", (&[2], &[1.0, -2.0]), (true, ViewRecipe::Identity))?;
    let right = FixtureTensor::new(
        "right",
        TensorLayout {
            shape: vec![2],
            byte_strides: vec![4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "left".to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::DetachAlias,
        },
    );
    Ok(Fixture::new(vec![base], vec![left, right]))
}

/// Column slice of a packed `[3, 16]` base: inner span is contiguous, outer stride is not.
pub(super) fn column_slice_unary(id: &str) -> Result<Fixture, ValidationError> {
    column_slice_filled(id, |index| index as f32 + 0.25)
}

pub(super) fn column_slice_unit_interval(id: &str) -> Result<Fixture, ValidationError> {
    column_slice_filled(id, |index| (index % 7) as f32 * 0.1 - 0.3)
}

fn column_slice_filled(id: &str, fill: impl Fn(usize) -> f32) -> Result<Fixture, ValidationError> {
    let rows = 3usize;
    let columns = 16usize;
    let start = 1usize;
    let end = 9usize;

    let values: Vec<f32> = (0..rows * columns).map(fill).collect();
    let (base, _) = packed(
        id,
        (&[rows, columns], &values),
        (false, ViewRecipe::Identity),
    )?;
    let tensor = FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![rows, end - start],
            byte_strides: vec![(columns * 4) as isize, 4],
            byte_offset: start * 4,
        },
        TensorIdentity {
            base_id: id.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: ViewRecipe::Slice { dim: 1, start, end },
        },
    );

    Ok(Fixture::new(vec![base], vec![tensor]))
}

/// Second derivatives have both an independent analytic and a native obligation.
pub(super) fn higher_cases() -> Result<Vec<super::SeedCase>, ValidationError> {
    use super::{
        CheckKind, EquivalenceKind,
        cases::{OrderSpec, order_case},
    };
    use crate::{ValidationOperation, contract::GraphProbeValidation};

    let mut cases = Vec::new();
    let mut fixtures = Vec::new();

    for count in [0, 1, 7, 8, 9, 1025] {
        let values: Vec<_> = (0..count)
            .map(|index| (index % 7) as f32 * 0.125 - 0.25)
            .collect();
        let weights = vec![2.0f32; count];

        fixtures.push((
            0,
            format!("product-{count}"),
            packed_pair((&[count], &values), (&[count], &weights))?,
        ));
        fixtures.push((
            1,
            format!("output-save-{count}"),
            packed_one("x", &[count], &values)?,
        ));
    }
    fixtures.push((
        2,
        "broadcast".into(),
        packed_pair((&[], &[2.]), (&[2, 3], &[1.; 6]))?,
    ));
    fixtures.push((
        3,
        "overlap".into(),
        packed_one("x", &[5], &[1., 2., 3., 4., 5.])?,
    ));
    fixtures.push((
        4,
        "matmul".into(),
        packed_pair(
            (&[2, 3], &[1., 2., 3., 4., 5., 6.]),
            (&[3, 2], &[1., 2., 3., 4., 5., 6.]),
        )?,
    ));
    fixtures.push((
        5,
        "division".into(),
        packed_pair((&[3], &[1., 2., -3.]), (&[3], &[2., 4., 2.]))?,
    ));

    for (mode, name, fixture) in fixtures {
        cases.push(order_case(
            GraphProbeValidation::contract(),
            ("higher_order", "functional", &name),
            OrderSpec {
                fixture: &fixture,
                attributes: [15u32, mode, 2]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
                derivative_order: 2,
                // The recipe uses a unit scalar loss seed, then sums the first gradient.
                seed: Some(vec![1.0]),
                expected_error: false,
                checks: &[CheckKind::HigherOrder, CheckKind::AnalyticIdentity],
                equivalence: EquivalenceKind::Functional,
            },
        ));
    }

    Ok(cases)
}
