//! `bmm` and `linear` seed fixtures. Shapes follow validation companion §8.

use super::{PairBody, dispatch_case, pair_cases, spec};
use crate::contract::BmmValidation;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::seed_graphs::packed;
use crate::correctness::{CheckKind, FORWARD_VALUES, VJP_VALUES};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation, ViewRecipe,
};

pub(in crate::correctness) fn bmm_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = BmmValidation::contract();
    let path = "bmm_cpu_scalar";
    let mut cases = Vec::new();
    push_pair(
        &mut cases,
        contract,
        ("bmm", path, "rectangular"),
        (&[2, 3, 4], &[2, 4, 5], Some(30)),
    )?;

    push_tracked(&mut cases, contract, (path, "left_only"), (true, false))?;
    push_tracked(&mut cases, contract, (path, "right_only"), (false, true))?;
    push_error(
        &mut cases,
        contract,
        ("bmm", path, "unequal_batch"),
        (&[1, 2, 3], &[4, 3, 5]),
    )?;
    push_error(
        &mut cases,
        contract,
        ("bmm", path, "rank"),
        (&[2, 3], &[3, 4]),
    )?;

    push_pair(
        &mut cases,
        contract,
        ("bmm", path, "empty_batch"),
        (&[0, 2, 3], &[0, 3, 4], None),
    )?;
    push_pair(
        &mut cases,
        contract,
        ("bmm", path, "empty_k"),
        (&[2, 3, 0], &[2, 0, 4], Some(24)),
    )?;

    for (scenario, left, right) in [
        ("tile_below", &[1, 5, 7][..], &[1, 7, 15][..]),
        ("tile_exact", &[1, 6, 8][..], &[1, 8, 16][..]),
        ("tile_above", &[1, 7, 9][..], &[1, 9, 17][..]),
    ] {
        push_pair(
            &mut cases,
            contract,
            ("bmm", path, scenario),
            (left, right, None),
        )?;
    }

    cases.extend(strided_bmm(contract, path)?);
    cases.extend(shared_bmm(contract, path)?);
    let left = seq(24, 0.5);
    let right = seq(40, -0.25);
    cases.push(dispatch_case(
        contract,
        ("bmm", path),
        (
            fixture2((&[2, 3, 4], &left, true), (&[2, 4, 5], &right, true))?,
            Vec::new(),
        ),
    ));

    Ok(cases)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_pair(
    cases: &mut Vec<SeedCase>,
    contract: OperationContract,
    names: (&str, &str, &str),
    shapes: (&[usize], &[usize], Option<usize>),
) -> Result<(), ValidationError> {
    let (left_shape, right_shape, grad) = shapes;
    let left = seq(shape_numel(left_shape), 0.5);
    let right = seq(shape_numel(right_shape), -0.25);
    let seed = grad.map(|count| seq(count, 0.2));
    cases.extend(pair_cases(
        contract,
        names,
        PairBody {
            left: (left_shape, &left),
            right: (right_shape, &right),
            seed,
            expected_error: false,
        },
    )?);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_error(
    cases: &mut Vec<SeedCase>,
    contract: OperationContract,
    names: (&str, &str, &str),
    shapes: (&[usize], &[usize]),
) -> Result<(), ValidationError> {
    let (left_shape, right_shape) = shapes;
    let left = seq(shape_numel(left_shape), 1.0);
    let right = seq(shape_numel(right_shape), 1.0);
    cases.extend(pair_cases(
        contract,
        names,
        PairBody {
            left: (left_shape, &left),
            right: (right_shape, &right),
            seed: None,
            expected_error: true,
        },
    )?);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_tracked(
    cases: &mut Vec<SeedCase>,
    contract: OperationContract,
    names: (&str, &str),
    tracked: (bool, bool),
) -> Result<(), ValidationError> {
    let (path, scenario) = names;
    let left = seq(24, 0.5);
    let right = seq(40, -0.25);
    let seed = seq(30, 0.2);

    let fixture = fixture2(
        (&[2, 3, 4], &left, tracked.0),
        (&[2, 4, 5], &right, tracked.1),
    )?;
    cases.push(vjp_case(contract, ("bmm", path, scenario), &fixture, seed));

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_triple(
    cases: &mut Vec<SeedCase>,
    contract: OperationContract,
    names: (&str, &str),
    shapes: (&[usize], &[usize], &[usize]),
    tracked: (bool, bool, bool),
    error: bool,
) -> Result<(), ValidationError> {
    let (path, scenario) = names;
    let (input_shape, weight_shape, bias_shape) = shapes;
    let input = seq(shape_numel(input_shape), 0.5);
    let weight = seq(shape_numel(weight_shape), -0.25);

    let bias = if bias_shape.is_empty() {
        vec![0.75]
    } else {
        seq(shape_numel(bias_shape), 0.3)
    };
    let fixture = fixture3(
        ("input", input_shape, &input, tracked.0),
        ("weight", weight_shape, &weight, tracked.1),
        ("bias", bias_shape, &bias, tracked.2),
    )?;
    if error {
        cases.push(order_case(
            contract,
            ("linear", path, scenario),
            spec(
                &fixture,
                (Vec::new(), 0, None, true),
                (&[CheckKind::ExpectedError], EquivalenceKind::Direct),
            ),
        ));
        return Ok(());
    }

    cases.push(order_case(
        contract,
        ("linear", path, scenario),
        spec(
            &fixture,
            (Vec::new(), 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    ));

    let outputs = linear_outputs(input_shape, weight_shape);

    // The finite-difference check is part of the case identity, so it is named up front.
    let checks: &[CheckKind] = if scenario == "matrix_bias" {
        &[
            CheckKind::Vjp,
            CheckKind::GradientState,
            CheckKind::FiniteDifference,
        ]
    } else {
        VJP_VALUES
    };
    cases.push(order_case(
        contract,
        ("linear", path, scenario),
        spec(
            &fixture,
            (Vec::new(), 1, Some(seq(outputs, 0.2)), false),
            (checks, EquivalenceKind::Direct),
        ),
    ));

    Ok(())
}

fn strided_bmm(contract: OperationContract, path: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let values = seq(24, 0.5);
    let (base, _) = packed("left", (&[2, 3, 4], &values), (true, ViewRecipe::Identity))?;
    let viewed = transpose_tensor("left", "left", &[3, 2, 4], &[16, 48, 4]);
    let right = seq(24, -0.25);
    let (right_base, right_tensor) =
        packed("right", (&[3, 4, 2], &right), (true, ViewRecipe::Identity))?;
    let fixture = Fixture::new(vec![base, right_base], vec![viewed, right_tensor]);

    Ok(pair_orders(
        contract,
        ("bmm", path, "strided"),
        &fixture,
        seq(12, 0.2),
    ))
}

fn shared_bmm(contract: OperationContract, path: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let values = seq(18, 0.5);
    let (base, left) = packed(
        "shared",
        (&[2, 3, 3], &values),
        (true, ViewRecipe::Identity),
    )?;

    let right = FixtureTensor::new(
        "right",
        TensorLayout {
            shape: vec![2, 3, 3],
            byte_strides: vec![36, 12, 4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "shared".to_string(),
            leaf_id: Some("leaf-shared".to_string()),
            view_recipe: ViewRecipe::Identity,
        },
    );
    let fixture = Fixture::new(vec![base], vec![left, right]);

    Ok(pair_orders(
        contract,
        ("bmm", path, "shared"),
        &fixture,
        seq(18, 0.2),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pair_orders(
    contract: OperationContract,
    names: (&str, &str, &str),
    fixture: &Fixture,
    seed: Vec<f32>,
) -> Vec<SeedCase> {
    vec![
        order_case(
            contract,
            names,
            spec(
                fixture,
                (Vec::new(), 0, None, false),
                (FORWARD_VALUES, EquivalenceKind::Direct),
            ),
        ),
        vjp_case(contract, names, fixture, seed),
    ]
}

#[allow(clippy::too_many_arguments)]
fn vjp_case(
    contract: OperationContract,
    names: (&str, &str, &str),
    fixture: &Fixture,
    seed: Vec<f32>,
) -> SeedCase {
    order_case(
        contract,
        names,
        spec(
            fixture,
            (Vec::new(), 1, Some(seed), false),
            (VJP_VALUES, EquivalenceKind::Direct),
        ),
    )
}

pub(super) fn fixture2(
    left: (&[usize], &[f32], bool),
    right: (&[usize], &[f32], bool),
) -> Result<Fixture, ValidationError> {
    let (left_base, left_tensor) =
        packed("left", (left.0, left.1), (left.2, ViewRecipe::Identity))?;
    let (right_base, right_tensor) =
        packed("right", (right.0, right.1), (right.2, ViewRecipe::Identity))?;
    Ok(Fixture::new(
        vec![left_base, right_base],
        vec![left_tensor, right_tensor],
    ))
}

pub(super) fn fixture3(
    input: (&str, &[usize], &[f32], bool),
    weight: (&str, &[usize], &[f32], bool),
    bias: (&str, &[usize], &[f32], bool),
) -> Result<Fixture, ValidationError> {
    let (input_base, input_tensor) =
        packed(input.0, (input.1, input.2), (input.3, ViewRecipe::Identity))?;

    let (weight_base, weight_tensor) = packed(
        weight.0,
        (weight.1, weight.2),
        (weight.3, ViewRecipe::Identity),
    )?;

    let bias_shape = if bias.1.is_empty() {
        Vec::new()
    } else {
        bias.1.to_vec()
    };

    let bias_strides = if bias.1.is_empty() {
        Vec::new()
    } else {
        vec![4]
    };

    let (bias_base, mut bias_tensor) =
        packed(bias.0, (bias.1, bias.2), (bias.3, ViewRecipe::Identity))?;
    let _ = (bias_shape, bias_strides, &mut bias_tensor);

    Ok(Fixture::new(
        vec![input_base, weight_base, bias_base],
        vec![input_tensor, weight_tensor, bias_tensor],
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn transpose_tensor(
    id: &str,
    base: &str,
    shape: &[usize],
    strides: &[isize],
) -> FixtureTensor {
    FixtureTensor::new(
        id,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides.to_vec(),
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: base.to_string(),
            leaf_id: Some(format!("leaf-{base}")),
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    )
}

fn linear_outputs(input: &[usize], weight: &[usize]) -> usize {
    let prefix: usize = input[..input.len() - 1].iter().product();
    if weight.len() == 1 {
        prefix.max(usize::from(input.len() == 1))
    } else {
        prefix * weight[0]
    }
}

pub(super) fn seq(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| (index as f32 - (len as f32 / 3.0)) * scale)
        .collect()
}
