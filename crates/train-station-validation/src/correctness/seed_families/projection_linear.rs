//! Linear seed fixtures. Shared builders live in `projection`.

use super::dispatch_case;
use crate::contract::LinearValidation;
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_families::projection::{
    fixture2, pair_orders, push_error, push_pair, push_triple, seq, transpose_tensor,
};
use crate::correctness::seed_graphs::packed;
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation, ViewRecipe,
};

pub(in crate::correctness) fn linear_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = LinearValidation::contract();
    let path = "linear_cpu_scalar";
    let mut cases = Vec::new();
    push_pair(
        &mut cases,
        contract,
        ("linear", path, "matrix"),
        (&[2, 3, 4], &[5, 4], Some(30)),
    )?;

    push_triple(
        &mut cases,
        contract,
        (path, "matrix_bias"),
        (&[2, 3, 4], &[5, 4], &[5]),
        (true, true, true),
        false,
    )?;
    push_triple(
        &mut cases,
        contract,
        (path, "scalar_bias"),
        (&[2, 4], &[3, 4], &[]),
        (true, true, true),
        false,
    )?;

    push_pair(
        &mut cases,
        contract,
        ("linear", path, "vector_weight"),
        (&[2, 3, 4], &[4], Some(6)),
    )?;

    push_triple(
        &mut cases,
        contract,
        (path, "scalar_out"),
        (&[4], &[4], &[]),
        (true, true, true),
        false,
    )?;

    push_pair(
        &mut cases,
        contract,
        ("linear", path, "features"),
        (&[4], &[5, 4], Some(5)),
    )?;
    push_pair(
        &mut cases,
        contract,
        ("linear", path, "empty_batch"),
        (&[0, 4], &[3, 4], None),
    )?;

    push_triple(
        &mut cases,
        contract,
        (path, "empty_k"),
        (&[2, 0], &[3, 0], &[3]),
        (true, true, true),
        false,
    )?;

    push_error(
        &mut cases,
        contract,
        ("linear", path, "batched_weight"),
        (&[2, 3], &[2, 4, 3]),
    )?;

    push_triple(
        &mut cases,
        contract,
        (path, "bad_bias"),
        (&[2, 3], &[4, 3], &[2]),
        (false, false, false),
        true,
    )?;

    for (scenario, rows, k, cols) in [
        ("tile_below", 5, 7, 15),
        ("tile_exact", 6, 8, 16),
        ("tile_above", 7, 9, 17),
    ] {
        let left_shape = [rows, k];
        let right_shape = [cols, k];
        push_pair(
            &mut cases,
            contract,
            ("linear", path, scenario),
            (&left_shape, &right_shape, None),
        )?;
    }

    for (scenario, track) in [
        ("input_only", (true, false, false)),
        ("weight_only", (false, true, false)),
        ("bias_only", (false, false, true)),
    ] {
        push_triple(
            &mut cases,
            contract,
            (path, scenario),
            (&[2, 3, 4], &[5, 4], &[5]),
            track,
            false,
        )?;
    }

    cases.extend(strided_weight(contract, path)?);
    cases.extend(strided_input(contract, path)?);
    cases.extend(shared_linear(contract, path)?);
    let input = seq(8, 0.5);
    let weight = seq(12, -0.25);
    cases.push(dispatch_case(
        contract,
        ("linear", path),
        (
            fixture2((&[2, 4], &input, true), (&[3, 4], &weight, true))?,
            Vec::new(),
        ),
    ));

    Ok(cases)
}

fn strided_weight(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let input = seq(8, 0.5);
    let stored = seq(12, -0.25);

    let (input_base, input_tensor) =
        packed("input", (&[2, 4], &input), (true, ViewRecipe::Identity))?;
    let (weight_base, _) = packed("weight", (&[4, 3], &stored), (true, ViewRecipe::Identity))?;
    let weight = transpose_tensor("weight", "weight", &[3, 4], &[4, 12]);
    let fixture = Fixture::new(vec![input_base, weight_base], vec![input_tensor, weight]);

    Ok(pair_orders(
        contract,
        ("linear", path, "strided_weight"),
        &fixture,
        seq(6, 0.2),
    ))
}

fn strided_input(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let stored = seq(24, 0.5);
    let (base, _) = packed("input", (&[2, 3, 4], &stored), (true, ViewRecipe::Identity))?;
    let input = transpose_tensor("input", "input", &[3, 2, 4], &[16, 48, 4]);
    let weight = seq(8, -0.25);
    let (weight_base, weight_tensor) =
        packed("weight", (&[2, 4], &weight), (true, ViewRecipe::Identity))?;
    let fixture = Fixture::new(vec![base, weight_base], vec![input, weight_tensor]);

    Ok(pair_orders(
        contract,
        ("linear", path, "strided_input"),
        &fixture,
        seq(12, 0.2),
    ))
}

fn shared_linear(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let values = seq(3, 0.5);
    let (base, left) = packed("shared", (&[3], &values), (true, ViewRecipe::Identity))?;

    let right = FixtureTensor::new(
        "weight",
        TensorLayout {
            shape: vec![3],
            byte_strides: vec![4],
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
        ("linear", path, "shared"),
        &fixture,
        vec![1.0],
    ))
}
