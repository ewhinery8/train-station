//! Focused dim-reduction seeds. Expectations come from the F64 oracle, not the kernel.

mod lanes;
mod typed;

pub(in crate::correctness) use lanes::SCENARIOS as REDUCTION_LANE_SCENARIOS;
pub(in crate::correctness) use typed::{
    cases as extrema_typed_cases, ledger_rows as extrema_typed_ledger_rows,
};

use train_station::ReduceOptions;

use super::spec;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::order_case;
use crate::correctness::seed_graphs::{column_slice_unary, packed_bool_one, packed_one};
use crate::correctness::{CheckKind, FORWARD_VALUES};
use crate::{Fixture, OperationContract, ValidationError};

const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
const VJP: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];
const VJP_FD: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::FiniteDifference,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];

pub(in crate::correctness) fn reduction_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<crate::correctness::cases::SeedCase>, ValidationError> {
    let axis = attrs(&[-1], false);
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let fixture = packed_one("input", &[2, 3], &values)?;
    let mut cases = vec![
        row(
            contract,
            (family, path, "axis"),
            pack(&fixture, &axis, (0, None, false, FORWARD)),
        ),
        row(
            contract,
            (family, path, "axis"),
            pack(
                &fixture,
                &axis,
                (
                    1,
                    Some(vec![0.5, -1.0]),
                    false,
                    if family == "min" || family == "max" {
                        VJP
                    } else {
                        VJP_FD
                    },
                ),
            ),
        ),
    ];
    let kept = attrs(&[-1], true);
    cases.push(row(
        contract,
        (family, path, "keepdim"),
        pack(&fixture, &kept, (0, None, false, FORWARD)),
    ));

    let empty = packed_one("input", &[0, 3], &[])?;
    let empty_attr = attrs(&[0], false);
    if family == "min" || family == "max" {
        let mut failed = row(
            contract,
            (family, path, "empty_domain"),
            pack(
                &empty,
                &empty_attr,
                (0, None, true, &[CheckKind::ExpectedError]),
            ),
        );
        failed.expected_error_kind = Some(train_station::ErrorKind::Execution);
        cases.push(failed);
    } else if family == "mean" {
        cases.push(row(
            contract,
            (family, path, "empty_domain"),
            pack(&empty, &empty_attr, (0, None, false, FORWARD_VALUES)),
        ));
    } else {
        cases.push(row(
            contract,
            (family, path, "empty_domain"),
            pack(&empty, &empty_attr, (0, None, false, FORWARD)),
        ));
    }

    let zero_out = packed_one("input", &[2, 0], &[])?;
    cases.push(row(
        contract,
        (family, path, "zero_output"),
        pack(&zero_out, &empty_attr, (0, None, false, FORWARD_VALUES)),
    ));

    let strided = column_slice_unary("input")?;
    cases.push(row(
        contract,
        (family, path, "strided"),
        pack(&strided, &axis, (0, None, false, FORWARD)),
    ));

    let large_values: Vec<f32> = if family == "product" {
        vec![1.0; 4 * 256]
    } else {
        (0..4 * 256)
            .map(|index| ((index % 5) as f32) - 2.0)
            .collect()
    };
    let large = packed_one("input", &[4, 256], &large_values)?;
    cases.push(row(
        contract,
        (family, path, "large"),
        pack(&large, &axis, (0, None, false, FORWARD)),
    ));

    if family == "product" {
        let one_zero = packed_one("input", &[4], &[2.0, 0.0, 3.0, 4.0])?;
        let all = attrs(&[], false);
        cases.push(row(
            contract,
            (family, path, "one_zero"),
            pack(&one_zero, &all, (1, Some(vec![1.0]), false, VJP)),
        ));

        let many = packed_one("input", &[4], &[0.0, 2.0, 0.0, 4.0])?;
        cases.push(row(
            contract,
            (family, path, "many_zeros"),
            pack(&many, &all, (1, Some(vec![1.0]), false, VJP)),
        ));
    }

    if matches!(family, "min" | "max") {
        cases.extend(lanes::cases(contract, family, path)?);
        cases.extend(lanes::gradient_cases(contract, family, path)?);
    }

    if family == "product" {
        cases.extend(super::mapped_reduce::cases(contract, family, path)?);
    }

    for (name, shape, dims, seed) in [
        (
            "n10_heap_rank",
            vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
            vec![0, 4, -1],
            vec![-0.5, 1.5, 0.0, -1.0],
        ),
        (
            "n10_large_empty",
            vec![1 << 30, 1 << 30, 0],
            vec![0, 1],
            vec![],
        ),
    ] {
        let count = shape.iter().product();
        let values = if family == "product" {
            vec![1.0; count]
        } else {
            (0..count)
                .map(|index| (index % 7) as f32 * 0.25 - 0.75)
                .collect()
        };
        let fixture = packed_one("input", &shape, &values)?;
        let attributes = attrs(&dims, true);
        for order in [0, 1] {
            cases.push(row(
                contract,
                (family, path, name),
                pack(
                    &fixture,
                    &attributes,
                    (
                        order,
                        (order == 1).then(|| seed.clone()),
                        false,
                        if order == 0 { FORWARD } else { VJP },
                    ),
                ),
            ));
        }
    }

    Ok(cases)
}

pub(in crate::correctness) fn index_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<crate::correctness::cases::SeedCase>, ValidationError> {
    let axis = attrs(&[-1], false);
    let values = [1.0f32, 4.0, 4.0, 2.0];
    let fixture = packed_one("input", &[4], &values)?;
    let mut cases = vec![row(
        contract,
        (family, path, "axis"),
        pack(&fixture, &axis, (0, None, false, FORWARD)),
    )];
    let kept = attrs(&[-1], true);
    let grid = packed_one("input", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    cases.push(row(
        contract,
        (family, path, "keepdim"),
        pack(&grid, &kept, (0, None, false, FORWARD)),
    ));

    let empty = packed_one("input", &[0, 3], &[])?;
    let empty_attr = attrs(&[0], false);
    let mut failed = row(
        contract,
        (family, path, "empty_domain"),
        pack(
            &empty,
            &empty_attr,
            (0, None, true, &[CheckKind::ExpectedError]),
        ),
    );
    failed.expected_error_kind = Some(train_station::ErrorKind::Execution);
    cases.push(failed);
    let zero_out = packed_one("input", &[2, 0], &[])?;
    cases.push(row(
        contract,
        (family, path, "zero_output"),
        pack(&zero_out, &empty_attr, (0, None, false, FORWARD_VALUES)),
    ));

    let strided = column_slice_unary("input")?;
    cases.push(row(
        contract,
        (family, path, "strided"),
        pack(&strided, &axis, (0, None, false, FORWARD)),
    ));

    let large_values: Vec<f32> = (0..4 * 256)
        .map(|index| ((index % 5) as f32) - 2.0)
        .collect();
    let large = packed_one("input", &[4, 256], &large_values)?;
    cases.push(row(
        contract,
        (family, path, "large"),
        pack(&large, &axis, (0, None, false, FORWARD)),
    ));

    let mut tie_values = vec![1.0f32; 131_072];
    tie_values[7] = 0.0;
    tie_values[100_000] = 0.0;
    let tie = packed_one("input", &[131_072], &tie_values)?;
    let tie_axis = attrs(&[0], false);
    cases.push(row(
        contract,
        (family, path, "tie"),
        pack(&tie, &tie_axis, (0, None, false, FORWARD)),
    ));

    let nans = packed_one("input", &[3], &[1.0, f32::NAN, 0.0])?;
    cases.push(row(
        contract,
        (family, path, "nan"),
        pack(&nans, &tie_axis, (0, None, false, FORWARD)),
    ));

    let zeros = packed_one("input", &[2], &[-0.0, 0.0])?;
    cases.push(row(
        contract,
        (family, path, "signed_zero"),
        pack(&zeros, &tie_axis, (0, None, false, FORWARD)),
    ));

    cases.extend(lanes::cases(contract, family, path)?);

    Ok(cases)
}

pub(in crate::correctness) fn mask_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<crate::correctness::cases::SeedCase>, ValidationError> {
    let axis = attrs(&[-1], false);
    let values = [0.0f32, -0.0, 1.0, f32::NAN];
    let fixture = packed_one("input", &[4], &values)?;
    let mut cases = vec![row(
        contract,
        (family, path, "truth"),
        pack(&fixture, &axis, (0, None, false, FORWARD)),
    )];
    let grid = packed_one("input", &[2, 3], &[0.0, 1.0, 0.0, 1.0, 1.0, 0.0])?;
    let kept = attrs(&[-1], true);
    cases.push(row(
        contract,
        (family, path, "keepdim"),
        pack(&grid, &kept, (0, None, false, FORWARD)),
    ));

    let empty = packed_one("input", &[0, 3], &[])?;
    let empty_attr = attrs(&[0], false);
    cases.push(row(
        contract,
        (family, path, "empty_identity"),
        pack(&empty, &empty_attr, (0, None, false, FORWARD)),
    ));

    let zero_out = packed_one("input", &[2, 0], &[])?;
    cases.push(row(
        contract,
        (family, path, "zero_output"),
        pack(&zero_out, &empty_attr, (0, None, false, FORWARD_VALUES)),
    ));

    let strided = column_slice_unary("input")?;
    cases.push(row(
        contract,
        (family, path, "strided"),
        pack(&strided, &axis, (0, None, false, FORWARD)),
    ));

    let large_values: Vec<f32> = (0..4 * 256)
        .map(|index| if index % 17 == 0 { 0.0 } else { 1.0 })
        .collect();
    let large = packed_one("input", &[4, 256], &large_values)?;
    cases.push(row(
        contract,
        (family, path, "large"),
        pack(&large, &axis, (0, None, false, FORWARD)),
    ));

    let scalar = attrs(&[], false);
    let whole = packed_one("input", &[2, 3], &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0])?;
    cases.push(row(
        contract,
        (family, path, "scalar"),
        pack(&whole, &scalar, (0, None, false, FORWARD)),
    ));

    let kept_all = attrs(&[], true);
    cases.push(row(
        contract,
        (family, path, "keepdim_all"),
        pack(&whole, &kept_all, (0, None, false, FORWARD)),
    ));

    let flags = packed_bool_one("input", &[4], &[0, 1, 0, 1])?;
    cases.push(row(
        contract,
        (family, path, "bool_row"),
        pack(&flags, &axis, (0, None, false, FORWARD)),
    ));

    cases.extend(lanes::cases(contract, family, path)?);

    Ok(cases)
}

fn pack<'a>(
    fixture: &'a Fixture,
    attributes: &'a [u8],
    body: (u32, Option<Vec<f32>>, bool, &'static [CheckKind]),
) -> RowRest<'a> {
    let (order, seed, expected_error, checks) = body;
    RowRest {
        fixture,
        attributes,
        order,
        seed,
        expected_error,
        checks,
    }
}

fn attrs(dims: &[isize], keepdim: bool) -> Vec<u8> {
    ReduceOptions::new(dims.to_vec(), keepdim).encode()
}

struct RowRest<'a> {
    fixture: &'a Fixture,
    attributes: &'a [u8],
    order: u32,
    seed: Option<Vec<f32>>,
    expected_error: bool,
    checks: &'static [CheckKind],
}

fn row(
    contract: OperationContract,
    names: (&str, &str, &str),
    rest: RowRest<'_>,
) -> crate::correctness::cases::SeedCase {
    let (family, path, scenario) = names;

    let RowRest {
        fixture,
        attributes,
        order,
        seed,
        expected_error,
        checks,
    } = rest;

    let mut case = order_case(
        contract,
        (family, path, scenario),
        spec(
            fixture,
            (attributes.to_vec(), order, seed, expected_error),
            (checks, EquivalenceKind::Direct),
        ),
    );
    if expected_error {
        case.expected_error_kind = Some(train_station::ErrorKind::Shape);
    }

    case
}
