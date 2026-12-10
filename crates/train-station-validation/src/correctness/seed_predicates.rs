//! Forward-only seed matrices for Bool comparisons and logical ops.

use train_station::ErrorKind;

use super::CheckKind;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_families::{
    WIDTH_SCENARIOS, dispatch_case, forward_case, negative_stride_gap, spec,
};
use crate::correctness::seed_graphs::{
    offset_bool_one, offset_bool_pair, offset_one, offset_pair, packed, packed_bool_one,
    packed_bool_pair, packed_i64_one, packed_one, packed_pair, transposed_view,
};
use crate::{Fixture, OperationContract, ValidationError, ViewRecipe};

/// Rows only `eq`, `ne`, `lt`, `le`, `gt`
/// and `ge` add, each forward over its own operands: rank-zero operands, a
/// zero-size broadcast on either side, a heap-rank broadcast, signed zeros and NaN, infinities and
/// extremes in both operand orders.
pub(super) const COMPARISON_EDGES: &[&str] = &[
    "rank0_both",
    "rank0_right",
    "zero_size",
    "zero_size_inner",
    "heap_rank",
    "signed_zero",
    "nan_both_orders",
    "infinity_extremes",
];

pub(super) fn compare_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = vec![
        forward_case(
            contract,
            (family, path, "contiguous"),
            packed_pair((&[2], &[1.0, -2.0]), (&[2], &[1.0, 3.0]))?,
        ),
        forward_case(
            contract,
            (family, path, "broadcast"),
            packed_pair((&[2, 1], &[1.0, -2.0]), (&[1, 3], &[0.5, 1.5, -1.0]))?,
        ),
        error_case(
            contract,
            (family, path, "invalid_broadcast"),
            packed_pair((&[2], &[1.0, 2.0]), (&[3], &[1.0, 2.0, 3.0]))?,
        ),
        compare_view(contract, (family, path))?,
        forward_case(
            contract,
            (family, path, "nan"),
            packed_pair((&[2], &[f32::NAN, 1.0]), (&[2], &[f32::NAN, 1.0]))?,
        ),
        negative_stride_gap(
            contract,
            (family, path),
            packed_pair((&[2], &[1.0, 2.0]), (&[2], &[0.5, 1.5]))?,
        ),
        dispatch_case(
            contract,
            (family, path),
            (
                packed_pair((&[2], &[1.0, -2.0]), (&[2], &[0.5, 3.0]))?,
                Vec::new(),
            ),
        ),
    ];

    for &(scenario, width) in WIDTH_SCENARIOS {
        let values: Vec<f32> = (0..width).map(|index| index as f32 * 0.25).collect();
        cases.push(forward_case(
            contract,
            (family, path, scenario),
            packed_pair((&[width], &values), (&[width], &values))?,
        ));
    }

    cases.push(forward_case(
        contract,
        (family, path, "offset"),
        offset_pair(16)?,
    ));

    if matches!(family, "eq" | "ne" | "lt" | "le" | "gt" | "ge") {
        cases.extend(comparison_edge_cases(contract, (family, path))?);
    }

    Ok(cases)
}

/// The [`COMPARISON_EDGES`] rows: operands that tie on some pairs and order on others, so a wrong
/// relation or a wrong operand mapping changes a Bool.
fn comparison_edge_cases(
    contract: OperationContract,
    (family, path): (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let heap_left: Vec<f32> = (0..32).map(|index| (index % 3) as f32).collect();
    let heap_right: Vec<f32> = (0..16).map(|index| (index % 2) as f32).collect();
    let rows: [(&str, Fixture); 8] = [
        ("rank0_both", packed_pair((&[], &[1.5]), (&[], &[1.5]))?),
        (
            "rank0_right",
            packed_pair((&[2, 3], &[1.0, 2.0, 3.0, 2.0, 1.0, 0.0]), (&[], &[2.0]))?,
        ),
        (
            "zero_size",
            packed_pair((&[0, 3], &[]), (&[1, 3], &[1.0, 2.0, 3.0]))?,
        ),
        (
            "zero_size_inner",
            packed_pair((&[2, 0], &[]), (&[2, 1], &[1.0, 2.0]))?,
        ),
        (
            "heap_rank",
            packed_pair(
                (&[2, 1, 2, 1, 2, 1, 2, 1, 2], &heap_left),
                (&[1, 2, 1, 2, 1, 2, 1, 2, 1], &heap_right),
            )?,
        ),
        (
            "signed_zero",
            packed_pair(
                (&[4], &[0.0, -0.0, 0.0, -0.0]),
                (&[4], &[-0.0, 0.0, 0.0, -0.0]),
            )?,
        ),
        (
            "nan_both_orders",
            packed_pair((&[2, 1], &[nan, 1.0]), (&[1, 3], &[nan, 1.0, 0.0]))?,
        ),
        (
            "infinity_extremes",
            packed_pair(
                (&[5], &[inf, -inf, inf, f32::MAX, f32::MIN_POSITIVE]),
                (&[5], &[inf, inf, f32::MAX, f32::MAX, f32::MIN_POSITIVE]),
            )?,
        ),
    ];

    Ok(rows
        .into_iter()
        .map(|(scenario, fixture)| forward_case(contract, (family, path, scenario), fixture))
        .collect())
}

pub(super) fn logical_binary_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = vec![
        forward_case(
            contract,
            (family, path, "contiguous"),
            packed_bool_pair((&[2], &[1, 0]), (&[2], &[1, 1]))?,
        ),
        forward_case(
            contract,
            (family, path, "broadcast"),
            packed_bool_pair((&[2, 1], &[1, 0]), (&[1, 3], &[1, 0, 1]))?,
        ),
        error_case(
            contract,
            (family, path, "invalid_broadcast"),
            packed_bool_pair((&[2], &[1, 0]), (&[3], &[1, 0, 1]))?,
        ),
        negative_stride_gap(
            contract,
            (family, path),
            packed_bool_pair((&[2], &[1, 0]), (&[2], &[0, 1]))?,
        ),
        dispatch_case(
            contract,
            (family, path),
            (
                packed_bool_pair((&[2], &[1, 0]), (&[2], &[1, 1]))?,
                Vec::new(),
            ),
        ),
    ];

    for &(scenario, width) in WIDTH_SCENARIOS {
        let values: Vec<u8> = (0..width).map(|index| (index % 2) as u8).collect();
        cases.push(forward_case(
            contract,
            (family, path, scenario),
            packed_bool_pair((&[width], &values), (&[width], &values))?,
        ));
    }

    cases.push(forward_case(
        contract,
        (family, path, "offset"),
        offset_bool_pair(16)?,
    ));

    Ok(cases)
}

pub(super) fn logical_not_family(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let family = "logical_not";
    let mut cases = vec![
        forward_case(
            contract,
            (family, path, "same_shape"),
            packed_bool_one("input", &[3], &[1, 0, 1])?,
        ),
        dispatch_case(
            contract,
            (family, path),
            (packed_bool_one("input", &[3], &[1, 0, 1])?, Vec::new()),
        ),
    ];

    for &(scenario, width) in WIDTH_SCENARIOS {
        let values: Vec<u8> = (0..width).map(|index| (index % 2) as u8).collect();
        cases.push(forward_case(
            contract,
            (family, path, scenario),
            packed_bool_one("input", &[width], &values)?,
        ));
    }

    cases.push(forward_case(
        contract,
        (family, path, "offset"),
        offset_bool_one(16)?,
    ));

    Ok(cases)
}

pub(super) fn classify_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut tail = vec![1.0f32; 17];
    tail[16] = f32::NAN;
    let mut cases = vec![
        forward_case(
            contract,
            (family, path, "contiguous"),
            packed_one("input", &[4], &[1.0, -2.0, 0.0, 4.0])?,
        ),
        forward_case(
            contract,
            (family, path, "empty"),
            packed_one("input", &[0], &[])?,
        ),
        forward_case(
            contract,
            (family, path, "signed_zero"),
            packed_one("input", &[2], &[0.0, -0.0])?,
        ),
        forward_case(
            contract,
            (family, path, "subnormal"),
            packed_one("input", &[2], &[1.0e-40, -1.0e-40])?,
        ),
        forward_case(
            contract,
            (family, path, "nan_inf"),
            packed_one(
                "input",
                &[4],
                &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
            )?,
        ),
        forward_case(
            contract,
            (family, path, "tail_nan"),
            packed_one("input", &[17], &tail)?,
        ),
        forward_case(
            contract,
            (family, path, "bool"),
            packed_bool_one("input", &[2], &[0, 1])?,
        ),
        forward_case(
            contract,
            (family, path, "i64"),
            packed_i64_one(&[0, -4, 42])?,
        ),
        dispatch_case(
            contract,
            (family, path),
            (
                packed_one("input", &[3], &[1.0, f32::NAN, 2.0])?,
                Vec::new(),
            ),
        ),
        forward_case(contract, (family, path, "offset"), offset_one(16)?),
    ];

    for &(scenario, width) in WIDTH_SCENARIOS {
        let values: Vec<f32> = (0..width).map(|index| index as f32 * 0.25 - 1.0).collect();
        cases.push(forward_case(
            contract,
            (family, path, scenario),
            packed_one("input", &[width], &values)?,
        ));
    }

    Ok(cases)
}

fn compare_view(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<SeedCase, ValidationError> {
    let (family, path) = names;
    let (left_storage, _) = packed(
        "base-l",
        (&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (true, ViewRecipe::Identity),
    )?;
    let (right_storage, _) = packed(
        "base-r",
        (&[2, 3], &[0.5, -1.0, 1.5, 2.0, -0.5, 1.0]),
        (true, ViewRecipe::Identity),
    )?;
    let fixture = Fixture::new(
        vec![left_storage, right_storage],
        vec![
            transposed_view("left", "base-l"),
            transposed_view("right", "base-r"),
        ],
    );
    Ok(order_case(
        contract,
        (family, path, "view"),
        spec(
            &fixture,
            (Vec::new(), 0, None, false),
            (
                &[
                    CheckKind::ForwardStructure,
                    CheckKind::ForwardValues,
                    CheckKind::Alias,
                ],
                EquivalenceKind::Direct,
            ),
        ),
    ))
}

fn error_case(
    contract: OperationContract,
    names: (&str, &str, &str),
    fixture: Fixture,
) -> SeedCase {
    let mut case = order_case(
        contract,
        names,
        spec(
            &fixture,
            (Vec::new(), 0, None, true),
            (&[CheckKind::ExpectedError], EquivalenceKind::Direct),
        ),
    );
    case.expected_error_kind = Some(ErrorKind::Shape);
    case
}
