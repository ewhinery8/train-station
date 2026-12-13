//! Seed cases for the in-place `copy` and `fill` families, and the case builders the other seed
//! families share.

use super::{PairBody, spec};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, family_dtype, order_case};
use crate::correctness::seed_graphs::{
    column_slice_unary, column_slice_unit_interval, copy_alias_graph, fill_alias_graph, packed,
    packed_pair, transposed_view,
};
use crate::correctness::{
    CheckKind, FORWARD_VALUES, LedgerRow, ObligationKind, ReferenceNote, VJP_VALUES,
};
use crate::{Fixture, OperationContract, ValidationError, ViewRecipe};

pub(in crate::correctness) fn mutation_family(
    contract: OperationContract,
    names: (&str, &str),
    attributes: Option<Vec<u8>>,
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let dest = packed("dest", (&[2], &[1.0, -3.0]), (true, ViewRecipe::Identity))?;
    let mut bases = vec![dest.0];
    let mut tensors = vec![dest.1];
    if family == "copy" {
        let source = packed("source", (&[2], &[4.0, 5.0]), (true, ViewRecipe::Identity))?;
        bases.push(source.0);
        tensors.push(source.1);
    }

    let fixture = Fixture::new(bases, tensors);
    let attrs = attributes.clone().unwrap_or_default();

    let alias = if family == "copy" {
        copy_alias_graph()?
    } else {
        fill_alias_graph()?
    };
    let mut cases = vec![
        order_case(
            contract,
            (family, path, "functional_rebind"),
            spec(
                &fixture,
                (attrs.clone(), 0, None, false),
                (FORWARD_VALUES, EquivalenceKind::Functional),
            ),
        ),
        order_case(
            contract,
            (family, path, "functional_rebind"),
            spec(
                &fixture,
                (attrs.clone(), 1, Some(vec![0.5, -1.25]), false),
                (VJP_VALUES, EquivalenceKind::Functional),
            ),
        ),
        order_case(
            contract,
            (family, path, "alias"),
            spec(
                &alias,
                (attrs.clone(), 0, None, false),
                (
                    &[
                        CheckKind::ForwardStructure,
                        CheckKind::ForwardValues,
                        CheckKind::Alias,
                    ],
                    EquivalenceKind::Functional,
                ),
            ),
        ),
        dispatch_case(contract, (family, path), (fixture, attrs)),
    ];
    if family == "copy" {
        cases.extend(super::copy::packed_copy_cases(contract, names)?);
    }

    Ok(cases)
}

pub(in crate::correctness) fn inner_slice_unary(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let fixture = unary_slice(family)?;
    let mut cases = vec![forward_case(
        contract,
        (family, path, "inner_slice"),
        fixture,
    )];
    if family != "sum" {
        let fixture = unary_slice(family)?;
        let seed: Vec<f32> = (0..24).map(|index| (index as f32 + 1.0) * 0.25).collect();
        cases.push(order_case(
            contract,
            (family, path, "inner_slice"),
            spec(
                &fixture,
                (Vec::new(), 1, Some(seed), false),
                (VJP_VALUES, EquivalenceKind::Direct),
            ),
        ));
    }

    Ok(cases)
}

fn unary_slice(family: &str) -> Result<Fixture, ValidationError> {
    if matches!(family, "asin" | "acos" | "atanh") {
        column_slice_unit_interval("input")
    } else {
        column_slice_unary("input")
    }
}

pub(in crate::correctness) fn forward_case(
    contract: OperationContract,
    names: (&str, &str, &str),
    fixture: Fixture,
) -> SeedCase {
    order_case(
        contract,
        names,
        spec(
            &fixture,
            (Vec::new(), 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    )
}

pub(in crate::correctness) fn pair_cases(
    contract: OperationContract,
    names: (&str, &str, &str),
    operands: PairBody<'_>,
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path, scenario) = names;

    let PairBody {
        left,
        right,
        seed,
        expected_error,
    } = operands;
    let fixture = packed_pair(left, right)?;
    if expected_error {
        return Ok(vec![order_case(
            contract,
            (family, path, scenario),
            spec(
                &fixture,
                (Vec::new(), 0, None, true),
                (&[CheckKind::ExpectedError], EquivalenceKind::Direct),
            ),
        )]);
    }

    let mut cases = vec![order_case(
        contract,
        (family, path, scenario),
        spec(
            &fixture,
            (Vec::new(), 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    )];
    if let Some(seed) = seed {
        let checks: &'static [CheckKind] = if seed_has_fd(family, scenario) {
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
            (family, path, scenario),
            spec(
                &fixture,
                (Vec::new(), 1, Some(seed), false),
                (checks, EquivalenceKind::Direct),
            ),
        ));
    }

    Ok(cases)
}

pub(in crate::correctness) fn seed_has_fd(family: &str, scenario: &str) -> bool {
    matches!(
        (family, scenario),
        ("square", "same_shape")
            | ("sum", "full_reduce")
            | ("matmul", "gemm")
            | ("bmm", "rectangular")
            | ("linear", "matrix")
            | ("linear", "matrix_bias")
            | ("pow", "contiguous")
            | ("pow_scalar", "same_shape")
            | ("atan2", "contiguous")
            | ("logaddexp", "contiguous")
            | ("maximum", "contiguous")
            | ("minimum", "contiguous")
    ) || (matches!(family, "add" | "mul" | "sub" | "div") && scenario == "contiguous")
}

pub(in crate::correctness) fn view_add_like(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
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
    let op = Fixture::new(
        vec![left_storage, right_storage],
        vec![
            transposed_view("left", "base-l"),
            transposed_view("right", "base-r"),
        ],
    );
    let seed = vec![0.5, -1.0, 1.25, 0.25, 2.0, -0.5];

    Ok(vec![
        order_case(
            contract,
            (family, path, "view"),
            spec(
                &op,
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
        ),
        order_case(
            contract,
            (family, path, "view"),
            spec(
                &op,
                (Vec::new(), 1, Some(seed), false),
                (VJP_VALUES, EquivalenceKind::Direct),
            ),
        ),
    ])
}

pub(in crate::correctness) fn negative_stride_gap(
    contract: OperationContract,
    names: (&str, &str),
    fixture: Fixture,
) -> SeedCase {
    let (family, path) = names;
    let checks: &'static [CheckKind] = &[CheckKind::Alias];

    // The left operand is a negative-stride view built by `Tensor::index`.
    let fixture = fixture.with_reversed_last_axis(0);
    let mut case = order_case(
        contract,
        (family, path, "negative_stride"),
        spec(
            &fixture,
            (Vec::new(), 0, None, false),
            (checks, EquivalenceKind::Normalized),
        ),
    );
    case.gap = true;
    case.obligation_ids = vec![
        LedgerRow::new_typed(
            (family, 0, path, "negative_stride", family_dtype(family)),
            ObligationKind::ReferenceGap,
            (ReferenceNote::NormalizedOracle, checks),
        )
        .id()
        .to_string(),
    ];

    case
}

pub(in crate::correctness) fn dispatch_case(
    contract: OperationContract,
    names: (&str, &str),
    body: (Fixture, Vec<u8>),
) -> SeedCase {
    let (family, path) = names;
    let (fixture, attributes) = body;
    order_case(
        contract,
        (family, path, "automatic"),
        spec(
            &fixture,
            (attributes, 0, None, false),
            (&[CheckKind::Dispatch], EquivalenceKind::Direct),
        ),
    )
}
