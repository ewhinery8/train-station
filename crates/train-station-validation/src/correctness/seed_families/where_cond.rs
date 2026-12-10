//! Three-input `where_cond` seeds. The condition byte is not a gradient edge.

use train_station::ErrorKind;

use super::{dispatch_case, spec};
use crate::contract::{ValidationOperation, WhereCondValidation};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed, packed_bool};
use crate::correctness::{CheckKind, FORWARD_VALUES, VJP_VALUES};
use crate::{Fixture, FixtureTensor, TensorIdentity, TensorLayout, ValidationError, ViewRecipe};

const PATH: &str = "where_cond_cpu_scalar";

/// Checks a scenario's forward and gradient cases carry, mirrored by its ledger rows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::correctness) enum WhereRows {
    /// Forward and a VJP without a finite-difference check (IEEE values in the fixture).
    Plain,
    /// Forward and a VJP with a finite-difference check.
    FiniteDifference,
    /// Forward with alias checks over strided operands, and a VJP.
    Strided,
    /// Gradient case only: a nonfinite cotangent.
    SeedOnly,
}

pub(in crate::correctness) const WHERE_SCENARIOS: &[(&str, WhereRows)] = &[
    ("contiguous", WhereRows::Plain),
    ("finite", WhereRows::FiniteDifference),
    ("broadcast", WhereRows::FiniteDifference),
    ("ieee_selected", WhereRows::Plain),
    ("nonfinite_seed", WhereRows::SeedOnly),
    ("rank_zero_taken", WhereRows::FiniteDifference),
    ("rank_zero_other", WhereRows::FiniteDifference),
    ("empty_with_one", WhereRows::Plain),
    ("three_way", WhereRows::FiniteDifference),
    ("heap_rank", WhereRows::FiniteDifference),
    ("demand_taken", WhereRows::FiniteDifference),
    ("demand_other", WhereRows::FiniteDifference),
    ("strided", WhereRows::Strided),
];

/// Refused calls: the error is raised by the call, before any value is read.
pub(in crate::correctness) const WHERE_ERRORS: &[&str] = &["invalid_shape", "invalid_condition"];

pub(in crate::correctness) fn where_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = WhereCondValidation::contract();
    let mut cases = Vec::new();

    for (scenario, rows) in WHERE_SCENARIOS {
        let (fixture, seed) = scenario_body(scenario)?;

        if *rows != WhereRows::SeedOnly {
            let checks: &'static [CheckKind] = if *rows == WhereRows::Strided {
                &[
                    CheckKind::ForwardStructure,
                    CheckKind::ForwardValues,
                    CheckKind::Alias,
                ]
            } else {
                FORWARD_VALUES
            };

            cases.push(order_case(
                contract,
                ("where_cond", PATH, scenario),
                spec(
                    &fixture,
                    (Vec::new(), 0, None, false),
                    (checks, EquivalenceKind::Direct),
                ),
            ));
        }

        let checks: &'static [CheckKind] = if *rows == WhereRows::FiniteDifference {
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
            ("where_cond", PATH, scenario),
            spec(
                &fixture,
                (Vec::new(), 1, Some(seed), false),
                (checks, EquivalenceKind::Direct),
            ),
        ));
    }

    for scenario in WHERE_ERRORS {
        cases.push(refused_case(scenario)?);
    }

    let automatic = where_fixture((&[2], &[1.0, -1.0]), (&[2], &[1, 0]), (&[2], &[3.0, 4.0]))?;
    cases.push(dispatch_case(
        contract,
        ("where_cond", PATH),
        (automatic, Vec::new()),
    ));

    Ok(cases)
}

/// Fixture and the cotangent routed through it, for one named scenario.
fn scenario_body(scenario: &str) -> Result<(Fixture, Vec<f32>), ValidationError> {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    Ok(match scenario {
        "contiguous" => (
            where_fixture(
                (&[4], &[1.0, nan, 0.5, 3.0]),
                (&[4], &[1, 0, 1, 0]),
                (&[4], &[inf, 4.0, nan, -1.0]),
            )?,
            vec![1.0; 4],
        ),
        "finite" => (
            where_fixture(
                (&[4], &[1.0, -2.0, 0.5, 3.0]),
                (&[4], &[1, 0, 1, 0]),
                (&[4], &[4.0, 5.0, -1.0, 2.0]),
            )?,
            vec![1.0; 4],
        ),
        "broadcast" => (
            where_fixture((&[2, 1], &[1.0, 2.0]), (&[1, 2], &[1, 0]), (&[1], &[5.0]))?,
            vec![1.0; 4],
        ),
        // Selected values are NaN, infinities and both zeros; the unselected side holds NaN.
        "ieee_selected" | "nonfinite_seed" => (
            where_fixture(
                (&[6], &[nan, -0.0, inf, 0.0, 2.0, -inf]),
                (&[6], &[1, 1, 1, 0, 0, 1]),
                (&[6], &[nan, 1.0, -inf, -0.0, nan, 3.0]),
            )?,
            if scenario == "nonfinite_seed" {
                vec![inf, -0.0, nan, -2.0, 0.0, -inf]
            } else {
                vec![-0.5, 2.0, -1.25, 0.75, -3.0, 1.5]
            },
        ),
        "rank_zero_taken" => (
            where_fixture((&[], &[1.5]), (&[], &[1]), (&[], &[-4.0]))?,
            vec![-0.75],
        ),
        "rank_zero_other" => (
            where_fixture((&[], &[1.5]), (&[], &[0]), (&[], &[-4.0]))?,
            vec![-0.75],
        ),
        "empty_with_one" => (
            where_fixture((&[0, 2], &[]), (&[1, 1], &[1]), (&[1, 2], &[2.0, -3.0]))?,
            Vec::new(),
        ),
        "three_way" => (
            where_fixture(
                (&[3, 1, 1], &[1.0, -2.0, 0.5]),
                (&[1, 2, 1], &[1, 0]),
                (&[1, 1, 2], &[4.0, -1.5]),
            )?,
            (0..12).map(|index| (index as f32 - 5.5) * 0.25).collect(),
        ),
        // Rank 9 exceeds the inline rank cap of eight, so the layouts are heap-allocated.
        "heap_rank" => (
            where_fixture(
                (
                    &[2, 1, 1, 1, 1, 1, 1, 1, 3],
                    &[1.0, -2.0, 0.5, 3.0, -1.0, 2.5],
                ),
                (&[1, 2, 1, 1, 1, 1, 1, 1, 3], &[1, 0, 1, 0, 0, 1]),
                (&[1; 9], &[-0.5]),
            )?,
            (0..12).map(|index| (index as f32 - 4.0) * 0.5).collect(),
        ),
        "demand_taken" | "demand_other" => {
            let only_taken = scenario == "demand_taken";
            (
                where_fixture_tracked(
                    (
                        (&[2, 1], &[1.0, 2.0]),
                        (&[1, 3], &[1, 0, 1]),
                        (&[3], &[5.0, -6.0, 7.0]),
                    ),
                    (only_taken, !only_taken),
                )?,
                vec![0.5, -1.0, 2.0, 0.25, -1.5, 1.0],
            )
        }
        "strided" => (strided_fixture()?, vec![0.5, -1.0, 1.25, 0.25, 2.0, -0.5]),
        other => {
            return Err(ValidationError::setup(format!(
                "unknown where_cond scenario {other}"
            )));
        }
    })
}

/// A refused call. `invalid_shape` does not broadcast; `invalid_condition` is not Bool.
fn refused_case(scenario: &str) -> Result<SeedCase, ValidationError> {
    let fixture = if scenario == "invalid_shape" {
        where_fixture((&[2], &[1.0, 2.0]), (&[3], &[1, 0, 1]), (&[2], &[3.0, 4.0]))?
    } else {
        let taken = packed("taken", (&[2], &[1.0, 2.0]), (true, ViewRecipe::Identity))?;
        let condition = packed(
            "condition",
            (&[2], &[1.0, 0.0]),
            (false, ViewRecipe::Identity),
        )?;
        let other = packed("other", (&[2], &[3.0, 4.0]), (true, ViewRecipe::Identity))?;
        Fixture::new(
            vec![taken.0, condition.0, other.0],
            vec![taken.1, condition.1, other.1],
        )
    };

    let mut case = order_case(
        WhereCondValidation::contract(),
        ("where_cond", PATH, scenario),
        spec(
            &fixture,
            (Vec::new(), 0, None, true),
            (&[CheckKind::ExpectedError], EquivalenceKind::Direct),
        ),
    );

    if scenario == "invalid_condition" {
        case.expected_error_kind = Some(ErrorKind::Dtype);
    }

    Ok(case)
}

/// Shape and values of `taken`, the condition bytes and `other`.
type WhereOperands<'a> = (
    (&'a [usize], &'a [f32]),
    (&'a [usize], &'a [u8]),
    (&'a [usize], &'a [f32]),
);

fn where_fixture(
    taken: (&[usize], &[f32]),
    condition: (&[usize], &[u8]),
    other: (&[usize], &[f32]),
) -> Result<Fixture, ValidationError> {
    where_fixture_tracked((taken, condition, other), (true, true))
}

/// Only the value operands in `tracked` request a gradient.
fn where_fixture_tracked(
    operands: WhereOperands<'_>,
    tracked: (bool, bool),
) -> Result<Fixture, ValidationError> {
    let (taken, condition, other) = operands;
    let taken = packed("taken", taken, (tracked.0, ViewRecipe::Identity))?;
    let condition = packed_bool("condition", condition)?;
    let other = packed("other", other, (tracked.1, ViewRecipe::Identity))?;

    Ok(Fixture::new(
        vec![taken.0, condition.0, other.0],
        vec![taken.1, condition.1, other.1],
    ))
}

/// A transposed `taken`, a byte-offset sliced Bool condition and a stride-zero expanded `other`.
fn strided_fixture() -> Result<Fixture, ValidationError> {
    let taken = packed(
        "taken_base",
        (&[2, 3], &[1.5, f32::NAN, -2.0, 0.25, -0.0, 4.0]),
        (true, ViewRecipe::Identity),
    )?;
    let condition = packed_bool("condition_base", (&[3], &[1, 0, 1]))?;
    let other = packed(
        "other_base",
        (&[1, 2], &[7.0, -8.0]),
        (true, ViewRecipe::Identity),
    )?;

    let views = vec![
        view(
            ("taken", "taken_base", Some("leaf-taken")),
            (&[3, 2], &[4, 12], 0),
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        ),
        view(
            ("condition", "condition_base", None),
            (&[2], &[1], 1),
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: 3,
            },
        ),
        view(
            ("other", "other_base", Some("leaf-other")),
            (&[3, 2], &[0, 4], 0),
            ViewRecipe::Expand { shape: vec![3, 2] },
        ),
    ];

    Ok(Fixture::new(vec![taken.0, condition.0, other.0], views))
}

fn view(
    names: (&str, &str, Option<&str>),
    layout: (&[usize], &[isize], usize),
    view_recipe: ViewRecipe,
) -> FixtureTensor {
    let (id, base_id, leaf_id) = names;
    let (shape, byte_strides, byte_offset) = layout;
    FixtureTensor::new(
        id,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: byte_strides.to_vec(),
            byte_offset,
        },
        TensorIdentity {
            base_id: base_id.to_string(),
            leaf_id: leaf_id.map(str::to_string),
            view_recipe,
        },
    )
}
