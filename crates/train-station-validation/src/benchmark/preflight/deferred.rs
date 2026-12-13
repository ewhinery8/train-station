//! Canonical incumbent requests for the two deferred performance campaigns.

use super::census::Census;
use super::frozen::{BUDGETS, permission_name, seed_fixture, staged, values_fixture};
use crate::ValidationError;
use crate::worker::stages::Stage;
use crate::worker::{CaseRequest, TimingScope, TimingTicket};

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    for geometry in [
        "matmul-broadcast",
        "linear-weight",
        "bmm-control",
        "nonbroadcast-control",
        "same-total-rows-control",
    ] {
        for dtype in ["f32", "f64"] {
            for scope in [TimingScope::BackwardOnly, TimingScope::ForwardBackward] {
                for budget in BUDGETS {
                    census.insert(
                        &request(geometry, dtype, (scope, budget))?,
                        "deferred-contraction",
                    )?;
                }
            }
        }
    }

    census.dispositions.insert("deferred-contraction".into(), "canonical current-order baseline only; the single-contraction trial remains deferred and is never substituted by the incumbent; no timing or numerics promotion".into());

    for rows in [1, 64] {
        for dtype in ["f32", "f64"] {
            for scope in [TimingScope::BackwardOnly, TimingScope::ForwardBackward] {
                for budget in BUDGETS {
                    census.insert(
                        &linear_request(rows, dtype, (scope, budget))?,
                        "trial-linear-dw",
                    )?;
                }
            }
        }
    }

    // Reuse the actual family producers, preserving their dtype, layout, demand and
    // case selectors. A new label must not manufacture an unsupported Cartesian grid.
    for row in census.rows.values_mut() {
        if matches!(row.scope.as_str(), "forward_warm" | "backward_only")
            && row.aliases.iter().any(|origin| {
                origin.starts_with("family-")
                    || origin.starts_with("panel-")
                    || origin.starts_with("literal-")
            })
        {
            census.alias_entries += usize::from(row.aliases.insert("deferred-dtype-panels".into()));
        }
    }
    census.dispositions.insert("deferred-dtype-panels".into(), "canonical baseline selectors are the existing family/panel/literal case IDs in forward_warm and backward_only; forced-body coverage and matched numerical eligibility remain required, this alias neither adds missing dtype recipes nor selects a trial".into());

    Ok(())
}

fn linear_request(
    rows: usize,
    dtype: &str,
    (scope, (permission, workers)): (TimingScope, (train_station::runtime::CpuThreading, u32)),
) -> Result<CaseRequest, ValidationError> {
    staged(
        (
            format!(
                "trial-linear-dw-control-rows{rows}-{dtype}-{}-{}-w{workers}",
                scope.as_str(),
                permission_name(permission)
            ),
            if dtype == "f64" {
                "linear_f64"
            } else {
                "linear"
            },
        ),
        Stage::new(
            vec![],
            values_fixture(
                &[vec![rows, 784], vec![128, 784], vec![128]],
                (dtype, 7),
                false,
            ),
            Some(seed_fixture(&[rows, 128], dtype)),
        ),
        (
            permission,
            TimingTicket::new(scope, 1, workers).with_tracking(7),
        ),
    )
}

fn request(
    geometry: &str,
    dtype: &str,
    (scope, (permission, workers)): (TimingScope, (train_station::runtime::CpuThreading, u32)),
) -> Result<CaseRequest, ValidationError> {
    let (operation, shapes, output) = match geometry {
        "matmul-broadcast" => (
            "matmul",
            vec![vec![4, 17, 33], vec![33, 19]],
            vec![4, 17, 19],
        ),
        "linear-weight" => (
            "linear",
            vec![vec![4, 17, 33], vec![19, 33]],
            vec![4, 17, 19],
        ),
        "bmm-control" => (
            "bmm",
            vec![vec![4, 17, 33], vec![4, 33, 19]],
            vec![4, 17, 19],
        ),
        "nonbroadcast-control" => ("matmul", vec![vec![17, 33], vec![33, 19]], vec![17, 19]),
        "same-total-rows-control" => ("matmul", vec![vec![68, 33], vec![33, 19]], vec![68, 19]),
        _ => unreachable!("closed canonical geometry list"),
    };

    let operation = if dtype == "f64" {
        match operation {
            "matmul" => "matmul_f64",
            "bmm" => "bmm_f64",
            "linear" => "linear_f64",
            _ => unreachable!("closed projection list"),
        }
    } else {
        operation
    };

    staged(
        (
            format!(
                "contraction-{geometry}-{dtype}-current-order-{}-{}-w{workers}",
                scope.as_str(),
                permission_name(permission)
            ),
            operation,
        ),
        Stage::new(
            vec![],
            values_fixture(&shapes, (dtype, 3), false),
            Some(seed_fixture(&output, dtype)),
        ),
        (
            permission,
            TimingTicket::new(scope, 1, workers).with_tracking(3),
        ),
    )
}

#[cfg(test)]
mod tests;
