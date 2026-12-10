//! Packed-copy schedules must have passing same-shape forward and VJP fixtures.

use super::spec;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::packed_pair;
use crate::correctness::{CheckKind, FORWARD_VALUES, VJP_VALUES};
use crate::{OperationContract, ValidationError};

pub(super) fn packed_copy_cases(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let mut cases = Vec::new();

    for (scenario, width) in [
        ("packed_team_small", 65_537usize),
        ("packed_team_large", (1 << 20) + 17),
    ] {
        let values: Vec<_> = (0..width)
            .map(|index| (index % 31) as f32 * 0.25 - 3.0)
            .collect();
        let fixture = packed_pair((&[width], &values), (&[width], &values))?;

        for order in [0, 1] {
            let checks: &[CheckKind] = if order == 0 {
                FORWARD_VALUES
            } else {
                VJP_VALUES
            };

            cases.push(order_case(
                contract,
                (family, path, scenario),
                spec(
                    &fixture,
                    (
                        Vec::new(),
                        order,
                        (order == 1).then(|| vec![0.5; width]),
                        false,
                    ),
                    (checks, EquivalenceKind::Functional),
                ),
            ));
        }
    }

    for (scenario, rows, columns) in [
        ("transpose_tile_tail", 5, 17),
        ("transpose_tile_team", 257, 513),
    ] {
        let count = rows * columns;
        let values: Vec<_> = (0..count)
            .map(|index| (index % 31) as f32 * 0.25 - 3.0)
            .collect();

        let destination = super::fixture_parts::f32_leaf("dest", &[rows, columns], &values)?;
        let source = super::fixture_parts::transposed_f32("source", (columns, rows), &values);
        let fixture =
            crate::Fixture::new(vec![destination.0, source.0], vec![destination.1, source.1]);

        for order in [0, 1] {
            let checks = if order == 0 { TILE_FORWARD } else { VJP_VALUES };

            cases.push(order_case(
                contract,
                (family, path, scenario),
                spec(
                    &fixture,
                    (
                        Vec::new(),
                        order,
                        (order == 1).then(|| {
                            (0..count)
                                .map(|index| (index % 7) as f32 * 0.25 - 0.5)
                                .collect()
                        }),
                        false,
                    ),
                    (checks, EquivalenceKind::Functional),
                ),
            ));
        }
    }

    Ok(cases)
}

const TILE_FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
