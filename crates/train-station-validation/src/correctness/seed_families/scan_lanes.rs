//! Independent-row scan boundaries and saved-output regressions for the F32 CPU cells.

use super::spec;
use crate::correctness::EquivalenceKind;
use crate::correctness::LedgerRow;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed, packed_one};
use crate::correctness::shipping::{FORWARD_CHECKS, VJP_CHECKS, supported};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ViewRecipe,
};

pub(in crate::correctness) const SCENARIOS: &[&str] = &[
    "scan_rows_0_extent_0",
    "scan_rows_0_extent_1",
    "scan_rows_0_extent_3",
    "scan_rows_0_extent_17",
    "scan_rows_1_extent_0",
    "scan_rows_1_extent_1",
    "scan_rows_1_extent_3",
    "scan_rows_1_extent_17",
    "scan_rows_2_extent_0",
    "scan_rows_2_extent_1",
    "scan_rows_2_extent_3",
    "scan_rows_2_extent_17",
    "scan_rows_3_extent_0",
    "scan_rows_3_extent_1",
    "scan_rows_3_extent_3",
    "scan_rows_3_extent_17",
    "scan_rows_4_extent_0",
    "scan_rows_4_extent_1",
    "scan_rows_4_extent_3",
    "scan_rows_4_extent_17",
    "scan_rows_5_extent_0",
    "scan_rows_5_extent_1",
    "scan_rows_5_extent_3",
    "scan_rows_5_extent_17",
    "scan_rows_6_extent_0",
    "scan_rows_6_extent_1",
    "scan_rows_6_extent_3",
    "scan_rows_6_extent_17",
    "scan_rows_7_extent_0",
    "scan_rows_7_extent_1",
    "scan_rows_7_extent_3",
    "scan_rows_7_extent_17",
    "scan_rows_8_extent_0",
    "scan_rows_8_extent_1",
    "scan_rows_8_extent_3",
    "scan_rows_8_extent_17",
    "scan_rows_9_extent_0",
    "scan_rows_9_extent_1",
    "scan_rows_9_extent_3",
    "scan_rows_9_extent_17",
    "scan_rows_15_extent_0",
    "scan_rows_15_extent_1",
    "scan_rows_15_extent_3",
    "scan_rows_15_extent_17",
    "scan_rows_16_extent_0",
    "scan_rows_16_extent_1",
    "scan_rows_16_extent_3",
    "scan_rows_16_extent_17",
    "scan_rows_17_extent_0",
    "scan_rows_17_extent_1",
    "scan_rows_17_extent_3",
    "scan_rows_17_extent_17",
    "scan_columns",
    "scan_transposed",
    "scan_offset",
    "scan_expanded",
    "scan_cancel",
    "scan_overflow",
    "scan_underflow",
    "scan_ieee",
    "scan_signed_zero",
    "scan_subnormal",
    "scan_team_rows",
    "scan_team_columns",
    "scan_large_transposed",
];

pub(in crate::correctness) const VJP_SCENARIOS: &[&str] = &[
    "scan_seeded_rows",
    "scan_seeded_columns",
    "scan_seeded_zero_rows",
];

pub(in crate::correctness) fn ledger_rows(family: &str, path: &str) -> Vec<LedgerRow> {
    let mut rows = Vec::new();
    for scenario in SCENARIOS {
        rows.push(supported((family, 0, path, scenario), FORWARD_CHECKS));
    }

    for scenario in VJP_SCENARIOS {
        rows.push(supported((family, 1, path, scenario), VJP_CHECKS));
    }

    rows
}

pub(super) fn cases(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut fixtures = Vec::new();
    for rows in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17] {
        for extent in [0, 1, 3, 17] {
            fixtures.push((
                format!("scan_rows_{rows}_extent_{extent}"),
                packed_one("input", &[rows, extent], &values(family, rows, extent))?,
                -1i64,
                None,
            ));
        }
    }

    fixtures.extend(layout_rows(family)?);
    fixtures.extend(gradient_rows(family)?);

    Ok(fixtures
        .into_iter()
        .map(|(scenario, fixture, axis, seed)| {
            let order = u32::from(seed.is_some());
            let checks = if order == 1 {
                VJP_CHECKS
            } else {
                FORWARD_CHECKS
            };
            order_case(
                contract,
                (family, path, &scenario),
                spec(
                    &fixture,
                    (axis.to_le_bytes().to_vec(), order, seed, false),
                    (checks, EquivalenceKind::Direct),
                ),
            )
        })
        .collect())
}

type ScanFixture = (String, Fixture, i64, Option<Vec<f32>>);

fn layout_rows(family: &str) -> Result<Vec<ScanFixture>, ValidationError> {
    let mut fixtures = Vec::new();
    let ordinary = values(family, 17, 17);
    fixtures.push((
        "scan_columns".into(),
        columns(&ordinary, (17, 17))?,
        0,
        None,
    ));
    fixtures.push((
        "scan_transposed".into(),
        transposed(&ordinary, (17, 17))?,
        0,
        None,
    ));
    fixtures.push(("scan_offset".into(), offset(family)?, -1, None));
    fixtures.push(("scan_expanded".into(), expanded(family)?, -1, None));

    for (scenario, lane) in special_rows(family) {
        let values: Vec<f32> = (0..17).flat_map(|_| lane).collect();
        fixtures.push((
            scenario.into(),
            packed_one("input", &[17, 4], &values)?,
            -1,
            None,
        ));
    }

    // 2057 rows leave one scalar tail after eight-row groups and admit four-worker schedules.
    let team = values(family, 2057, 17);
    fixtures.push((
        "scan_team_rows".into(),
        packed_one("input", &[2057, 17], &team)?,
        -1,
        None,
    ));
    fixtures.push((
        "scan_team_columns".into(),
        columns(&team, (2057, 17))?,
        0,
        None,
    ));
    fixtures.push((
        "scan_large_transposed".into(),
        transposed(&team, (2057, 17))?,
        0,
        None,
    ));

    Ok(fixtures)
}

fn gradient_rows(family: &str) -> Result<Vec<ScanFixture>, ValidationError> {
    let mut fixtures = Vec::new();
    let ordinary = values(family, 17, 17);

    let seed: Vec<f32> = (0..17 * 17)
        .map(|index| (index % 7) as f32 * 0.25 - 0.75)
        .collect();
    fixtures.push((
        "scan_seeded_rows".into(),
        packed_one("input", &[17, 17], &ordinary)?,
        -1,
        Some(seed.clone()),
    ));
    fixtures.push((
        "scan_seeded_columns".into(),
        columns(&ordinary, (17, 17))?,
        0,
        Some(seed.clone()),
    ));

    let zeros: Vec<f32> = ordinary
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let row = index / 17;
            let step = index % 17;
            if step == row % 17 || (row.is_multiple_of(2) && step == 16) {
                -0.0
            } else {
                value
            }
        })
        .collect();
    fixtures.push((
        "scan_seeded_zero_rows".into(),
        packed_one("input", &[17, 17], &zeros)?,
        -1,
        Some(seed),
    ));

    Ok(fixtures)
}

fn values(family: &str, rows: usize, extent: usize) -> Vec<f32> {
    (0..rows * extent)
        .map(|index| {
            let row = index / extent;
            let step = index % extent;
            if family == "cumprod" {
                [1.0, -2.0, 0.5, -1.0][(step + row) % 4]
            } else {
                ((step * 3 + row * 5) % 13) as f32 * 0.25 - 1.5
            }
        })
        .collect()
}

fn special_rows(family: &str) -> [(&'static str, [f32; 4]); 6] {
    [
        ("scan_cancel", [1.0e8, 1.0, -1.0e8, 2.0]),
        (
            "scan_overflow",
            if family == "cumsum" {
                [3.0e38, 3.0e38, -3.0e38, 1.0]
            } else {
                [1.0e20, 1.0e20, 1.0e-20, 1.0e-20]
            },
        ),
        ("scan_underflow", [1.0e-30, 1.0e-30, 1.0e30, 1.0e30]),
        (
            "scan_ieee",
            [
                1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0x7fc0_1234),
            ],
        ),
        ("scan_signed_zero", [-0.0, -0.0, 0.0, -1.0]),
        (
            "scan_subnormal",
            [
                f32::from_bits(1),
                -f32::from_bits(1),
                f32::from_bits(2),
                1.0,
            ],
        ),
    ]
}

fn columns(values: &[f32], (rows, extent): (usize, usize)) -> Result<Fixture, ValidationError> {
    let arranged: Vec<f32> = (0..extent)
        .flat_map(|step| (0..rows).map(move |row| values[row * extent + step]))
        .collect();
    packed_one("input", &[extent, rows], &arranged)
}

fn transposed(values: &[f32], (rows, extent): (usize, usize)) -> Result<Fixture, ValidationError> {
    let (base, _) = packed(
        "input",
        (&[rows, extent], values),
        (false, ViewRecipe::Identity),
    )?;
    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![extent, rows],
            byte_strides: vec![4, (extent * 4) as isize],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: Some("leaf-input".into()),
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    );
    Ok(Fixture::new(vec![base], vec![tensor]))
}

fn offset(family: &str) -> Result<Fixture, ValidationError> {
    let values = values(family, 17, 19);
    let (base, _) = packed("input", (&[17, 19], &values), (false, ViewRecipe::Identity))?;

    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![17, 17],
            byte_strides: vec![76, 4],
            byte_offset: 4,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: Some("leaf-input".into()),
            view_recipe: ViewRecipe::Slice {
                dim: 1,
                start: 1,
                end: 18,
            },
        },
    );

    Ok(Fixture::new(vec![base], vec![tensor]))
}

fn expanded(family: &str) -> Result<Fixture, ValidationError> {
    let values = values(family, 1, 17);
    let (base, _) = packed("input", (&[1, 17], &values), (false, ViewRecipe::Identity))?;

    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![17, 17],
            byte_strides: vec![0, 4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: Some("leaf-input".into()),
            view_recipe: ViewRecipe::Expand {
                shape: vec![17, 17],
            },
        },
    );

    Ok(Fixture::new(vec![base], vec![tensor]))
}
