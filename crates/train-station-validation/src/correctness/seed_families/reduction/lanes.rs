//! F32 lane reductions over packed rows and independent contiguous outputs.

use super::{FORWARD, VJP, attrs, pack, row};
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_graphs::{offset_one, packed, packed_one};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ViewRecipe,
};

pub(in crate::correctness) const SCENARIOS: &[&str] = &[
    "lane_width_1",
    "lane_width_2",
    "lane_width_3",
    "lane_width_4",
    "lane_width_5",
    "lane_width_6",
    "lane_width_7",
    "lane_width_8",
    "lane_width_9",
    "lane_width_15",
    "lane_width_16",
    "lane_width_17",
    "lane_width_31",
    "lane_width_32",
    "lane_width_33",
    "lane_equal",
    "lane_ties",
    "lane_nan_first",
    "lane_nan_last",
    "lane_nan_cross",
    "lane_signed_zero",
    "lane_offset",
    "lane_independent",
    "lane_independent_offset",
    "lane_transposed",
    "lane_team_rows",
    "lane_team_row",
];

pub(super) fn cases(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut fixtures = Vec::new();
    for width in [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        let values = values(family, 9, width);
        fixtures.push((
            format!("lane_width_{width}"),
            packed_one("input", &[9, width], &values)?,
            -1,
        ));
    }

    for (scenario, mut values) in [
        ("lane_equal", vec![2.0; 33]),
        ("lane_ties", vec![1.0; 33]),
        ("lane_nan_first", vec![1.0; 33]),
        ("lane_nan_last", vec![1.0; 33]),
        ("lane_nan_cross", vec![1.0; 33]),
        ("lane_signed_zero", vec![0.0; 33]),
    ] {
        match scenario {
            "lane_ties" => {
                let winner = if matches!(family, "min" | "argmin" | "all") {
                    -2.0
                } else {
                    2.0
                };
                values[7] = winner;
                values[8] = winner;
                values[32] = winner;
            }
            "lane_nan_first" => values[0] = f32::from_bits(0x7fc0_0001),
            "lane_nan_last" => values[32] = f32::from_bits(0xffc0_0002),
            "lane_nan_cross" => {
                values[7] = f32::from_bits(0x7fc0_0001);
                values[8] = f32::from_bits(0xffc0_0002);
            }
            "lane_signed_zero" => values[0] = -0.0,
            _ => {}
        }
        fixtures.push((scenario.into(), packed_one("input", &[33], &values)?, -1));
    }

    fixtures.push(("lane_offset".into(), offset_one(33)?, -1));
    let columns = 19;
    let independent = values(family, 17, columns);
    fixtures.push((
        "lane_independent".into(),
        packed_one("input", &[17, columns], &independent)?,
        0,
    ));
    fixtures.push(("lane_independent_offset".into(), offset_columns(family)?, 0));
    fixtures.push((
        "lane_transposed".into(),
        transposed(&independent, columns)?,
        -1,
    ));

    let team_columns = 32_769;
    fixtures.push((
        "lane_team_rows".into(),
        packed_one(
            "input",
            &[17, team_columns],
            &values(family, 17, team_columns),
        )?,
        0,
    ));
    fixtures.push((
        "lane_team_row".into(),
        packed_one("input", &[131_073], &values(family, 1, 131_073))?,
        0,
    ));

    Ok(fixtures
        .into_iter()
        .map(|(scenario, fixture, axis)| {
            let mut case = row(
                contract,
                (family, path, &scenario),
                pack(&fixture, &attrs(&[axis], false), (0, None, false, FORWARD)),
            );
            if crate::correctness::oracle::extrema::lane_zero_divergence(family, &scenario, 0) {
                case.equivalence =
                    crate::correctness::EquivalenceKind::WorkspaceDivergence.as_str();
            }
            case
        })
        .collect())
}

pub(super) fn gradient_cases(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = Vec::new();
    for scenario in ["ties_seed", "all_nan_seed"] {
        let mut values = vec![1.0; 3 * 17];
        for lane in values.chunks_mut(17) {
            if scenario == "all_nan_seed" {
                lane.fill(f32::NAN);
            } else {
                lane[0] = -2.0;
                lane[7] = -2.0;
                lane[8] = 3.0;
                lane[16] = 3.0;
            }
        }

        let fixture = packed_one("input", &[3, 17], &values)?;
        cases.push(row(
            contract,
            (family, path, scenario),
            pack(
                &fixture,
                &attrs(&[-1], false),
                (1, Some(vec![0.375, -0.75, 1.125]), false, VJP),
            ),
        ));
    }
    Ok(cases)
}

fn values(family: &str, rows: usize, columns: usize) -> Vec<f32> {
    (0..rows * columns)
        .map(|index| {
            let row = index / columns;
            let column = index % columns;
            if matches!(family, "all" | "any") {
                // Opposite truth polarities put the decisive lane in the body or tail of both ops.
                let truth = match column % 4 {
                    0 => true,
                    1 => row + 1 != rows,
                    2 => row != 0,
                    _ => false,
                };
                if truth == (family == "all") {
                    if column.is_multiple_of(2) {
                        f32::NAN
                    } else {
                        f32::from_bits(1)
                    }
                } else {
                    -0.0
                }
            } else {
                match column % 6 {
                    0 => -0.0,
                    1 => f32::from_bits(1),
                    2 if row == 0 || row + 1 == rows => f32::from_bits(0x7fc0_0001),
                    3 if row + 1 == rows => f32::NEG_INFINITY,
                    4 if row == 0 => f32::INFINITY,
                    _ => ((index % 13) as f32) - 6.0,
                }
            }
        })
        .collect()
}

fn offset_columns(family: &str) -> Result<Fixture, ValidationError> {
    let columns = 21;
    let values = values(family, 17, columns);
    let (base, _) = packed(
        "input",
        (&[17, columns], &values),
        (false, ViewRecipe::Identity),
    )?;

    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![17, 19],
            byte_strides: vec![84, 4],
            byte_offset: 4,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Slice {
                dim: 1,
                start: 1,
                end: 20,
            },
        },
    );

    Ok(Fixture::new(vec![base], vec![tensor]))
}

fn transposed(values: &[f32], columns: usize) -> Result<Fixture, ValidationError> {
    let (base, _) = packed(
        "input",
        (&[17, columns], values),
        (false, ViewRecipe::Identity),
    )?;
    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![columns, 17],
            byte_strides: vec![4, (columns * 4) as isize],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    );
    Ok(Fixture::new(vec![base], vec![tensor]))
}
