//! F32 canonical row boundaries shared by softmax, log-softmax and logsumexp.

use train_station::ops::AxisKeep;

use super::spec;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed, packed_one};
use crate::correctness::{CheckKind, EquivalenceKind};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ViewRecipe,
};

const CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];

pub(in crate::correctness) const SCENARIOS: &[&str] = &[
    "row_width_0",
    "row_width_1",
    "row_width_3",
    "row_width_4",
    "row_width_5",
    "row_width_7",
    "row_width_8",
    "row_width_9",
    "row_width_15",
    "row_width_16",
    "row_width_17",
    "row_width_63",
    "row_width_64",
    "row_width_65",
    "row_width_1023",
    "row_width_1024",
    "row_width_1025",
    "row_width_3073",
    "row_offset",
    "row_transposed",
    "row_expanded",
    "row_team_rows",
    "row_masked_blocks",
    "row_signed_zero",
    "row_subnormal",
    "row_nan",
    "row_inf",
    "n10_row_heap_rank",
    "n10_row_large_empty",
];

pub(in crate::correctness) fn cases(
    contract: OperationContract,
    family: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut fixtures = Vec::new();
    for width in [
        0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1023, 1024, 1025, 3073,
    ] {
        fixtures.push((
            format!("row_width_{width}"),
            packed_one("input", &[3, width], &values(3 * width))?,
        ));
    }

    fixtures.extend(views()?);
    fixtures.push((
        "n10_row_heap_rank".into(),
        packed_one("input", &[2, 1, 2, 1, 2, 1, 2, 1, 2], &values(32))?,
    ));
    fixtures.push((
        "n10_row_large_empty".into(),
        packed_one("input", &[1 << 30, 1 << 30, 0], &[])?,
    ));
    fixtures.push((
        "row_team_rows".into(),
        packed_one("input", &[1024, 1025], &values(1024 * 1025))?,
    ));

    for (name, special) in [
        ("row_masked_blocks", f32::NEG_INFINITY),
        ("row_signed_zero", -0.0),
        ("row_subnormal", f32::from_bits(1)),
        ("row_nan", f32::from_bits(0x7fc0_1234)),
        ("row_inf", f32::INFINITY),
    ] {
        let mut lane = vec![special; 3073];
        if name == "row_masked_blocks" {
            lane[1025] = 3.0;
            lane[3072] = 1.0;
        }
        fixtures.push((name.into(), packed_one("input", &[3073], &lane)?));
    }

    let path = format!("{family}_cpu_scalar");

    let attributes = if family == "logsumexp" {
        AxisKeep::new(-1, false).encode().to_vec()
    } else {
        (-1i64).to_le_bytes().to_vec()
    };
    let mut cases: Vec<_> = fixtures
        .into_iter()
        .map(|(scenario, fixture)| {
            let attributes = if family == "logsumexp" && scenario == "n10_row_large_empty" {
                AxisKeep::new(0, false).encode().to_vec()
            } else {
                attributes.clone()
            };
            order_case(
                contract,
                (family, &path, &scenario),
                spec(
                    &fixture,
                    (attributes, 0, None, false),
                    (CHECKS, EquivalenceKind::Direct),
                ),
            )
        })
        .collect();
    for (name, shape) in [
        ("n10_row_heap_rank", vec![2, 1, 2, 1, 2, 1, 2, 1, 2]),
        ("n10_row_large_empty", vec![1 << 30, 1 << 30, 0]),
    ] {
        let count = shape.iter().product();
        let fixture = packed_one("input", &shape, &values(count))?;
        let seed_count = if family == "logsumexp" {
            count / shape.last().copied().unwrap_or(1).max(1)
        } else {
            count
        };
        let seed = (0..seed_count)
            .map(|index| [-0.5, 1.5, 0.0, -1.0][index % 4])
            .collect();
        let attributes = if family == "logsumexp" && name == "n10_row_large_empty" {
            AxisKeep::new(0, false).encode().to_vec()
        } else {
            attributes.clone()
        };
        cases.push(order_case(
            contract,
            (family, &path, name),
            spec(
                &fixture,
                (attributes, 1, Some(seed), false),
                (
                    &[
                        CheckKind::Vjp,
                        CheckKind::GradientState,
                        CheckKind::GradientOracle,
                        CheckKind::CanonicalInvariance,
                    ],
                    EquivalenceKind::Direct,
                ),
            ),
        ));
    }

    Ok(cases)
}

fn views() -> Result<Vec<(String, Fixture)>, ValidationError> {
    let mut fixtures = Vec::new();
    for (name, shape, strides, offset, recipe) in [
        (
            "row_offset",
            vec![65],
            vec![4],
            4,
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: 66,
            },
        ),
        (
            "row_transposed",
            vec![3, 65],
            vec![4, 12],
            0,
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        ),
        (
            "row_expanded",
            vec![3, 65],
            vec![4, 0],
            0,
            ViewRecipe::Expand { shape: vec![3, 65] },
        ),
    ] {
        let base_shape: &[usize] = match name {
            "row_offset" => &[67],
            "row_transposed" => &[65, 3],
            _ => &[3, 1],
        };
        let (base, _) = packed(
            "input",
            (base_shape, &values(base_shape.iter().product())),
            (false, ViewRecipe::Identity),
        )?;
        let tensor = FixtureTensor::new(
            "input",
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: offset,
            },
            TensorIdentity {
                base_id: "input".into(),
                leaf_id: None,
                view_recipe: recipe,
            },
        );
        fixtures.push((name.into(), Fixture::new(vec![base], vec![tensor])));
    }
    Ok(fixtures)
}

fn values(count: usize) -> Vec<f32> {
    let mut seed = 0x1234_5678u32;
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 % 16_384) as f32 / 128.0
        })
        .collect()
}
