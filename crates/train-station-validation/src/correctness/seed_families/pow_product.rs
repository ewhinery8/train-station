//! Product range classes and general scalar attributes; original seeds stay intact.

use super::spec;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed, packed_one, packed_pair};
use crate::correctness::{CheckKind, FORWARD_VALUES, VJP_VALUES};
use crate::{Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout};
use crate::{ValidationError, ViewRecipe};

const BASE: f32 = f32::from_bits(0x4000_0001);
const HUGE: f32 = f32::from_bits(0x7f7f_fffd);
const ATTRIBUTES: [f32; 10] = [
    2.5,
    1.25,
    -2.25,
    4.0,
    f32::from_bits(0x3fbf_ffff),
    f32::from_bits(0x3fc0_0001),
    16777216.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::from_bits(0x7fc0_0123),
];

pub(super) fn tensor_cases(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let bases = [BASE; 17];

    let exponents: Vec<f32> = (0..17)
        .map(|index| if index % 2 == 0 { HUGE } else { -HUGE })
        .collect();
    let mut cases = Vec::new();
    for offset in [false, true] {
        let fixture = if offset {
            offset_fixture(&[(&bases, "left"), (&exponents, "right")])?
        } else {
            packed_pair((&[17], &bases), (&[17], &exponents))?
        };
        cases.push(case(
            contract,
            (
                "pow",
                path,
                if offset {
                    "product_overflow_offset"
                } else {
                    "product_overflow"
                },
            ),
            (&fixture, Vec::new(), None),
        ));
    }

    let fixture = packed_pair((&[2, 1], &[BASE, 1.0]), (&[1, 2], &[HUGE, -HUGE]))?;
    cases.push(case(
        contract,
        ("pow", path, "product_overflow_broadcast"),
        (&fixture, Vec::new(), None),
    ));

    let fixture = packed_pair((&[7], &[1.0; 7]), (&[7], &[1.0; 7]))?;
    cases.push(case(
        contract,
        ("pow", path, "timed_tail_both_grad"),
        (&fixture, Vec::new(), Some(vec![1.0; 7])),
    ));

    Ok(cases)
}

pub(super) fn scalar_cases(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = Vec::new();
    for exponent in [HUGE, -HUGE] {
        let values = [BASE; 17];
        for offset in [false, true] {
            let fixture = if offset {
                offset_fixture(&[(&values, "input")])?
            } else {
                packed_one("input", &[17], &values)?
            };
            let scenario = format!(
                "product_overflow_{:08x}_offset_{offset}",
                exponent.to_bits()
            );
            cases.push(case(
                contract,
                ("pow_scalar", path, &scenario),
                (&fixture, exponent.to_le_bytes().to_vec(), None),
            ));
        }
    }

    let smooth = [0.5, 0.75, 1.125, 1.5, 2.0];

    let edges = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123),
    ];
    for (index, exponent) in ATTRIBUTES.into_iter().enumerate() {
        let values: Vec<f32> = (0..17)
            .map(|lane| {
                if index < 6 {
                    smooth[lane % smooth.len()]
                } else {
                    edges[lane % edges.len()]
                }
            })
            .collect();
        let fixture = packed_one("input", &[17], &values)?;
        let scenario = format!("product_attribute_{:08x}", exponent.to_bits());
        let attributes = exponent.to_le_bytes().to_vec();
        cases.push(case(
            contract,
            ("pow_scalar", path, &scenario),
            (&fixture, attributes.clone(), None),
        ));

        if index < 6 {
            let seed = (0..17)
                .map(|lane| if lane % 2 == 0 { 0.25 } else { -1.5 })
                .collect();
            cases.push(case(
                contract,
                ("pow_scalar", path, &format!("{scenario}_smooth_vjp")),
                (&fixture, attributes, Some(seed)),
            ));
        }
    }

    cases.push(timed_transpose64(contract, path)?);
    let values = vec![1.0; 1_048_576];
    let fixture = packed_one("input", &[values.len()], &values)?;
    let attributes = 2.5f32.to_le_bytes().to_vec();
    cases.push(case(
        contract,
        ("pow_scalar", path, "timed_compute_team_forward"),
        (&fixture, attributes.clone(), None),
    ));

    let seed = (0..values.len())
        .map(|lane| if lane % 2 == 0 { 0.25 } else { -1.5 })
        .collect();
    cases.push(case(
        contract,
        ("pow_scalar", path, "timed_compute_team_backward"),
        (&fixture, attributes, Some(seed)),
    ));

    Ok(cases)
}

fn timed_transpose64(contract: OperationContract, path: &str) -> Result<SeedCase, ValidationError> {
    let values = vec![1.0; 64 * 64];
    let base = packed(
        "timed-transpose-base",
        (&[64, 64], &values),
        (false, ViewRecipe::Identity),
    )?
    .0;
    let input = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![64, 64],
            byte_strides: vec![4, 256],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "timed-transpose-base".to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    );
    let fixture = Fixture::new(vec![base], vec![input]);

    Ok(case(
        contract,
        ("pow_scalar", path, "timed_transpose64"),
        (&fixture, 2.5f32.to_le_bytes().to_vec(), None),
    ))
}

fn case(
    contract: OperationContract,
    identity: (&str, &str, &str),
    body: (&Fixture, Vec<u8>, Option<Vec<f32>>),
) -> SeedCase {
    let (fixture, attributes, seed) = body;
    let order = u32::from(seed.is_some());
    let checks: &[CheckKind] = if order == 0 {
        FORWARD_VALUES
    } else {
        VJP_VALUES
    };
    order_case(
        contract,
        identity,
        spec(
            fixture,
            (attributes, order, seed, false),
            (checks, EquivalenceKind::Direct),
        ),
    )
}

fn offset_fixture(values: &[(&[f32], &str)]) -> Result<Fixture, ValidationError> {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for &(values, name) in values {
        let backing: Vec<f32> = std::iter::once(13.0)
            .chain(values.iter().copied())
            .collect();
        let base = packed(
            name,
            (&[backing.len()], &backing),
            (false, ViewRecipe::Identity),
        )?
        .0;

        tensors.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape: vec![values.len()],
                byte_strides: vec![4],
                byte_offset: 4,
            },
            TensorIdentity {
                base_id: name.to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: backing.len(),
                },
            },
        ));

        bases.push(base);
    }

    Ok(Fixture::new(bases, tensors))
}

#[cfg(all(test, feature = "libtorch-reference"))]
mod tests;
