//! Directed range/binade VJPs; finite seeds and exceptional seed classes are separate.

use super::spec;
use crate::correctness::EquivalenceKind;
use crate::correctness::VJP_VALUES;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed, packed_one, packed_pair};
use crate::{Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout};
use crate::{ValidationError, ViewRecipe};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Point {
    base: f32,
    exponent: f32,
    seed: f32,
}

fn directed_points() -> Vec<Point> {
    let mut points = Vec::new();
    for (base, exponent) in [
        (16.0f32, 31.75f32),
        (2.0, 127.0),
        (2.0, -126.0),
        (2.0, -149.0),
        (2.0, -150.0),
    ] {
        for bits in [
            exponent.to_bits() - 1,
            exponent.to_bits(),
            exponent.to_bits() + 1,
        ] {
            for seed in [0.25, -0.25, 2.0, -2.0, 4.0, -4.0] {
                points.push(Point {
                    base,
                    exponent: f32::from_bits(bits),
                    seed,
                });
            }
        }
    }

    for center in [0xc0ff_ffffu32, 0xc0e0_0001, 0xc170_0001] {
        for bits in [center - 1, center, center + 1] {
            for base in [0.25, 0.5] {
                for seed in [1.0, 0.25, -1.5] {
                    points.push(Point {
                        base,
                        exponent: f32::from_bits(bits),
                        seed,
                    });
                }
            }
        }
    }

    assert_eq!(points.len(), 144);
    points
}

fn class_points() -> Vec<Point> {
    [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123),
    ]
    .map(|seed| Point {
        base: 2.0,
        exponent: -149.0,
        seed,
    })
    .to_vec()
}

pub(super) fn tensor_cases(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let points = directed_points();
    let mut cases = Vec::new();
    for (index, chunk) in points.chunks(17).enumerate() {
        let lanes: Vec<Point> = chunk.iter().copied().cycle().take(17).collect();
        for offset in [false, true] {
            cases.push(make_case(
                contract,
                ("pow", path, &format!("vjp_range_{index}_offset_{offset}")),
                (&lanes, None, offset),
            )?);
        }
    }

    let classes: Vec<Point> = class_points().into_iter().cycle().take(17).collect();
    for offset in [false, true] {
        cases.push(make_case(
            contract,
            ("pow", path, &format!("vjp_seed_classes_offset_{offset}")),
            (&classes, None, offset),
        )?);
    }

    assert_eq!(cases.len(), 20);

    Ok(cases)
}

pub(super) fn scalar_cases(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let points = directed_points();
    let mut attributes: Vec<u32> = points
        .iter()
        .map(|point| point.exponent.to_bits())
        .collect();
    attributes.sort_unstable();
    attributes.dedup();

    assert_eq!(attributes.len(), 24);
    let mut cases = Vec::new();
    for bits in attributes {
        let matching: Vec<Point> = points
            .iter()
            .filter(|point| point.exponent.to_bits() == bits)
            .copied()
            .collect();
        let lanes: Vec<Point> = matching.into_iter().cycle().take(17).collect();
        for offset in [false, true] {
            cases.push(make_case(
                contract,
                (
                    "pow_scalar",
                    path,
                    &format!("vjp_range_attr_{bits:08x}_offset_{offset}"),
                ),
                (&lanes, Some(f32::from_bits(bits)), offset),
            )?);
        }
    }

    let classes: Vec<Point> = class_points().into_iter().cycle().take(17).collect();
    for offset in [false, true] {
        cases.push(make_case(
            contract,
            (
                "pow_scalar",
                path,
                &format!("vjp_seed_classes_offset_{offset}"),
            ),
            (&classes, Some(-149.0), offset),
        )?);
    }

    assert_eq!(cases.len(), 50);

    Ok(cases)
}

fn make_case(
    contract: OperationContract,
    identity: (&str, &str, &str),
    body: (&[Point], Option<f32>, bool),
) -> Result<SeedCase, ValidationError> {
    let (points, attribute, offset) = body;
    let fixture = point_fixture(points, (attribute.is_some(), offset))?;
    let attributes = attribute.map_or_else(Vec::new, |value| value.to_le_bytes().to_vec());
    let seed = points.iter().map(|point| point.seed).collect();

    Ok(order_case(
        contract,
        identity,
        spec(
            &fixture,
            (attributes, 1, Some(seed), false),
            (VJP_VALUES, EquivalenceKind::Direct),
        ),
    ))
}

fn point_fixture(points: &[Point], geometry: (bool, bool)) -> Result<Fixture, ValidationError> {
    let (scalar, offset) = geometry;
    let bases: Vec<f32> = points.iter().map(|point| point.base).collect();
    let exponents: Vec<f32> = points.iter().map(|point| point.exponent).collect();
    if offset {
        if scalar {
            offset_fixture(&[(&bases, "input")])
        } else {
            offset_fixture(&[(&bases, "left"), (&exponents, "right")])
        }
    } else if scalar {
        packed_one("input", &[points.len()], &bases)
    } else {
        packed_pair((&[points.len()], &bases), (&[points.len()], &exponents))
    }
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
            (true, ViewRecipe::Identity),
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
                leaf_id: Some(format!("leaf-{name}")),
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
