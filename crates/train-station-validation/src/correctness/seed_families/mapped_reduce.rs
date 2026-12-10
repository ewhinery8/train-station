//! Canonical mapped-leaf boundaries shared by F32 moments, norms and products.

use train_station::{NormOptions, ReduceOptions, VarOptions};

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
    "mapped_width_1",
    "mapped_width_63",
    "mapped_width_64",
    "mapped_width_65",
    "mapped_width_1023",
    "mapped_width_1024",
    "mapped_width_1025",
    "mapped_width_3073",
    "mapped_offset",
    "mapped_transposed",
    "mapped_expanded",
    "mapped_team_rows",
    "mapped_team_blocks",
    "mapped_nonfinite",
    "mapped_signed_zero",
    "mapped_subnormal",
    "mapped_multi_axis",
    "n10_mapped_heap_rank",
    "n10_mapped_large_empty",
];

pub(super) fn cases(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut fixtures = Vec::new();
    for width in [1, 63, 64, 65, 1023, 1024, 1025, 3073] {
        fixtures.push((
            format!("mapped_width_{width}"),
            packed_one("input", &[3, width], &values(family, 3 * width))?,
        ));
    }

    fixtures.push(("mapped_offset".into(), offset(family)?));
    fixtures.push(("mapped_transposed".into(), transposed(family)?));
    fixtures.push(("mapped_expanded".into(), expanded(family)?));

    for (name, shape) in [
        ("mapped_team_rows", vec![1024, 65]),
        ("mapped_team_blocks", vec![65_537]),
    ] {
        fixtures.push((
            name.into(),
            packed_one("input", &shape, &values(family, shape.iter().product()))?,
        ));
    }

    for (name, value) in [
        ("mapped_nonfinite", f32::NAN),
        ("mapped_signed_zero", -0.0),
        ("mapped_subnormal", f32::from_bits(1)),
    ] {
        let mut lane = vec![1.0; 65];
        lane[64] = value;
        fixtures.push((name.into(), packed_one("input", &[65], &lane)?));
    }

    if family == "product" {
        fixtures.push((
            "mapped_overflow".into(),
            packed_one("input", &[65], &[4.0; 65])?,
        ));
    }

    let mut cases = build(contract, (family, path), fixtures);
    for (name, shape, dims, seed) in [
        (
            "n10_mapped_heap_rank",
            vec![2, 1, 2, 1, 2, 1, 2, 1, 2],
            vec![0, 4, -1],
            vec![-0.5, 1.5, 0.0, -1.0],
        ),
        (
            "n10_mapped_large_empty",
            vec![1 << 30, 1 << 30, 0],
            vec![0, 1],
            vec![],
        ),
    ] {
        let fixture = packed_one("input", &shape, &values(family, shape.iter().product()))?;
        let attributes = attributes(family, &dims);
        cases.push(make_case(
            contract,
            (family, path, name),
            &fixture,
            attributes.clone(),
        ));
        cases.push(order_case(
            contract,
            (family, path, name),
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

    let fixture = packed_one("input", &[2, 3, 65], &values(family, 390))?;
    cases.push(make_case(
        contract,
        (family, path, "mapped_multi_axis"),
        &fixture,
        attributes(family, &[-3, -1]),
    ));

    if family == "norm" {
        let fixture = packed_one("input", &[3, 65], &values(family, 195))?;
        let attributes = NormOptions::new(3.0, Some(Box::new([-1])), false).encode();
        cases.push(make_case(
            contract,
            (family, path, "mapped_p3"),
            &fixture,
            attributes,
        ));
    }

    Ok(cases)
}

fn build(
    contract: OperationContract,
    (family, path): (&str, &str),
    fixtures: Vec<(String, Fixture)>,
) -> Vec<SeedCase> {
    let attributes = attributes(family, &[-1]);
    fixtures
        .into_iter()
        .map(|(scenario, fixture)| {
            make_case(
                contract,
                (family, path, &scenario),
                &fixture,
                attributes.clone(),
            )
        })
        .collect()
}

fn attributes(family: &str, dims: &[isize]) -> Vec<u8> {
    match family {
        "var" | "std" => VarOptions::new(dims.to_vec(), false, 0).encode(),
        "norm" => NormOptions::new(2.0, Some(dims.to_vec().into_boxed_slice()), false).encode(),
        _ => ReduceOptions::new(dims.to_vec(), false).encode(),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_case(
    contract: OperationContract,
    names: (&str, &str, &str),
    fixture: &Fixture,
    attributes: Vec<u8>,
) -> SeedCase {
    order_case(
        contract,
        names,
        spec(
            fixture,
            (attributes, 0, None, false),
            (CHECKS, EquivalenceKind::Direct),
        ),
    )
}

fn values(family: &str, count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            if family == "product" {
                if index.is_multiple_of(7) { -1.0 } else { 1.0 }
            } else {
                (index % 13) as f32 * 0.25 - 1.5
            }
        })
        .collect()
}

fn offset(family: &str) -> Result<Fixture, ValidationError> {
    let (base, _) = packed(
        "input",
        (&[67], &values(family, 67)),
        (false, ViewRecipe::Identity),
    )?;
    Ok(view(
        base,
        vec![65],
        vec![4],
        4,
        ViewRecipe::Slice {
            dim: 0,
            start: 1,
            end: 66,
        },
    ))
}

fn transposed(family: &str) -> Result<Fixture, ValidationError> {
    let (base, _) = packed(
        "input",
        (&[65, 3], &values(family, 195)),
        (false, ViewRecipe::Identity),
    )?;
    Ok(view(
        base,
        vec![3, 65],
        vec![4, 12],
        0,
        ViewRecipe::Transpose { dim0: 0, dim1: 1 },
    ))
}

fn expanded(family: &str) -> Result<Fixture, ValidationError> {
    let (base, _) = packed(
        "input",
        (&[3, 1], &values(family, 3)),
        (false, ViewRecipe::Identity),
    )?;
    Ok(view(
        base,
        vec![3, 65],
        vec![4, 0],
        0,
        ViewRecipe::Expand { shape: vec![3, 65] },
    ))
}

#[allow(clippy::too_many_arguments)]
fn view(
    base: crate::StorageBase,
    shape: Vec<usize>,
    byte_strides: Vec<isize>,
    byte_offset: usize,
    view_recipe: ViewRecipe,
) -> Fixture {
    let tensor = FixtureTensor::new(
        "input",
        TensorLayout {
            shape,
            byte_strides,
            byte_offset,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: None,
            view_recipe,
        },
    );
    Fixture::new(vec![base], vec![tensor])
}
