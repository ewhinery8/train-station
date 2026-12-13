//! Typed scan cases: exact dyadic prefixes, signed seeded Jacobians and carry boundaries.

use crate::contract::{
    CumProdBf16Validation, CumProdF16Validation, CumProdF64Validation, CumSumBf16Validation,
    CumSumF16Validation, CumSumF64Validation,
};
use crate::correctness::cases::SeedCase;
use crate::correctness::oracle::typed_scan::{encode_values, width};
use crate::correctness::shipping::{FORWARD_CHECKS, VJP_CHECKS, supported_typed};
use crate::correctness::{CheckKind, LedgerRow};
use crate::{
    Fixture, FixtureTensor, OperationContract, StorageBase, TensorIdentity, TensorLayout,
    ValidationOperation, ViewRecipe,
};

fn contract(base: &str, dtype: &str) -> OperationContract {
    match (base, dtype) {
        ("cumsum", "f64") => CumSumF64Validation::contract(),
        ("cumsum", "f16") => CumSumF16Validation::contract(),
        ("cumsum", _) => CumSumBf16Validation::contract(),
        (_, "f64") => CumProdF64Validation::contract(),
        (_, "f16") => CumProdF16Validation::contract(),
        _ => CumProdBf16Validation::contract(),
    }
}

fn checks(order: u32) -> &'static [CheckKind] {
    if order == 0 {
        FORWARD_CHECKS
    } else {
        VJP_CHECKS
    }
}

fn path(base: &str, dtype: &str) -> String {
    if dtype == "f64" {
        format!("{base}_f64_cpu_scalar")
    } else {
        format!("{base}_cpu_scalar")
    }
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    ["cumsum", "cumprod"]
        .into_iter()
        .flat_map(cases)
        .map(|case| {
            let dtype = match case.family.rsplit_once('_').expect("typed family").1 {
                "f64" => "f64",
                "f16" => "f16",
                _ => "bf16",
            };
            supported_typed(
                (
                    &case.family,
                    case.derivative_order,
                    &case.path,
                    &case.scenario,
                    dtype,
                ),
                checks(case.derivative_order),
            )
        })
        .collect()
}

pub(in crate::correctness) fn cases(base: &str) -> Vec<SeedCase> {
    if !matches!(base, "cumsum" | "cumprod") {
        return Vec::new();
    }

    let mut result = Vec::new();

    for dtype in ["f64", "f16", "bf16"] {
        let family = format!("{base}_{dtype}");
        let path = path(base, dtype);
        for body in fixtures(base, dtype) {
            for order in 0..=u32::from(body.seed.is_some()) {
                let checks = checks(order);
                let row = supported_typed((&family, order, &path, &body.name, dtype), checks);

                result.push(SeedCase {
                    case_id: format!("{family}-{}-{order}", body.name),
                    family: family.clone(),
                    path: path.clone(),
                    contract: contract(base, dtype),
                    fixture: body.fixture.clone(),
                    attributes: body.axis.to_le_bytes().to_vec(),
                    scenario: body.name.clone(),
                    obligation_ids: vec![row.id().to_string()],
                    derivative_order: order,
                    expected_error: false,
                    expected_error_kind: None,
                    seed: None,
                    seed_wide: (order == 1).then(|| body.seed.clone().expect("seeded fixture")),
                    force_path: None,
                    checks: checks.to_vec(),
                    equivalence: "direct",
                    gap: false,
                });
            }
        }
    }

    result
}

struct Body {
    name: String,
    fixture: Fixture,
    axis: i64,
    seed: Option<Vec<f64>>,
}

fn body(base: &str, dtype: &'static str, name: &str, shape: &[usize], axis: i64) -> Body {
    let values = ordinary(base, shape);

    Body {
        name: name.into(),
        fixture: packed(shape, &values, dtype),
        axis,
        seed: None,
    }
}

fn fixtures(base: &str, dtype: &'static str) -> Vec<Body> {
    let mut result = Vec::new();

    for rows in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
        for extent in [0, 1, 3, 17] {
            let mut row = body(
                base,
                dtype,
                &format!("rows_{rows}_extent_{extent}"),
                &[rows, extent],
                -1,
            );

            if rows == 0 || extent == 0 {
                row.seed = Some(vec![]);
            }
            result.push(row);
        }
    }

    let team_rows = if dtype == "f64" { 2057 } else { 4105 };
    for (name, shape, axis) in [
        ("columns", vec![17, 19], 0),
        ("team_rows", vec![team_rows, 17], -1),
        ("team_columns", vec![17, team_rows], 0),
    ] {
        result.push(body(base, dtype, name, &shape, axis));
    }

    result.push(Body {
        name: "scalar".into(),
        fixture: packed(&[], &[-0.0], dtype),
        axis: 0,
        seed: Some(vec![-0.375]),
    });

    for (name, values) in specials(base, dtype) {
        result.push(Body {
            name: name.into(),
            fixture: packed(&[values.len()], &values, dtype),
            axis: -1,
            seed: None,
        });
    }

    for name in [
        "seeded_rows",
        "seeded_columns",
        "seeded_zero_rows",
        "singleton",
        "precision",
    ] {
        let shape = if name == "singleton" {
            [17, 1]
        } else {
            [17, 17]
        };

        let mut row = body(
            base,
            dtype,
            name,
            &shape,
            if name == "seeded_columns" { 0 } else { -1 },
        );

        if name == "seeded_zero_rows" || name == "precision" {
            let mut values = ordinary(base, &shape);
            if name == "seeded_zero_rows" {
                for (at, value) in values.iter_mut().enumerate() {
                    if at % 17 == (at / 17) % 17 || (at / 17).is_multiple_of(2) && at % 17 == 16 {
                        *value = 0.0;
                    }
                }
            } else {
                let increment = match dtype {
                    "f64" => 2f64.powi(-40),
                    "f16" => 2f64.powi(-10),
                    _ => 2f64.powi(-7),
                };

                values.fill(if base == "cumsum" { 0.0 } else { 1.0 });

                for chunk in values.chunks_mut(17) {
                    chunk[0] = 1.0 + increment;
                }
            }

            row.fixture = packed(&shape, &values, dtype);
        }

        row.seed = Some(seeds(base, &row.fixture, row.axis));
        result.push(row);
    }

    for name in ["transposed", "offset", "expanded", "reversed"] {
        let mut row = body(base, dtype, name, &[17, 19], 0);
        row.fixture = viewed(base, dtype, name);
        row.axis = if name == "transposed" { -1 } else { 0 };

        // Broadcast and negative-stride gradients have separate reduction/order contracts.
        if matches!(name, "transposed" | "offset") {
            row.seed = Some(seeds(base, &row.fixture, row.axis));
        }
        result.push(row);
    }

    result
}

fn ordinary(base: &str, shape: &[usize]) -> Vec<f64> {
    let extent = shape.last().copied().unwrap_or(1);

    (0..shape.iter().product())
        .map(|index| {
            if base == "cumprod" {
                [1.0, -2.0, 0.5, -1.0][(index / extent + index % extent) % 4]
            } else {
                ((index % extent * 3) % 13) as f64 * 0.25 - 1.5
            }
        })
        .collect()
}

fn specials(base: &str, dtype: &str) -> Vec<(&'static str, Vec<f64>)> {
    let tiny = match dtype {
        "f64" => f64::from_bits(1),
        "f16" => 2f64.powi(-24),
        _ => 2f64.powi(-133),
    };
    let maximum = match dtype {
        "f64" => f64::MAX,
        "f16" => 65504.0,
        _ => super::decode(0x7f7f, true),
    };

    vec![
        ("signed_zero", vec![-0.0, -0.0, 0.0, -1.0]),
        (
            "subnormal",
            if base == "cumsum" {
                vec![tiny, -tiny, tiny, tiny]
            } else {
                vec![tiny, 1.0, 2.0, 0.5]
            },
        ),
        (
            "overflow",
            if base == "cumsum" {
                vec![maximum, maximum, -maximum, 1.0]
            } else {
                vec![maximum, 2.0, 0.5, 0.5]
            },
        ),
        (
            "underflow",
            if base == "cumsum" {
                vec![tiny, tiny, -tiny, tiny]
            } else {
                vec![tiny, 0.5, 2.0, 1.0]
            },
        ),
        (
            "carry_recovery",
            if base == "cumsum" {
                let large = if dtype == "f16" { 2048.0 } else { 256.0 };
                vec![large, 1.0, -large, 1.0]
            } else {
                vec![tiny, 0.5, 2.0, 2.0]
            },
        ),
        (
            "nan_inf",
            vec![1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN],
        ),
    ]
}

fn packed(shape: &[usize], values: &[f64], dtype: &'static str) -> Fixture {
    let mut stride = width(dtype) as isize;
    let mut strides = vec![stride; shape.len()];

    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis] as isize;
    }

    Fixture::new(
        vec![StorageBase::typed(
            "input",
            dtype,
            (shape.to_vec(), encode_values(values, dtype)),
        )],
        vec![view(shape, &strides, 0, ViewRecipe::Identity)],
    )
}

fn view(shape: &[usize], strides: &[isize], offset: usize, recipe: ViewRecipe) -> FixtureTensor {
    FixtureTensor::new(
        "input",
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides.to_vec(),
            byte_offset: offset,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: Some("leaf-input".into()),
            view_recipe: recipe,
        },
    )
}

fn viewed(base: &str, dtype: &'static str, name: &str) -> Fixture {
    let element = width(dtype) as isize;
    let shape = if name == "offset" {
        [17, 21]
    } else if name == "expanded" {
        [1, 19]
    } else {
        [17, 19]
    };

    let packed = packed(&shape, &ordinary(base, &shape), dtype);
    let tensor = match name {
        "transposed" => view(
            &[19, 17],
            &[element, 19 * element],
            0,
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        ),
        "offset" => view(
            &[17, 19],
            &[21 * element, element],
            element as usize,
            ViewRecipe::Slice {
                dim: 1,
                start: 1,
                end: 20,
            },
        ),
        "expanded" => view(
            &[17, 19],
            &[0, element],
            0,
            ViewRecipe::Expand {
                shape: vec![17, 19],
            },
        ),
        _ => view(
            &[17, 19],
            &[-19 * element, element],
            (16 * 19 * element) as usize,
            ViewRecipe::Reverse { dim: 0 },
        ),
    };

    Fixture::new(packed.bases().to_vec(), vec![tensor])
}

fn seeds(base: &str, fixture: &Fixture, axis: i64) -> Vec<f64> {
    crate::correctness::oracle::typed_scan::dyadic_seeds(base, fixture, axis)
}
