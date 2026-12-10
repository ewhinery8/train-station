//! Stored-precision extrema fixtures shared by F64 and the two half encodings.

use train_station::{Bf16, ErrorKind, F16};

use super::{FORWARD, VJP, attrs};
use crate::correctness::cases::SeedCase;
use crate::correctness::oracle::extrema::full_zero_divergence;
use crate::correctness::shipping::{ERROR_CHECKS, VALUES_ONLY};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::{
    Fixture, FixtureTensor, OperationContract, StorageBase, TensorIdentity, TensorLayout,
    ViewRecipe,
};

const WIDTHS: &[usize] = &[1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33];
const SCENARIOS: &[&str] = &[
    "singleton",
    "duplicates",
    "signed_zero",
    "all_nan",
    "nan_inf",
    "precision",
    "subnormal",
    "keepdim",
    "independent_rows",
    "offset",
    "transposed",
    "team_rows",
    "team_row",
    "empty_domain",
    "zero_output",
    "n10_heap_rank",
    "n10_large_empty",
];

/// The paired `min(dim)`/`max(dim)` overloads and the full `min()`/`max()` overloads.
fn is_overload(base: &str) -> bool {
    matches!(base, "min_dim" | "max_dim" | "min_all" | "max_all")
}

/// The full overloads take no attributes and reduce every axis to one element.
fn is_full(base: &str) -> bool {
    matches!(base, "min_all" | "max_all")
}

/// Whether the operation records a gradient edge to its input.
fn differentiable(base: &str) -> bool {
    matches!(base, "min" | "max") || is_overload(base)
}

fn scenarios(base: &str) -> Vec<String> {
    let mut names: Vec<_> = WIDTHS
        .iter()
        .map(|width| format!("width_{width}"))
        .collect();
    // A full reduction has no keepdim, and an empty input has no element to select.
    names.extend(
        SCENARIOS
            .iter()
            .filter(|name| {
                !(is_full(base) && matches!(**name, "keepdim" | "zero_output" | "n10_large_empty"))
            })
            .map(|name| (*name).to_string()),
    );

    if matches!(base, "min" | "max") {
        names.push("multi_axis".into());
    }

    names
}

fn checks(scenario: &str, order: u32) -> &'static [CheckKind] {
    match (scenario, order) {
        ("empty_domain", _) => ERROR_CHECKS,
        ("zero_output" | "n10_large_empty", _) => VALUES_ONLY,
        (_, 0) => FORWARD,
        _ => VJP,
    }
}

fn orders(base: &str, scenario: &str) -> &'static [u32] {
    if differentiable(base)
        && !matches!(scenario, "empty_domain" | "zero_output" | "n10_large_empty")
    {
        &[0, 1]
    } else {
        &[0]
    }
}

/// The family of `base` for `dtype`: the overloads name F32 without a suffix.
fn family_name(base: &str, dtype: &str) -> String {
    if dtype == "f32" {
        base.to_string()
    } else {
        format!("{base}_{dtype}")
    }
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    let typed = ["min", "max", "argmin", "argmax"]
        .into_iter()
        .flat_map(|base| ["f64", "f16", "bf16"].map(|dtype| (base, dtype)));

    let overloads = ["min_dim", "max_dim", "min_all", "max_all"]
        .into_iter()
        .flat_map(|base| ["f32", "f64", "f16", "bf16"].map(|dtype| (base, dtype)));
    let mut rows = Vec::new();
    for (base, dtype) in typed.chain(overloads) {
        let family = family_name(base, dtype);
        let path = format!("{base}_cpu_scalar");
        for scenario in scenarios(base) {
            for &order in orders(base, &scenario) {
                rows.push(obligation(
                    (&family, order, &path, &scenario, dtype),
                    checks(&scenario, order),
                ));
            }
        }
    }

    rows
}

pub(in crate::correctness) fn cases(
    contract: OperationContract,
    identity: (&str, &str, &'static str),
) -> Vec<SeedCase> {
    let (base, family, dtype) = identity;
    let path = format!("{base}_cpu_scalar");
    let mut cases = Vec::new();
    for scenario in scenarios(base) {
        let body = fixture(&scenario, dtype);
        for &order in orders(base, &scenario) {
            let checks = checks(&scenario, order);
            let obligation = obligation((family, order, &path, &scenario, dtype), checks);
            let expected_error = scenario == "empty_domain";
            cases.push(SeedCase {
                case_id: format!("{family}-{scenario}-{order}"),
                family: family.to_string(),
                path: path.clone(),
                contract,
                fixture: body.fixture.clone(),
                attributes: if is_full(base) {
                    Vec::new()
                } else {
                    attrs(&body.dims, body.keepdim)
                },
                scenario: scenario.clone(),
                obligation_ids: vec![obligation.id().to_string()],
                derivative_order: order,
                expected_error,
                expected_error_kind: expected_error.then_some(ErrorKind::Execution),
                seed: None,
                seed_wide: (order == 1).then(|| {
                    (0..if is_full(base) { 1 } else { body.outputs })
                        .map(|index| ((index % 9) as f64 - 4.0) * 0.375)
                        .collect()
                }),
                force_path: None,
                checks: checks.to_vec(),
                equivalence: if full_zero_divergence(family, &scenario, order) {
                    EquivalenceKind::WorkspaceDivergence.as_str()
                } else {
                    "direct"
                },
                gap: false,
            });
        }
    }

    cases
}

fn obligation(
    identity: (&str, u32, &str, &str, &'static str),
    checks: &'static [CheckKind],
) -> LedgerRow {
    let divergence = full_zero_divergence(identity.0, identity.3, identity.1);
    LedgerRow::new_typed(
        identity,
        if divergence {
            ObligationKind::WorkspaceDivergence
        } else {
            ObligationKind::SupportedDomain
        },
        (
            if divergence {
                ReferenceNote::NormalizedOracle
            } else {
                ReferenceNote::Available
            },
            checks,
        ),
    )
}

#[derive(Debug)]
struct Body {
    fixture: Fixture,
    dims: Vec<isize>,
    keepdim: bool,
    outputs: usize,
}

fn fixture(scenario: &str, dtype: &'static str) -> Body {
    let (shape, axis, outputs) = match scenario {
        "singleton" => (vec![3, 1], -1, 3),
        "independent_rows" | "transposed" | "offset" => (vec![17, 19], 0, 19),
        "team_rows" => (vec![17, 32_769], 0, 32_769),
        "team_row" => (vec![131_073], 0, 1),
        "empty_domain" => (vec![0, 3], 0, 3),
        "zero_output" => (vec![2, 0], 0, 0),
        "n10_heap_rank" => (vec![2, 1, 1, 1, 1, 1, 1, 1, 2], -1, 2),
        "n10_large_empty" => (vec![1 << 30, 1 << 30, 0], 0, 0),
        "multi_axis" => (vec![2, 3, 5], 0, 3),
        name if name.starts_with("width_") => {
            let width = name[6..].parse::<usize>().expect("declared width");
            (vec![3, width], -1, 3)
        }
        _ => (vec![3, 17], -1, 3),
    };
    let storage_shape = if scenario == "offset" {
        vec![17, 21]
    } else {
        shape.clone()
    };
    let count = storage_shape.iter().product();
    let mut values: Vec<_> = (0..count)
        .map(|index| ((index * 7 % 19) as f64 - 9.0) * 0.25)
        .collect();
    let width = *shape.last().unwrap_or(&1);
    fill_special(&mut values, scenario, (width, dtype));
    let mut fixture = packed(&storage_shape, &values, dtype);
    let element_width = element_bytes(dtype);
    if scenario == "offset" {
        let tensor = view(
            (&[17, 19], &[21 * element_width, element_width]),
            element_width as usize,
            ViewRecipe::Slice {
                dim: 1,
                start: 1,
                end: 20,
            },
        );
        fixture = Fixture::new(fixture.bases().to_vec(), vec![tensor]);
    } else if scenario == "transposed" {
        let tensor = view(
            (&[19, 17], &[element_width, 19 * element_width]),
            0,
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        );
        fixture = Fixture::new(fixture.bases().to_vec(), vec![tensor]);
    }

    Body {
        fixture,
        dims: if scenario == "multi_axis" {
            vec![0, 2]
        } else if scenario == "transposed" {
            vec![-1]
        } else {
            vec![axis]
        },
        keepdim: scenario == "keepdim",
        outputs,
    }
}

fn fill_special(values: &mut [f64], scenario: &str, encoding: (usize, &str)) {
    let (width, dtype) = encoding;
    if scenario == "all_nan" {
        values.fill(f64::NAN);
    } else if scenario == "signed_zero" {
        for (index, value) in values.iter_mut().enumerate() {
            *value = if index.is_multiple_of(2) { -0.0 } else { 0.0 };
        }
    } else if scenario == "duplicates" {
        for row in values.chunks_mut(width) {
            row.fill(1.0);
            row[0] = -2.0;
            row[7] = -2.0;
            row[8] = 3.0;
            row[16] = 3.0;
        }
    } else if scenario == "nan_inf" {
        for row in values.chunks_mut(width) {
            row[0] = f64::NEG_INFINITY;
            row[7] = f64::INFINITY;
            row[16] = f64::NAN;
        }
    } else if scenario == "precision" {
        // F64 rows expose F32 narrowing; half rows use adjacent stored values.
        let increment = match dtype {
            "f64" => 2.0f64.powi(-40),
            "f32" => 2.0f64.powi(-23),
            "f16" => 2.0f64.powi(-10),
            _ => 2.0f64.powi(-7),
        };
        for (index, value) in values.iter_mut().enumerate() {
            *value = 1.0 + (index % width) as f64 * increment;
        }
    } else if scenario == "subnormal" {
        let tiny = match dtype {
            "f64" => f64::from_bits(1),
            "f32" => f64::from(f32::from_bits(1)),
            "f16" => 2.0f64.powi(-24),
            _ => 2.0f64.powi(-133),
        };
        for (index, value) in values.iter_mut().enumerate() {
            *value = ((index % 5) as f64 - 2.0) * tiny;
        }
    }
}

/// Bytes of one stored element.
fn element_bytes(dtype: &str) -> isize {
    match dtype {
        "f64" => 8,
        "f32" => 4,
        _ => 2,
    }
}

fn packed(shape: &[usize], values: &[f64], dtype: &'static str) -> Fixture {
    let width = element_bytes(dtype) as usize;
    let mut bytes = Vec::with_capacity(values.len() * width);
    for &value in values {
        match dtype {
            "f64" => bytes.extend_from_slice(&value.to_le_bytes()),
            "f32" => bytes.extend_from_slice(&(value as f32).to_le_bytes()),
            "f16" => bytes.extend_from_slice(&F16::from_f32(value as f32).to_bits().to_le_bytes()),
            "bf16" => {
                bytes.extend_from_slice(&Bf16::from_f32(value as f32).to_bits().to_le_bytes())
            }
            _ => unreachable!("declared real dtype"),
        }
    }

    let mut stride = width as isize;
    let mut strides = vec![stride; shape.len()];
    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis] as isize;
    }

    Fixture::new(
        vec![StorageBase::typed("input", dtype, (shape.to_vec(), bytes))],
        vec![view((shape, &strides), 0, ViewRecipe::Identity)],
    )
}

fn view(layout: (&[usize], &[isize]), offset: usize, recipe: ViewRecipe) -> FixtureTensor {
    let (shape, strides) = layout;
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
