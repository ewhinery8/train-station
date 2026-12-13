//! Focused seeds for norm, moments, log-sum-exp, and scans.

use train_station::ops::AxisKeep;
use train_station::{NormOptions, VarOptions};

use super::spec;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::order_case;
use crate::correctness::seed_graphs::{column_slice_unary, packed_one};
use crate::correctness::{CheckKind, FORWARD_VALUES};
use crate::{Fixture, OperationContract, ValidationError};

const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
const VJP: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];
const VJP_FD: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::FiniteDifference,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];

pub(in crate::correctness) fn stats_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<crate::correctness::cases::SeedCase>, ValidationError> {
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let fixture = packed_one("input", &[2, 3], &values)?;
    let axis = attrs(family, -1, false);
    let mut cases = vec![row(
        contract,
        (family, path, "axis"),
        &fixture,
        &axis,
        (0, None, false, FORWARD),
    )];
    let same_shape = matches!(family, "log_softmax" | "cumsum" | "cumprod");
    let axis_seed = if same_shape {
        vec![0.5, -1.0, 0.25, -0.5, 1.0, -0.25]
    } else {
        vec![0.5, -1.0]
    };
    cases.push(row(
        contract,
        (family, path, "axis"),
        &fixture,
        &axis,
        (1, Some(axis_seed), false, VJP_FD),
    ));

    let kept = attrs(family, -1, true);
    cases.push(row(
        contract,
        (family, path, "keepdim"),
        &fixture,
        &kept,
        (0, None, false, FORWARD),
    ));

    let empty = packed_one("input", &[0, 3], &[])?;
    let empty_attr = attrs(family, 0, false);

    let empty_checks = if family == "logsumexp" {
        FORWARD_VALUES
    } else {
        FORWARD
    };
    cases.push(row(
        contract,
        (family, path, "empty_domain"),
        &empty,
        &empty_attr,
        (0, None, false, empty_checks),
    ));

    let zero_out = packed_one("input", &[2, 0], &[])?;
    cases.push(row(
        contract,
        (family, path, "zero_output"),
        &zero_out,
        &empty_attr,
        (0, None, false, FORWARD_VALUES),
    ));

    let strided = column_slice_unary("input")?;
    cases.push(row(
        contract,
        (family, path, "strided"),
        &strided,
        &axis,
        (0, None, false, FORWARD),
    ));

    let strided_seed = if same_shape {
        (0..24).map(|index| ((index % 5) as f32) - 2.0).collect()
    } else {
        vec![0.5, -1.0, 0.25]
    };
    cases.push(row(
        contract,
        (family, path, "strided_seed"),
        &strided,
        &axis,
        (1, Some(strided_seed), false, VJP),
    ));

    let large_values: Vec<f32> = (0..4 * 64)
        .map(|index| ((index % 5) as f32) - 2.0)
        .collect();
    let large = packed_one("input", &[4, 64], &large_values)?;
    cases.push(row(
        contract,
        (family, path, "large"),
        &large,
        &axis,
        (0, None, false, FORWARD),
    ));

    extra(contract, family, path, &mut cases)?;

    if matches!(family, "var" | "std" | "norm") {
        cases.extend(super::mapped_reduce::cases(contract, family, path)?);
    }

    if matches!(family, "cumsum" | "cumprod") {
        cases.extend(super::scan_lanes::cases(contract, family, path)?);
    }

    Ok(cases)
}

type Cases = Vec<crate::correctness::cases::SeedCase>;

/// Row builder for one family: names the family and path once.
struct Rows<'a> {
    contract: OperationContract,
    family: &'a str,
    path: &'a str,
    cases: &'a mut Cases,
}

impl Rows<'_> {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        scenario: &str,
        fixture: &Fixture,
        attributes: &[u8],
        body: (u32, Option<Vec<f32>>, bool, &'static [CheckKind]),
    ) {
        let names = (self.family, self.path, scenario);
        self.cases
            .push(row(self.contract, names, fixture, attributes, body));
    }

    #[allow(clippy::too_many_arguments)]
    fn add_error(&mut self, scenario: &str, fixture: &Fixture, attributes: &[u8]) {
        let names = (self.family, self.path, scenario);
        let body = (0, None, true, &[CheckKind::ExpectedError][..]);
        let mut failed = row(self.contract, names, fixture, attributes, body);
        failed.expected_error_kind = Some(train_station::ErrorKind::Execution);
        self.cases.push(failed);
    }

    /// One-axis lane at `order`, forward only, or backward with `seed`.
    #[allow(clippy::too_many_arguments)]
    fn norm(
        &mut self,
        scenario: &str,
        (lane, order): (&[f32], f32),
        seed: Option<f32>,
    ) -> Result<(), ValidationError> {
        let fixture = packed_one("input", &[lane.len()], lane)?;
        let attributes = norm_bytes(order, &[0], false);

        let body = match seed {
            Some(value) => (1, Some(vec![value]), false, VJP),
            None => (0, None, false, FORWARD),
        };
        self.add(scenario, &fixture, &attributes, body);

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn extra(
    contract: OperationContract,
    family: &str,
    path: &str,
    cases: &mut Cases,
) -> Result<(), ValidationError> {
    let mut rows = Rows {
        contract,
        family,
        path,
        cases,
    };
    match family {
        "norm" => {
            norm_forward_rows(&mut rows)?;
            norm_gradient_rows(&mut rows)
        }
        "logsumexp" => logsumexp_rows(&mut rows),
        "log_softmax" => log_softmax_rows(&mut rows),
        "var" => {
            let offset = packed_one("input", &[3], &[1.0e6, 1.0e6 + 1.0, 1.0e6 + 2.0])?;
            let attributes = var_bytes(&[0], false, 0);
            rows.add(
                "large_offset",
                &offset,
                &attributes,
                (0, None, false, FORWARD),
            );

            Ok(())
        }
        "cumprod" => cumprod_rows(&mut rows),
        _ => Ok(()),
    }
}

fn norm_forward_rows(rows: &mut Rows<'_>) -> Result<(), ValidationError> {
    let mixed = [1.0, -2.0, 0.0, 3.0];
    for (scenario, order) in [
        ("p0", 0.0),
        ("pinf", f32::INFINITY),
        ("pninf", f32::NEG_INFINITY),
        ("p3", 3.0),
    ] {
        rows.norm(scenario, (&mixed, order), None)?;
    }

    for (scenario, lane) in [
        ("nan_first", [f32::NAN, 0.0]),
        ("nan_last", [0.0, f32::NAN]),
    ] {
        rows.norm(scenario, (&lane, -1.0), None)?;
    }

    for (scenario, order) in [
        ("empty_negative", -1.0),
        ("empty_positive_inf", f32::INFINITY),
    ] {
        let empty = packed_one("input", &[0, 2], &[])?;
        rows.add_error(scenario, &empty, &norm_bytes(order, &[0], false));
    }

    Ok(())
}

/// Boundary and nonfinite VJPs, each compared with LibTorch `norm_backward`.
fn norm_gradient_rows(rows: &mut Rows<'_>) -> Result<(), ValidationError> {
    let inf = f32::INFINITY;
    let table: [(&str, &[f32], f32, f32); 12] = [
        ("zero_vector", &[0.0, 0.0, 0.0], 2.0, 1.0),
        ("negative_zero", &[-0.0, 2.0], -1.0, 1.0),
        ("p1_zero", &[0.0, 0.0], 1.0, 5.0),
        ("fractional", &[1.0, 4.0], 0.5, 2.0),
        ("inf_tie", &[1.0, -1.0, 0.5], inf, 3.0),
        ("ninf_tie", &[0.2, -0.2, 1.0], f32::NEG_INFINITY, 4.0),
        ("inf_lane_pinf", &[1.0, inf], inf, 1.0),
        ("inf_lane_p2", &[1.0, inf], 2.0, 1.0),
        ("inf_lane_p3", &[1.0, inf], 3.0, 1.0),
        ("nan_lane_pinf", &[1.0, f32::NAN], inf, 1.0),
        ("nan_lane_p1", &[1.0, f32::NAN], 1.0, 1.0),
        ("zero_vector_seed_inf", &[0.0, 0.0], 2.0, inf),
    ];
    for (scenario, lane, order, seed) in table {
        rows.norm(scenario, (lane, order), Some(seed))?;
    }

    // The f32 sum of squares overflows, so the published norm is Inf and the
    // gradient 0 (LibTorch too), although the mathematical norm is finite.
    let overflow = [1.0e30, 1.0e30];
    rows.norm("overflow_p2", (&overflow, 2.0), None)?;
    rows.norm("overflow_p2_vjp", (&overflow, 2.0), Some(1.0))
}

fn logsumexp_rows(rows: &mut Rows<'_>) -> Result<(), ValidationError> {
    for (scenario, values) in [
        ("positive_inf", [1.0, f32::INFINITY]),
        ("all_neg_inf", [f32::NEG_INFINITY, f32::NEG_INFINITY]),
        ("nan_row", [f32::NAN, 1.0]),
        ("large_offset", [1.0e8, 1.0e8]),
        ("large_negative", [-1.0e8, -1.0e8]),
    ] {
        let lane = packed_one("input", &[2], &values)?;
        let attributes = attrs("logsumexp", 0, false);
        rows.add(scenario, &lane, &attributes, (0, None, false, FORWARD));
    }

    let attributes = attrs("logsumexp", 0, false);
    let masked = masked_row()?;
    rows.add(
        "masked_blocks",
        &masked,
        &attributes,
        (0, None, false, FORWARD),
    );
    rows.add(
        "masked_blocks_vjp",
        &masked,
        &attributes,
        (1, Some(vec![1.0]), false, VJP),
    );

    Ok(())
}

fn log_softmax_rows(rows: &mut Rows<'_>) -> Result<(), ValidationError> {
    for (scenario, values, seed) in [
        ("large_offset", [1.0e8, 1.0e8], Some(vec![1.0, 0.0])),
        ("large_negative", [-1.0e8, -1.0e8], None),
    ] {
        let lane = packed_one("input", &[2], &values)?;
        let order = u32::from(seed.is_some());
        let checks = if order == 1 { VJP } else { FORWARD };
        rows.add(
            scenario,
            &lane,
            &(0i64).to_le_bytes(),
            (order, seed, false, checks),
        );
    }

    let seed = (0..MASKED_LEN)
        .map(|index| (index % 7) as f32 - 3.0)
        .collect();
    let masked = masked_row()?;
    let dim = (0i64).to_le_bytes();
    rows.add("masked_blocks", &masked, &dim, (0, None, false, FORWARD));
    rows.add(
        "masked_blocks_vjp",
        &masked,
        &dim,
        (1, Some(seed), false, VJP),
    );

    Ok(())
}

const MASKED_LEN: usize = 3072;

/// Three canonical blocks, two finite elements: a whole `-Inf` block sits beside finite ones.
fn masked_row() -> Result<Fixture, ValidationError> {
    let mut values = vec![f32::NEG_INFINITY; MASKED_LEN];
    values[1030] = 2.0;
    values[2500] = 1.0;
    packed_one("input", &[MASKED_LEN], &values)
}

fn cumprod_rows(rows: &mut Rows<'_>) -> Result<(), ValidationError> {
    for (scenario, values) in [
        ("one_zero", [2.0, 0.0, 3.0, 4.0]),
        ("many_zeros", [2.0, 0.0, 3.0, 0.0]),
    ] {
        let lane = packed_one("input", &[4], &values)?;
        let body = (1, Some(vec![1.0; 4]), false, VJP);
        rows.add(scenario, &lane, &(-1i64).to_le_bytes(), body);
    }
    Ok(())
}

fn attrs(family: &str, dim: isize, keepdim: bool) -> Vec<u8> {
    match family {
        "norm" => norm_bytes(2.0, &[dim], keepdim),
        "var" | "std" => var_bytes(&[dim], keepdim, 1),
        "logsumexp" => AxisKeep::new(dim, keepdim).encode().to_vec(),
        _ => (dim as i64).to_le_bytes().to_vec(),
    }
}

fn norm_bytes(order: f32, dims: &[isize], keepdim: bool) -> Vec<u8> {
    let stored = if dims.is_empty() {
        None
    } else {
        Some(dims.to_vec().into_boxed_slice())
    };
    NormOptions::new(order, stored, keepdim).encode()
}

fn var_bytes(dims: &[isize], keepdim: bool, correction: usize) -> Vec<u8> {
    VarOptions::new(dims.to_vec(), keepdim, correction).encode()
}

#[allow(clippy::too_many_arguments)]
fn row(
    contract: OperationContract,
    names: (&str, &str, &str),
    fixture: &Fixture,
    attributes: &[u8],
    body: (u32, Option<Vec<f32>>, bool, &'static [CheckKind]),
) -> crate::correctness::cases::SeedCase {
    let (family, path, scenario) = names;
    let (order, seed, expected_error, checks) = body;
    let mut case = order_case(
        contract,
        (family, path, scenario),
        spec(
            fixture,
            (attributes.to_vec(), order, seed, expected_error),
            (checks, EquivalenceKind::Direct),
        ),
    );
    if expected_error {
        case.expected_error_kind = Some(train_station::ErrorKind::Shape);
    }

    case
}
