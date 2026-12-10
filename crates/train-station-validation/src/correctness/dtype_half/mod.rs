//! Half matrix: independent mathematical codecs and declared F32 arithmetic boundaries.
#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]
use super::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::correctness::cases::SeedCase;
use crate::worker::EncodedTensor;
use crate::{Fixture, ValidationError};

pub(super) const FAMILIES: &[&str] = &[
    "add",
    "sub",
    "mul",
    "div",
    "square",
    "pow",
    "pow_scalar",
    "maximum",
    "minimum",
    "atan2",
    "logaddexp",
    "abs",
    "neg",
    "sign",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "sqrt",
    "rsqrt",
    "reciprocal",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "erf",
    "erfc",
    "sigmoid",
    "silu",
    "relu",
    "gelu",
    "leaky_relu",
    "clamp",
    "sum",
    "sum_dims",
    "product",
    "mean",
    "var",
    "std",
    "norm",
    "logsumexp",
    "softmax",
    "log_softmax",
    "matmul",
    "bmm",
    "linear",
    "layer_norm",
    "rms_norm",
    "scaled_dot_product_attention",
    "cross_entropy",
];
const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const GRADIENT: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];

/// Joins a fixture label and a seed name in a VJP case's scenario string.
const SEED_SEPARATOR: &str = "__vjp_";

fn vjp_scenario(fixture_label: &str, seed_name: &str) -> String {
    format!("{fixture_label}{SEED_SEPARATOR}{seed_name}")
}

/// The fixture label and, for a VJP case, the seed name a scenario string names.
fn split_seed(scenario: &str) -> (&str, Option<&str>) {
    match scenario.rsplit_once(SEED_SEPARATOR) {
        Some((name, seed_name)) => (name, Some(seed_name)),
        None => (scenario, None),
    }
}

pub(in crate::correctness) mod attention;
pub(in crate::correctness) mod cross_entropy;
mod oracle;
pub(super) use oracle::{decode, encode};
use oracle::{product, sum};
mod logsumexp;
pub(in crate::correctness) mod matmul_shapes;
mod moment;
mod norm;
pub(in crate::correctness) mod normalization;
mod reduction_shapes;
pub(in crate::correctness) mod scan;
mod scenario;
mod softmax;
pub(in crate::correctness) mod softmax_reference;
#[cfg(test)]
mod tests;
use scenario::{checks, half_total, matmul, operand, packed, simple};
mod special_rows;
use special_rows::{exp_special, log_special, special};
mod activation;
pub mod arithmetic;
mod arithmetic_cases;
mod attribute_activation;
mod copy_host;
pub(super) mod div_floor_cases;
pub mod equality;
mod equality_cases;
mod floor_half_cases;
mod floor_half_gradient_cases;
pub mod floor_remainder;
mod floor_remainder_cases;
pub mod floor_remainder_half;
mod floor_remainder_half_cases;
mod floor_remainder_half_gradient_cases;
pub mod fmod;
mod fmod_cases;
mod fmod_f64_gradient_cases;
mod inverse_hyper;
mod logical;
pub(super) use logical::{PREFIX as LOGICAL_PREFIX, named as logical_row};
mod mask_reduce;
pub(super) use mask_reduce::{dtype as mask_reduce_dtype, named as mask_reduce_row};
mod pointwise;
pub(in crate::correctness) mod pointwise_reference;
mod power;
pub(in crate::correctness) mod projection;
mod projection_reference;
pub mod quotient;
mod quotient_cases;
pub mod quotient_floor;
mod quotient_gradient_cases;
mod root_trig;
pub(super) use power::compare as compare_power;
mod wide_predicate;
pub(super) use arithmetic_cases::{
    accepted as arithmetic_accepted, forces_path as forces_arithmetic_path,
    is_fixture_case as is_arithmetic_case, named as arithmetic_fixture,
};
pub(super) use copy_host::cases as copy_host_cases;
pub(super) use equality_cases::{forces_path as forces_equality_path, named as equality_fixture};
pub(super) use floor_half_cases::{
    cases as half_div_floor_cases, named as floor_half_fixture,
    result_dtype as floor_half_result_dtype,
};
pub(super) use floor_half_gradient_cases::named as floor_half_gradient_fixture;
pub(super) use floor_remainder_cases::{
    cases as remainder_cases, forces_path as forces_remainder_path, named as remainder_fixture,
    result_dtype as remainder_result_dtype,
};
pub(super) use floor_remainder_half_cases::{
    cases as half_remainder_cases, named as remainder_half_fixture,
    result_dtype as remainder_half_result_dtype,
};
pub(super) use floor_remainder_half_gradient_cases::named as remainder_half_gradient_fixture;
pub(super) use fmod_cases::{
    accepted as fmod_accepted, forces_path as forces_fmod_path, named as fmod_fixture,
};
pub(super) use fmod_f64_gradient_cases::{
    is_case as is_float_fmod_gradient, named as fmod_float_gradient_fixture,
};
pub(super) use quotient_cases::{accepted as quotient_accepted, named as quotient_fixture};
pub(super) use quotient_gradient_cases::named as quotient_gradient_fixture;
pub(super) use wide_predicate::{PREFIX as WIDE_PREDICATE_PREFIX, named as wide_predicate_row};
pub(super) struct Scenario {
    pub name: String,
    pub fixture: Fixture,
    pub output: EncodedTensor,
    pub gradients: Vec<EncodedTensor>,
    pub attributes: Vec<u8>,
    pub seed: Vec<f32>,
    pub brain: bool,
}

mod contract;
use contract::contract;

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    if family == copy_host::FAMILY {
        return copy_host::scenarios();
    }
    if !FAMILIES.contains(&family) {
        return vec![];
    }

    let mut result = Vec::new();
    for brain in [false, true] {
        if family == "cross_entropy" {
            result.extend(cross_entropy::scenarios(brain));
        } else if family == "scaled_dot_product_attention" {
            result.extend(attention::scenarios(brain));
        } else if matches!(family, "layer_norm" | "rms_norm") {
            result.extend(normalization::scenarios(family, brain));
            result.extend(normalization::mixed::scenarios(family, brain));
        } else if matches!(family, "softmax" | "log_softmax") {
            result.extend(softmax::scenarios(family, brain));
        } else if family == "logsumexp" {
            result.extend(logsumexp::scenarios(brain));
        } else if family == "norm" {
            result.extend(norm::scenarios(brain));
        } else if matches!(family, "var" | "std") {
            result.extend(moment::scenarios(family, brain));
        } else if matches!(family, "bmm" | "linear") {
            result.extend(projection::scenarios(family, brain));
        } else if matches!(family, "atan2" | "logaddexp" | "maximum" | "minimum") {
            result.extend(pointwise::scenarios(family, brain));
        } else if matches!(family, "pow" | "pow_scalar") {
            result.extend(power::scenarios(family, brain));
        } else if attribute_activation::FAMILIES.contains(&family) {
            result.extend(attribute_activation::scenarios(family, brain));
        } else if family == "matmul" {
            for k in [0, 1, 65, 257] {
                result.push(matmul(brain, k));
            }
            result.extend(matmul_shapes::scenarios(brain));
        } else {
            if matches!(family, "sum" | "sum_dims" | "mean" | "product") {
                result.extend(reduction_shapes::scenarios(family, brain));
            }

            if family == "mean" {
                let (count, seed) = if brain {
                    (7, f32::from_bits(0x4039f000))
                } else {
                    (3, f32::from_bits(0x406ce7ff))
                };
                let mut scenario = simple(family, brain, count, false);
                scenario.name.push_str("_nonunit_seed");
                scenario.seed = vec![seed];

                // The half output casts this seed before the F32 division.
                let rounded = decode(encode(f64::from(seed), brain), brain) as f32;
                let mut gradient = vec![rounded / count as f32; count + 1];
                gradient[0] = 0.0;
                scenario.gradients = vec![packed(&gradient, &[count + 1], brain, false)];

                result.push(scenario);
            }

            let counts: &[usize] = if family == "rsqrt" || inverse_hyper::whole_blocks(family) {
                &root_trig::RSQRT_COUNTS
            } else {
                &[7, 33, 1025, 4099]
            };

            for &count in counts {
                result.push(simple(family, brain, count, false));
            }

            if matches!(family, "sum" | "sum_dims") {
                result.push(half_total(family, brain, "saturated", vec![1.0; 4096]));
                result.push(half_total(
                    family,
                    brain,
                    "cancelled",
                    vec![2048.0, 1.0, -2048.0],
                ));
            }
            if family == "mean" {
                result.push(half_total(family, brain, "saturated", vec![1.0; 4096]));
            }
            if matches!(family, "add" | "sub" | "mul" | "div") {
                result.push(simple(family, brain, 33, true));
            }
            if matches!(family, "abs" | "neg" | "sign") {
                result.push(special(family, brain));
            }
            if matches!(family, "exp" | "exp2" | "expm1") {
                result.push(exp_special(family, brain));
            }
            if matches!(family, "log" | "log2" | "log10" | "log1p") {
                result.push(log_special(family, brain));
            }
            if root_trig::FAMILIES.contains(&family) {
                result.push(root_trig::special(family, brain));
            }
            if inverse_hyper::FAMILIES.contains(&family) {
                result.push(inverse_hyper::special(family, brain));
            }
            if activation::FAMILIES.contains(&family) {
                result.push(activation::special(family, brain));
            }
        }
    }

    result
}

fn ledger_path(family: &str) -> String {
    if family == "scaled_dot_product_attention" {
        "attention_composition".to_string()
    } else if matches!(family, "layer_norm" | "rms_norm") {
        format!("{family}_cpu_typed")
    } else if family == "pow_scalar" {
        "pow_scalar_float_cpu_scalar".to_string()
    } else {
        format!("{family}_cpu_scalar")
    }
}

fn scenario_checks(family: &str, scenario: &Scenario, order: u32) -> &'static [CheckKind] {
    if family == "norm" {
        norm::checks(scenario, order)
    } else if matmul_shapes::native_zero::is_divergence(family, scenario, order)
        || normalization::native_paths::is_shape_divergence(family, scenario, order)
    {
        crate::correctness::shipping::VJP_CHECKS
    } else {
        checks(family, order)
    }
}

fn ledger(family: &str, scenario: &Scenario, order: u32) -> LedgerRow {
    LedgerRow::new_typed(
        (
            family,
            order,
            &ledger_path(family),
            &scenario.name,
            if scenario.brain { "bf16" } else { "f16" },
        ),
        if (family == "norm" && norm::is_zero_divergence(scenario, order))
            || matmul_shapes::native_zero::is_divergence(family, scenario, order)
            || softmax_reference::is_divergence(scenario, order)
            || attention::is_divergence(family, scenario, order)
            || cross_entropy::native_staging::is_divergence(family, scenario, order)
            || normalization::native_paths::is_divergence(family, scenario, order)
        {
            ObligationKind::WorkspaceDivergence
        } else {
            ObligationKind::SupportedDomain
        },
        (
            if attention::is_divergence(family, scenario, order)
                || matmul_shapes::native_zero::is_divergence(family, scenario, order)
                || cross_entropy::native_staging::is_divergence(family, scenario, order)
                || normalization::native_paths::is_divergence(family, scenario, order)
            {
                ReferenceNote::NormalizedOracle
            } else {
                ReferenceNote::Available
            },
            scenario_checks(family, scenario, order),
        ),
    )
}

pub(super) fn ledger_rows() -> Vec<LedgerRow> {
    let mut rows = copy_host::ledger_rows();
    rows.extend(equality_cases::ledger_rows());
    rows.extend(wide_predicate::ledger_rows());
    rows.extend(logical::ledger_rows());
    rows.extend(mask_reduce::ledger_rows());
    rows.extend(arithmetic_cases::ledger_rows());
    rows.extend(quotient_cases::ledger_rows());
    rows.extend(quotient_gradient_cases::ledger_rows());
    rows.extend(fmod_cases::ledger_rows());
    rows.extend(fmod_f64_gradient_cases::ledger_rows());
    rows.extend(floor_remainder_cases::ledger_rows());
    rows.extend(floor_remainder_half_cases::ledger_rows());
    rows.extend(floor_remainder_half_gradient_cases::ledger_rows());
    rows.extend(div_floor_cases::ledger_rows());
    rows.extend(floor_half_cases::ledger_rows());
    rows.extend(floor_half_gradient_cases::ledger_rows());

    rows.extend(FAMILIES.iter().flat_map(|family| {
        scenarios(family).into_iter().flat_map(move |scenario| {
            let backward = normalization::mixed::has_vjp(&scenario);
            (0..=u32::from(backward)).map(move |order| ledger(family, &scenario, order))
        })
    }));

    rows
}

pub(super) fn cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let mut result = match family {
        "add" => arithmetic_cases::cases(arithmetic::Arithmetic::Add),
        "sub" => arithmetic_cases::cases(arithmetic::Arithmetic::Sub),
        "mul" => arithmetic_cases::cases(arithmetic::Arithmetic::Mul),
        "div" => arithmetic_cases::cases(arithmetic::Arithmetic::Div),
        _ => Vec::new(),
    };

    match family {
        "all" | "any" => return Ok(mask_reduce::cases(family)),
        "logical_and" | "logical_or" | "logical_not" => return Ok(logical::cases(family)),
        "eq" => {
            let mut cases = equality_cases::cases(equality::Comparison::Eq);
            cases.extend(wide_predicate::cases("eq"));

            return Ok(cases);
        }
        "ne" => {
            let mut cases = equality_cases::cases(equality::Comparison::Ne);
            cases.extend(wide_predicate::cases("ne"));

            return Ok(cases);
        }
        "lt" => return Ok(equality_cases::cases(equality::Comparison::Lt)),
        "le" => return Ok(equality_cases::cases(equality::Comparison::Le)),
        "gt" => return Ok(equality_cases::cases(equality::Comparison::Gt)),
        "ge" => return Ok(equality_cases::cases(equality::Comparison::Ge)),
        "isnan" | "isinf" | "isfinite" => return Ok(wide_predicate::cases(family)),
        "div_trunc" => {
            let mut cases = quotient_cases::cases();
            cases.extend(quotient_gradient_cases::cases());

            return Ok(cases);
        }
        "fmod" => {
            let mut cases = fmod_cases::cases();
            cases.extend(fmod_f64_gradient_cases::cases());

            return Ok(cases);
        }
        _ => {}
    }

    for scenario in scenarios(family) {
        let backward = normalization::mixed::has_vjp(&scenario);
        for order in 0..=u32::from(backward) {
            result.push(SeedCase {
                case_id: format!("{family}-{}-{order}", scenario.name),
                family: family.to_string(),
                path: ledger_path(family),
                contract: contract(family),
                fixture: scenario.fixture.clone(),
                attributes: scenario.attributes.clone(),
                scenario: scenario.name.clone(),
                obligation_ids: vec![ledger(family, &scenario, order).id().to_string()],
                derivative_order: order,
                expected_error: false,
                expected_error_kind: None,
                seed: Some(scenario.seed.clone()),
                seed_wide: None,
                force_path: None,
                checks: scenario_checks(family, &scenario, order).to_vec(),
                equivalence: if (family == "norm" && norm::is_zero_divergence(&scenario, order))
                    || matmul_shapes::native_zero::is_divergence(family, &scenario, order)
                    || softmax_reference::is_divergence(&scenario, order)
                    || attention::is_divergence(family, &scenario, order)
                    || cross_entropy::native_staging::is_divergence(family, &scenario, order)
                    || normalization::native_paths::is_divergence(family, &scenario, order)
                {
                    "workspace_divergence"
                } else {
                    "direct"
                },
                gap: false,
            });
        }
    }

    Ok(result)
}
