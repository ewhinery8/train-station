//! Frozen native shape-path conflicts; independent candidate and invariance gates remain.
//!
//! Pinned CPU flash narrows its exponential scratch to half, unlike the F32 math path.
//! Equal logical inputs at rank four and singleton-prefixed rank five publish different
//! complete output/VJP words at DEFAULT/AVX2 and one/four threads. Only the observed original
//! fixtures and complete forms below are normalized; no numerical tolerance is widened.

use crate::contract::AttentionWords;
use crate::correctness::dtype_half::{self, Scenario};
use crate::correctness::{CheckKind, CheckStatus, ComparisonOutcome, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};

mod fixtures;
mod forms;
#[cfg(test)]
mod tests;

pub(in crate::correctness) const DECISION: &str = "DIV-N10-half-attention-native-shape-paths";
const FAMILY: &str = "scaled_dot_product_attention";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Forms {
    output: &'static [u16],
    native_output: &'static [u16],
    gradients: [&'static [u16]; 3],
    native_gradients: [&'static [u16]; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Boundary {
    brain: bool,
    prefix: &'static [usize],
    grouped: bool,
    transpose: bool,
    vjp: bool,
    forms: Forms,
}

fn boundary(name: &str) -> Option<Boundary> {
    Some(match name {
        "half_f16_blhe_transposed" => Boundary {
            brain: false,
            prefix: &[2],
            grouped: false,
            transpose: true,
            vjp: true,
            forms: forms::F16_BLHE,
        },
        "half_f16_gqa_blhe_transposed" => Boundary {
            brain: false,
            prefix: &[2],
            grouped: true,
            transpose: true,
            vjp: true,
            forms: forms::F16_GQA_BLHE,
        },
        "half_bf16_blhe_transposed" => Boundary {
            brain: true,
            prefix: &[2],
            grouped: false,
            transpose: true,
            vjp: true,
            forms: forms::BF16_BLHE,
        },
        "half_bf16_gqa_blhe_transposed" => Boundary {
            brain: true,
            prefix: &[2],
            grouped: true,
            transpose: true,
            vjp: true,
            forms: forms::BF16_GQA_BLHE,
        },
        "half_bf16_gqa_rank_five" => Boundary {
            brain: true,
            prefix: &[1, 2],
            grouped: true,
            transpose: false,
            vjp: false,
            forms: forms::BF16_GQA_MATH,
        },
        "half_bf16_gqa_heap_rank" => Boundary {
            brain: true,
            prefix: &[1, 1, 1, 1, 1, 2],
            grouped: true,
            transpose: false,
            vjp: false,
            forms: forms::BF16_GQA_MATH,
        },
        _ => return None,
    })
}

pub(in crate::correctness) fn is_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    let Some(boundary) = boundary(&scenario.name) else {
        return false;
    };
    family == FAMILY
        && order <= 1
        && (order == 0 || boundary.vjp)
        && scenario.brain == boundary.brain
        && scenario.fixture == fixtures::frozen(&boundary)
        && scenario.attributes
            == AttentionWords([if boundary.grouped { 6 } else { 2 }, 0, 0.5f64.to_bits()]).encode()
        && scenario
            .seed
            .iter()
            .map(|value| value.to_bits())
            .eq((0..32).map(|index| [-1.0f32, 0.25, 0.5, -0.75, 1.5][index % 5].to_bits()))
        && scenario
            .output
            .shape()
            .iter()
            .copied()
            .eq(fixtures::output_shape(&boundary)
                .into_iter()
                .map(|extent| extent as u64))
        && scenario.output.bytes().len() == 64
}

pub(in crate::correctness) fn covers(case: &SeedCase, scenario: &Scenario) -> bool {
    if !is_divergence(&case.family, scenario, case.derivative_order)
        || case.contract != super::native_midpoint::frozen_contract()
        || case.fixture != scenario.fixture
        || case.attributes != scenario.attributes
        || case.scenario != scenario.name
        || case.gap
        || case.expected_error
        || case.expected_error_kind.is_some()
        || case.seed_wide.is_some()
        || case.equivalence != "workspace_divergence"
        || !case.seed.as_ref().is_some_and(|seed| {
            seed.iter()
                .map(|value| value.to_bits())
                .eq(scenario.seed.iter().map(|value| value.to_bits()))
        })
    {
        return false;
    }

    let mut id = format!("{FAMILY}-{}-{}", scenario.name, case.derivative_order);
    let mut obligations = vec![
        dtype_half::ledger(FAMILY, scenario, case.derivative_order)
            .id()
            .to_string(),
    ];
    let mut checks = if case.derivative_order == 0 {
        crate::correctness::shipping::FORWARD_CHECKS.to_vec()
    } else {
        crate::correctness::shipping::VJP_CHECKS.to_vec()
    };

    if let Some((name, version)) = &case.force_path {
        if version != "1.0.0"
            || !matches!(
                name.as_str(),
                "attention_softmax_cpu_scalar"
                    | "attention_softmax_cpu_sse"
                    | "attention_softmax_cpu_avx2"
                    | "attention_softmax_cpu_avx512"
            )
        {
            return false;
        }
        id = format!("{id}-{name}-{version}");
        obligations = obligations
            .into_iter()
            .map(|id| format!("{id}/force/{name}@{version}"))
            .collect();
        checks.push(CheckKind::Dispatch);
    }

    case.case_id == id
        && case.obligation_ids == obligations
        && case.checks == checks
        && case.path == "attention_composition"
}

fn whole(tensor: &EncodedTensor, shape: &[usize], words: &[u16]) -> bool {
    tensor
        .shape()
        .iter()
        .copied()
        .eq(shape.iter().map(|&extent| extent as u64))
        && tensor.bytes().len() == 2 * words.len()
        && tensor
            .bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&bytes| u16::from_le_bytes(bytes))
            .eq(words.iter().copied())
}

fn verdict(accepted: bool) -> ComparisonOutcome {
    ComparisonOutcome {
        status: if accepted {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        reason: (!accepted).then(|| format!("{DECISION}: case or complete observed form differs")),
        metrics: None,
    }
}

pub(in crate::correctness) fn forward(
    case: &SeedCase,
    scenario: &Scenario,
    actual: &[EncodedTensor],
    native: &[EncodedTensor],
) -> ComparisonOutcome {
    if !covers(case, scenario) || case.derivative_order != 0 {
        return verdict(false);
    }

    let independent = super::compare(scenario, actual, None);
    if independent.status() != CheckStatus::Pass {
        return independent;
    }

    let boundary = boundary(&scenario.name).unwrap();
    let ([actual], [native]) = (actual, native) else {
        return verdict(false);
    };
    let shape = fixtures::output_shape(&boundary);
    verdict(
        whole(actual, &shape, boundary.forms.output)
            && whole(native, &shape, boundary.forms.native_output),
    )
}

pub(in crate::correctness) fn gradients(
    case: &SeedCase,
    scenario: &Scenario,
    actual: &[GradSlot],
    native: &[GradSlot],
) -> ComparisonOutcome {
    if !covers(case, scenario)
        || case.derivative_order != 1
        || actual.len() != 3
        || native.len() != 3
    {
        return verdict(false);
    }

    let boundary = boundary(&scenario.name).unwrap();
    for (slot, (((actual, native), base), (expected, observed))) in actual
        .iter()
        .zip(native)
        .zip(scenario.fixture.bases())
        .zip(
            boundary
                .forms
                .gradients
                .iter()
                .zip(boundary.forms.native_gradients),
        )
        .enumerate()
    {
        let (GradSlot::Defined(actual), GradSlot::Defined(native)) = (actual, native) else {
            return verdict(false);
        };
        let independent = super::compare(scenario, std::slice::from_ref(actual), Some(slot));
        if independent.status() != CheckStatus::Pass {
            return independent;
        }
        if !whole(actual, base.shape(), expected) || !whole(native, base.shape(), observed) {
            return verdict(false);
        }
    }

    verdict(true)
}
