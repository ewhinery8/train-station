//! One frozen BF16 forward boundary with conflicting pinned native math/flash rounding.

use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_half::{self, Scenario};
use crate::correctness::{CheckKind, CheckStatus, ComparisonOutcome};
use crate::worker::EncodedTensor;
use crate::{
    Fixture, FixtureTensor, OperationContract, StorageBase, TensorIdentity, TensorLayout,
    ViewRecipe,
};

pub(in crate::correctness) const DECISION: &str = "DIV-bf16-forward-midpoint";
pub(in crate::correctness) const FAMILY: &str = "scaled_dot_product_attention";
pub(in crate::correctness) const SCENARIO: &str = "half_bf16_negative_scale";
const LOWER: [u16; 4] = [0x3f05, 0x3e09, 0x3f02, 0x3e1c];
const UPPER: [u16; 4] = [0x3f05, 0x3e09, 0x3f02, 0x3e1d];
const SEED: [f32; 4] = [-1.0, 0.25, 0.5, -0.75];

fn frozen_fixture() -> Fixture {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (name, shape, words) in [
        ("query", vec![2, 2], vec![0xbf00u16, 0xbec0, 0xbe80, 0xbe00]),
        (
            "key",
            vec![3, 2],
            vec![0xbe00, 0, 0x3e00, 0x3e80, 0x3ec0, 0x3f00],
        ),
        (
            "value",
            vec![3, 2],
            vec![0x3e80, 0x3ec0, 0x3f00, 0x3f20, 0x3f40, 0xbf00],
        ),
    ] {
        bases.push(StorageBase::typed(
            name,
            "bf16",
            (
                shape.clone(),
                words.into_iter().flat_map(u16::to_le_bytes).collect(),
            ),
        ));

        tensors.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides: vec![4, 2],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: Some(format!("leaf-{name}")),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, tensors)
}

pub(super) fn frozen_contract() -> OperationContract {
    OperationContract::new(FAMILY, "1.0.0")
        .reference("torch.nn.functional.scaled_dot_product_attention@2.14.0")
        .shape_grammar("attention_broadcast")
        .output_arity(1)
        .dtypes(&["f16", "bf16", "f32", "f64"])
        .devices(&["cpu"])
        .derivative_order(1)
        .failure(train_station::operation::FailureBehavior::ContentTotal)
        .numerics(train_station::operation::Numerics::STRICT)
}

/// Pure ledger predicate; it never regenerates the case table that calls it.
pub(in crate::correctness) fn is_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    family == FAMILY
        && order == 0
        && scenario.name == SCENARIO
        && scenario.brain
        && scenario.fixture == frozen_fixture()
        && scenario.attributes
            == crate::contract::AttentionWords([2, 0, (-0.5f64).to_bits()]).encode()
        && scenario
            .seed
            .iter()
            .map(|value| value.to_bits())
            .eq(SEED.map(f32::to_bits))
        && scenario.output.shape() == [2, 2]
        && scenario.output.bytes().len() == 8
}

/// Bind the model to the complete current public case, including supported forced copies.
pub(in crate::correctness) fn covers(case: &SeedCase, scenario: &Scenario) -> bool {
    if !is_divergence(&case.family, scenario, case.derivative_order)
        || case.contract != frozen_contract()
        || case.fixture != scenario.fixture
        || case.attributes != scenario.attributes
        || case.scenario != SCENARIO
        || case.gap
        || case.seed_wide.is_some()
        || case.expected_error
        || case.expected_error_kind.is_some()
    {
        return false;
    }

    let Some(prototype) = dtype_half::cases(FAMILY)
        .expect("half cases")
        .into_iter()
        .find(|prototype| prototype.scenario == SCENARIO && prototype.derivative_order == 0)
    else {
        return false;
    };

    let mut case_id = prototype.case_id;
    let mut obligations = prototype.obligation_ids;
    let mut checks = prototype.checks;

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

        case_id = format!("{case_id}-{name}-{version}");
        obligations = obligations
            .into_iter()
            .map(|id| format!("{id}/force/{name}@{version}"))
            .collect();
        checks.push(CheckKind::Dispatch);
    }

    case.case_id == case_id
        && case.obligation_ids == obligations
        && case.checks == checks
        && case.path == prototype.path
        && case.contract == prototype.contract
        && case.equivalence == "workspace_divergence"
        && case.seed.as_ref().is_some_and(|seed| {
            seed.iter()
                .map(|value| value.to_bits())
                .eq(SEED.map(f32::to_bits))
        })
}

fn whole_form(outputs: &[EncodedTensor], words: [u16; 4]) -> bool {
    let [output] = outputs else {
        return false;
    };
    output.shape() == [2, 2]
        && output.bytes().len() == 8
        && output
            .bytes()
            .iter()
            .copied()
            .eq(words.into_iter().flat_map(u16::to_le_bytes))
}

/// Both outputs must match complete observed forms; no per-element widening is applied.
pub(in crate::correctness) fn compare(
    candidate: &[EncodedTensor],
    native: &[EncodedTensor],
) -> ComparisonOutcome {
    let accepted =
        whole_form(candidate, LOWER) && (whole_form(native, LOWER) || whole_form(native, UPPER));

    ComparisonOutcome {
        status: if accepted {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        metrics: None,
        reason: (!accepted)
            .then(|| format!("{DECISION}: candidate/native whole-output form differs")),
    }
}

#[cfg(test)]
mod tests;
