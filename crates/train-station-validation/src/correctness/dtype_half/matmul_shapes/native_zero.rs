//! Frozen N10 vector/singleton-matrix native conflict, observed at one/four threads in both halves.
//! ATen's mv VJP uses ger/outer/mul and writes -0; its equivalent singleton mm writes +0.
//! Keep Matmul's declared invariant FMA(+0) chain and compare each complete observed native form.
//! The adjacent raw-word probe retains both complete paths; this is a scoped standing-policy
//! disposition, never a signed-zero tolerance or an amendment to the canonical contraction.

use crate::correctness::dtype_half::{self, Scenario};
use crate::correctness::{CheckKind, CheckStatus, ComparisonOutcome, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationOperation,
    ViewRecipe,
};

pub(in crate::correctness) const DECISION: &str = "DIV-N10-half-matmul-vector-outer-zero";
const SEED: [f32; 2] = [0.5, -0.75];

fn encoded(shape: &[u64], words: &[u16]) -> EncodedTensor {
    EncodedTensor::new(
        shape.to_vec(),
        words.iter().copied().flat_map(u16::to_le_bytes).collect(),
    )
}

fn frozen_fixture(brain: bool) -> Fixture {
    let (left, right) = if brain {
        (
            [0xbec0, 0xbe80, 0xbe00, 0, 0x3e00, 0x3e80],
            [0xbf00, 0xbe80, 0],
        )
    } else {
        (
            [0xb600, 0xb400, 0xb000, 0, 0x3000, 0x3400],
            [0xb800, 0xb400, 0],
        )
    };

    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (name, shape, strides, words) in [
        ("left", vec![2, 3], vec![6, 2], left.to_vec()),
        ("right", vec![3], vec![2], right.to_vec()),
    ] {
        bases.push(StorageBase::typed(
            name,
            if brain { "bf16" } else { "f16" },
            (
                shape.clone(),
                words.into_iter().flat_map(u16::to_le_bytes).collect(),
            ),
        ));
        tensors.push(FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides: strides,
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

fn forward(brain: bool) -> EncodedTensor {
    encoded(
        &[2],
        if brain {
            &[0x3e80, 0xbd00]
        } else {
            &[0x3400, 0xa800]
        },
    )
}

fn gradients(brain: bool, native: bool) -> Vec<GradSlot> {
    let mut left = if brain {
        [0xbe80, 0xbe00, 0, 0x3ec0, 0x3e40, 0]
    } else {
        [0xb400, 0xb000, 0, 0x3600, 0x3200, 0]
    };
    if native {
        left[5] = 0x8000;
    }

    let right = if brain {
        [0xbe40, 0xbe60, 0xbe80]
    } else {
        [0xb200, 0xb300, 0xb400]
    };

    vec![
        GradSlot::Defined(encoded(&[2, 3], &left)),
        GradSlot::Defined(encoded(&[3], &right)),
    ]
}

/// This predicate annotates only the two frozen VJP cells; it never regenerates their table.
pub(in crate::correctness) fn is_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    family == "matmul"
        && order == 1
        && scenario.name
            == if scenario.brain {
                "half_bf16_shape_matrix_vector"
            } else {
                "half_f16_shape_matrix_vector"
            }
        && scenario.attributes.is_empty()
        && scenario.fixture == frozen_fixture(scenario.brain)
        && scenario
            .seed
            .iter()
            .map(|value| value.to_bits())
            .eq(SEED.map(f32::to_bits))
        && scenario.output == forward(scenario.brain)
        && scenario
            .gradients
            .iter()
            .cloned()
            .map(GradSlot::Defined)
            .eq(gradients(scenario.brain, false))
}

pub(in crate::correctness) fn covers(case: &SeedCase, scenario: &Scenario) -> bool {
    if !is_divergence(&case.family, scenario, case.derivative_order)
        || case.contract
            != crate::contract::MatmulValidation::contract().dtypes(&["f16", "bf16", "f32", "f64"])
        || case.fixture != scenario.fixture
        || case.attributes != scenario.attributes
        || case.scenario != scenario.name
        || case.path != "matmul_cpu_scalar"
        || case.gap
        || case.expected_error
        || case.expected_error_kind.is_some()
        || case.seed_wide.is_some()
        || case.equivalence != "workspace_divergence"
        || !case.seed.as_ref().is_some_and(|seed| {
            seed.iter()
                .map(|value| value.to_bits())
                .eq(SEED.map(f32::to_bits))
        })
    {
        return false;
    }

    let Some(prototype) = dtype_half::cases("matmul")
        .unwrap()
        .into_iter()
        .find(|row| row.scenario == scenario.name && row.derivative_order == 1)
    else {
        return false;
    };

    let mut id = prototype.case_id;
    let mut obligations = prototype.obligation_ids;
    let mut checks = prototype.checks;
    if let Some((name, version)) = &case.force_path {
        // Matmul::KERNEL_VERSION and its scalar/SIMD registrations are 1.0.0.
        if version != "1.0.0"
            || !matches!(
                name.as_str(),
                "matmul_cpu_scalar" | "matmul_cpu_sse" | "matmul_cpu_avx2" | "matmul_cpu_avx512"
            )
            || !crate::correctness::training_paths::paths(
                "matmul",
                &scenario.fixture,
                &scenario.attributes,
            )
            .unwrap()
            .iter()
            .any(|path| {
                path.name == *name
                    && path.version == *version
                    && crate::correctness::cases_catalog::host_has_feature(path.feature.as_deref())
            })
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

    case.case_id == id && case.obligation_ids == obligations && case.checks == checks
}

/// The canonical candidate and vector-native arrays must each match their complete frozen words.
pub(in crate::correctness) fn vjp(
    case: &SeedCase,
    scenario: &Scenario,
    pair: (&[GradSlot], &[GradSlot]),
) -> ComparisonOutcome {
    let accepted = covers(case, scenario)
        && pair.0 == gradients(scenario.brain, false)
        && pair.1 == gradients(scenario.brain, true);

    ComparisonOutcome {
        status: if accepted {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        reason: Some(format!(
            "native_divergence={DECISION} canonical=FMA-positive-zero native=vector-outer-negative-zero whole_forms={accepted}"
        )),
        metrics: None,
    }
}

#[cfg(test)]
mod tests;
