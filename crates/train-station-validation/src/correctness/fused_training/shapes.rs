//! F32 shape populations share the typed fixture geometry and retain native storage views.

use crate::correctness::cases::{OrderSpec, order_case};
use crate::correctness::{EquivalenceKind, SeedCase};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation,
};

fn selected(family: &str, scenario: &str) -> bool {
    match family {
        "layer_norm" | "rms_norm" => matches!(
            scenario,
            "rank_five"
                | "heap_rank"
                | "zero_width"
                | "expanded_rank_five"
                | "expanded_heap_rank"
                | "expanded_zero_width"
        ),
        "scaled_dot_product_attention" => matches!(
            scenario,
            "rank_five"
                | "heap_rank"
                | "blhe_transposed"
                | "gqa_rank_five"
                | "gqa_heap_rank"
                | "gqa_blhe_transposed"
        ),
        "cross_entropy" => {
            scenario.ends_with("_r0_s1")
                && ["unbatched", "rank_five", "heap_rank"].iter().any(|shape| {
                    scenario == format!("shape_index_{shape}_r0_s1")
                        || scenario == format!("form_probability_weight_{shape}_r0_s1")
                })
        }
        _ => false,
    }
}

fn narrow(fixture: &Fixture) -> Fixture {
    let bases = fixture
        .bases()
        .iter()
        .map(|base| {
            if base.dtype() == "f64" {
                let bytes = base
                    .bytes()
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .flat_map(|word| (f64::from_le_bytes(*word) as f32).to_le_bytes())
                    .collect();
                StorageBase::typed(base.id(), "f32", (base.shape().to_vec(), bytes))
            } else {
                base.clone()
            }
        })
        .collect();

    let tensors = fixture
        .tensors()
        .iter()
        .map(|tensor| {
            let base = fixture
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
                .unwrap();
            let divisor = if base.dtype() == "f64" { 2 } else { 1 };
            FixtureTensor::new(
                tensor.name(),
                TensorLayout {
                    shape: tensor.shape().to_vec(),
                    byte_strides: tensor
                        .byte_strides()
                        .iter()
                        .map(|stride| stride / divisor)
                        .collect(),
                    byte_offset: tensor.byte_offset() / divisor as usize,
                },
                TensorIdentity {
                    base_id: tensor.base_id().to_string(),
                    leaf_id: tensor.leaf_id().map(str::to_string),
                    view_recipe: tensor.view_recipe().clone(),
                },
            )
        })
        .collect();

    Fixture::new(bases, tensors)
}

pub(super) fn cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let typed = crate::correctness::dtype_f64::family_cases(&format!("{family}_f64"))?;
    let mut cases = Vec::new();

    for source in typed
        .into_iter()
        .filter(|source| selected(family, &source.scenario))
    {
        let fixture = narrow(&source.fixture);
        let path =
            crate::correctness::training_paths::baseline(family, &fixture, &source.attributes)?;
        let contract = match family {
            "layer_norm" => crate::contract::LayerNormValidation::contract(),
            "rms_norm" => crate::contract::RmsNormValidation::contract(),
            "cross_entropy" => crate::contract::CrossEntropyValidation::contract(),
            _ => crate::contract::AttentionValidation::contract(),
        };

        cases.push(order_case(
            contract,
            (family, &path, &format!("n10_{}", source.scenario)),
            OrderSpec {
                fixture: &fixture,
                attributes: source.attributes,
                derivative_order: source.derivative_order,
                seed: source
                    .seed_wide
                    .map(|seed| seed.into_iter().map(|value| value as f32).collect()),
                expected_error: false,
                checks: if source.derivative_order == 0 {
                    crate::correctness::shipping::FORWARD_CHECKS
                } else {
                    crate::correctness::shipping::VJP_CHECKS
                },
                equivalence: EquivalenceKind::Direct,
            },
        ));
    }

    Ok(cases)
}
