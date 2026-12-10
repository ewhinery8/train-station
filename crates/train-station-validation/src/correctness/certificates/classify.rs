//! Bind reviewed proofs to actual unaggregated storage-gradient lanes.

use std::collections::HashSet;

use crate::correctness::certificates::CertificateAuthority;
use crate::correctness::certificates::proof::{
    CertificateCase, CertifiedLane, CertifiedNativeError, GradientSlot, ProofBasis, accurate, proof,
};
use crate::correctness::gradient_leaf::{same_shape, shape_numel, storage_index};
use crate::correctness::{CheckStatus, ComparisonPolicy, compare_grads, f32_values};
use crate::worker::GradSlot;

#[derive(Debug)]
struct OriginalInputs {
    mappings: Vec<Vec<(usize, usize)>>,
    values: Vec<Vec<f32>>,
    scalar: Option<f32>,
}

impl OriginalInputs {
    fn new(case: &CertificateCase<'_>, scalar: bool) -> Option<Self> {
        let inputs = case.fixture.tensors();
        let mut bases = HashSet::new();
        let mut leaves = HashSet::new();
        let mut mappings = Vec::with_capacity(inputs.len());
        let mut values = Vec::with_capacity(inputs.len());

        for input in inputs {
            if !bases.insert(input.base_id())
                || input.shape() != inputs[0].shape()
                || matches!(input.view_recipe(), crate::ViewRecipe::Expand { .. })
            {
                return None;
            }

            if let Some(leaf) = input.leaf_id()
                && !leaves.insert(leaf)
            {
                return None;
            }

            let count = shape_numel(input.shape());
            if count != case.seed.len() {
                return None;
            }

            let base = case
                .fixture
                .bases()
                .iter()
                .find(|base| base.id() == input.base_id())?;

            if base.dtype() != "f32" || !base.bytes().len().is_multiple_of(4) {
                return None;
            }

            let storage = f32_values(base.bytes());
            let mut mapping = Vec::with_capacity(count);
            let mut logical = Vec::with_capacity(count);

            for lane in 0..count {
                let index = storage_index(
                    (input.shape(), input.byte_strides(), input.byte_offset()),
                    lane,
                )
                .ok()?;
                logical.push(*storage.get(index)?);
                mapping.push((index, lane));
            }

            mapping.sort_unstable();
            if mapping.windows(2).any(|pair| pair[0].0 == pair[1].0) {
                return None;
            }

            mappings.push(mapping);
            values.push(logical);
        }

        let exponent = if scalar {
            Some(f32::from_le_bytes(case.attributes.try_into().ok()?))
        } else {
            None
        };

        Some(Self {
            mappings,
            values,
            scalar: exponent,
        })
    }
}

impl CertificateAuthority {
    pub(crate) fn classify(
        &self,
        case: CertificateCase<'_>,
        grads: (&[GradSlot], &[GradSlot]),
    ) -> Option<CertifiedNativeError> {
        let (candidate, reference) = grads;

        let scalar = match (case.family, case.version) {
            ("pow", "1.0.0") if case.attributes.is_empty() => false,
            ("pow_scalar", "1.0.0") => true,
            _ => return None,
        };

        let inputs = case.fixture.tensors();
        if inputs.len() != if scalar { 1 } else { 2 }
            || candidate.len() != inputs.len()
            || reference.len() != inputs.len()
            || compare_grads(candidate, reference, ComparisonPolicy::F32_IEEE).status()
                != CheckStatus::Fail
        {
            return None;
        }

        let originals = OriginalInputs::new(&case, scalar)?;
        let mut lanes = Vec::new();
        for (slot, (left, right)) in candidate.iter().zip(reference).enumerate() {
            certify_slot((&case, &originals), (slot, left, right), &mut lanes)?;
        }

        (!lanes.is_empty()).then(|| CertifiedNativeError {
            case_id: case.id.to_string(),
            family: case.family.to_string(),
            lanes,
            projection: None,
        })
    }
}

fn certify_slot(
    context: (&CertificateCase<'_>, &OriginalInputs),
    slot_pair: (usize, &GradSlot, &GradSlot),
    lanes: &mut Vec<CertifiedLane>,
) -> Option<()> {
    let (case, originals) = context;
    let (slot, left, right) = slot_pair;
    let pair = (left, right);
    let input = &case.fixture.tensors()[slot];

    match pair {
        (GradSlot::Unused, GradSlot::Unused) => Some(()),
        (GradSlot::Defined(left), GradSlot::Defined(right)) if input.leaf_id().is_some() => {
            let base = case
                .fixture
                .bases()
                .iter()
                .find(|base| base.id() == input.base_id())?;

            if !same_shape(left.shape(), base.shape())
                || left.shape() != right.shape()
                || left.bytes().len() != base.bytes().len()
                || right.bytes().len() != base.bytes().len()
            {
                return None;
            }

            for (storage, pair) in f32_values(left.bytes())
                .into_iter()
                .zip(f32_values(right.bytes()))
                .enumerate()
            {
                if crate::correctness::compare::pair_mismatch(
                    pair.0,
                    pair.1,
                    ComparisonPolicy::F32_IEEE,
                ) {
                    lanes.push(certify_lane((case, originals), (slot, storage), pair)?);
                }
            }

            Some(())
        }
        _ => None,
    }
}

fn certify_lane(
    context: (&CertificateCase<'_>, &OriginalInputs),
    indices: (usize, usize),
    pair: (f32, f32),
) -> Option<CertifiedLane> {
    let (case, originals) = context;
    let (slot, storage) = indices;
    let target = GradientSlot::from_index(slot)?;

    let position = originals.mappings[slot]
        .binary_search_by_key(&storage, |item| item.0)
        .ok()?;
    let logical = originals.mappings[slot][position].1;
    let base = originals.values[0][logical];
    let exponent = originals
        .scalar
        .unwrap_or_else(|| originals.values[1][logical]);
    let seed = case.seed[logical];
    let mathematical = proof(target, (base, exponent, seed))?;

    if target == GradientSlot::Base {
        let model = crate::correctness::oracle::pow_base_expectation(base, exponent, seed);
        let permitted = match mathematical.rule.basis() {
            ProofBasis::MathematicalRoundedValue => model.declared_bits() == model.canonical_bits(),
            ProofBasis::DeclaredFactorSeedClass => {
                model.policy().is_some() && model.declared_bits() == mathematical.rounded
            }
        };

        if !permitted {
            return None;
        }
    }

    if !accurate(pair.0, mathematical.rounded) || accurate(pair.1, mathematical.rounded) {
        return None;
    }

    Some(CertifiedLane {
        storage_index: storage,
        logical_index: logical,
        base: base.to_bits(),
        exponent: exponent.to_bits(),
        seed: seed.to_bits(),
        candidate: pair.0.to_bits(),
        reference: pair.1.to_bits(),
        proof: mathematical,
    })
}
