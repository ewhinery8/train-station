//! Eight frozen N10 cases expose native half affine-buffer position dependence.
//!
//! PyTorch 2.14 layer_norm_kernel.cpp publishes each row addition back to a half
//! buffer. Matched input/seed row permutations change that native parameter VJP
//! while the independent canonical F32 sum and candidate remain bitwise equal.
//! DEFAULT/AVX2 and one/four-thread probes pin the complete original vectors below.
//! The 19 November numerical policy preserves the invariant canonical result;
//! permuted fixtures and unrelated normalization cells are outside this relation.

use super::{ComparisonOutcome, EncodedTensor, Fixture, Scenario, failure};
use crate::correctness::dtype_half::{encode, operand};
use crate::worker::GradSlot;

pub(super) fn is_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    let Some((heap, expanded)) = shape_class(scenario) else {
        return false;
    };

    family == "layer_norm"
        && order == 1
        && scenario.fixture == frozen_fixture(scenario.brain, heap, expanded)
        && scenario.attributes
            == crate::contract::NormalizationWords([1, 3, 1e-5f64.to_bits()]).encode()
        && scenario
            .seed
            .iter()
            .map(|value| value.to_bits())
            .eq((0..16).map(|index| [-1.0f32, 0.25, 0.5, -0.75, 1.5][index % 5].to_bits()))
}

fn shape_class(scenario: &Scenario) -> Option<(bool, bool)> {
    match (scenario.brain, scenario.name.as_str()) {
        (false, "half_f16_rank_five") | (true, "half_bf16_rank_five") => Some((false, false)),
        (false, "half_f16_heap_rank") | (true, "half_bf16_heap_rank") => Some((true, false)),
        (false, "half_f16_expanded_rank_five") | (true, "half_bf16_expanded_rank_five") => {
            Some((false, true))
        }
        (false, "half_f16_expanded_heap_rank") | (true, "half_bf16_expanded_heap_rank") => {
            Some((true, true))
        }
        _ => None,
    }
}

fn frozen_fixture(brain: bool, heap: bool, expanded: bool) -> Fixture {
    let shape = if heap {
        vec![2, 1, 1, 1, 1, 1, 2, 1, 4]
    } else {
        vec![2, 1, 2, 1, 4]
    };

    let source: Vec<_> = (0..if expanded { 4 } else { 16 })
        .map(|index| ((index % 13) as f32 - 6.0) * 0.125)
        .collect();

    let (base, tensor) = if expanded {
        let values: Vec<_> = source.iter().map(|&value| f64::from(value)).collect();
        let bits: Vec<_> = values.iter().map(|&value| encode(value, brain)).collect();
        let input = crate::correctness::dtype_f64::Operand::half_bits(
            "input",
            &[1, 4],
            (if brain { "bf16" } else { "f16" }, &bits, values),
        )
        .expanded(&shape)
        .tracked();
        let fixture = crate::correctness::dtype_f64::fixture(&[input]).unwrap();
        (fixture.bases()[0].clone(), fixture.tensors()[0].clone())
    } else {
        operand("input", &source, &shape, (brain, false))
    };

    let mut bases = vec![base];
    let mut tensors = vec![tensor];
    for (name, values) in [("weight", [0.5, 0.75, 1.0, 1.25]), ("bias", [-0.25; 4])] {
        let (base, tensor) = operand(name, &values, &[4], (brain, false));
        bases.push(base);
        tensors.push(tensor);
    }

    Fixture::new(bases, tensors)
}

fn forms(scenario: &Scenario) -> ([u16; 4], [u16; 4]) {
    let (_, expanded) = shape_class(scenario).unwrap();
    match (scenario.brain, expanded) {
        (false, false) => (
            [0x3cc4, 0x33f6, 0xbbbf, 0x35cf],
            [0x3cc4, 0x33f4, 0xbbbf, 0x35d0],
        ),
        (true, false) => (
            [0x3f99, 0x3e80, 0xbf79, 0x3eba],
            [0x3f99, 0x3e7f, 0xbf78, 0x3eba],
        ),
        (false, true) => (
            [0xb55e, 0x0400, 0x3878, 0xbd5d],
            [0xb55e, 0x8a00, 0x3878, 0xbd5d],
        ),
        (true, true) => (
            [0xbeac, 0xba00, 0x3f0f, 0xbfac],
            [0xbeaa, 0xba00, 0x3f0f, 0xbfac],
        ),
    }
}

fn input_words(scenario: &Scenario) -> &'static [u16] {
    let (_, expanded) = shape_class(scenario).unwrap();
    match (scenario.brain, expanded) {
        (false, false) => &[
            0xc29d, 0x40a6, 0x4546, 0xc44b, 0x4478, 0xc6b5, 0x0a4a, 0x4079, 0xc1b9, 0x47ea, 0xc73e,
            0x4061, 0x2f1e, 0xba11, 0x4141, 0xbfec,
        ],
        (true, false) => &[
            0xc054, 0x4015, 0x40a9, 0xc089, 0x408f, 0xc0d7, 0xb85a, 0x400f, 0xc037, 0x40fd, 0xc0e8,
            0x400c, 0x3de2, 0xbf42, 0x4028, 0xbffe,
        ],
        (false, true) => &[0xc0d3, 0xbd00, 0x48df, 0xc615],
        (true, true) => &[0xc01b, 0xbfa2, 0x411b, 0xc0c2],
    }
}

pub(super) fn matches_gradients(
    scenario: &Scenario,
    actual: &[GradSlot],
    native: &[GradSlot],
) -> bool {
    let (canonical, observed) = forms(scenario);
    let bias = if scenario.brain {
        [0x3e80, 0, 0x3fa0, 0xbf80]
    } else {
        [0x3400, 0, 0x3d00, 0xbc00]
    };
    let input = input_words(scenario);
    let frozen = [input, &canonical, &bias];

    for (slots, parameter) in [(actual, &canonical), (native, &observed)] {
        if slots.len() != 3 {
            return false;
        }

        for (slot, tensor) in slots.iter().enumerate() {
            let GradSlot::Defined(tensor) = tensor else {
                return false;
            };

            let shape: Vec<_> = scenario.fixture.bases()[slot]
                .shape()
                .iter()
                .map(|&extent| extent as u64)
                .collect();
            let words = if slot == 1 { parameter } else { frozen[slot] };
            let bytes: Vec<_> = words.iter().copied().flat_map(u16::to_le_bytes).collect();

            if tensor.shape() != shape || tensor.bytes() != bytes {
                return false;
            }
        }
    }

    true
}

pub(super) fn parameter_comparison(
    scenario: &Scenario,
    actual: &EncodedTensor,
    native: &EncodedTensor,
) -> ComparisonOutcome {
    let (canonical, observed) = forms(scenario);
    let canonical: Vec<_> = canonical.into_iter().flat_map(u16::to_le_bytes).collect();
    let observed: Vec<_> = observed.into_iter().flat_map(u16::to_le_bytes).collect();

    if actual.shape() != [4]
        || native.shape() != [4]
        || actual.bytes() != canonical
        || native.bytes() != observed
    {
        return failure("unobserved N10 layer-norm affine position publication");
    }

    super::compare_power(
        std::slice::from_ref(actual),
        std::slice::from_ref(actual),
        scenario.brain,
    )
}

#[cfg(test)]
mod tests;
