//! CPU mixed affine fixtures with exact statistics and signed, operand-typed VJPs.

use super::super::{Scenario, operand, packed};
use crate::Fixture;
use crate::contract::NormalizationWords;
use crate::correctness::dtype_f64::{Operand, fixture};
use crate::correctness::{CheckStatus, ComparisonOutcome, ComparisonPolicy, compare_values};
use crate::worker::{EncodedTensor, GradSlot};

pub(in crate::correctness) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    let flags: &[u64] = if family == "layer_norm" {
        &[1, 2, 3]
    } else {
        &[1]
    };
    flags
        .iter()
        .map(|&flags| scenario(family, brain, flags))
        .collect()
}

pub(in crate::correctness) fn is_mixed(name: &str) -> bool {
    name.contains("_mixed_f32_")
}

pub(in crate::correctness) fn has_vjp(scenario: &Scenario) -> bool {
    !is_mixed(&scenario.name) || !scenario.gradients.is_empty()
}

fn scenario(family: &str, brain: bool, flags: u64) -> Scenario {
    let rms = family == "rms_norm";
    let shape = [2, 4];
    let columns = [4];
    let source = [-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let seed = [-0.5, 0.25, 1.0, -0.75, 1.5, 0.25, -0.5, 0.125];
    // Values carry F32 mantissa bits below both half formats' precision.
    let gain = [0.500_244_14, -1.000_244_1, 1.250_244_1, 0.750_244_14];
    let shift = [0.125_061_04, -0.250_061_04, 0.500_061_04, 0.375_061_04];
    let has_weight = flags & 1 != 0;
    let has_bias = flags & 2 != 0;
    let (base, input) = operand("input", &source, &shape, (brain, false));
    let mut affine = Vec::new();
    if has_weight {
        affine.push(Operand::narrow("weight", &columns, gain.map(f64::from).to_vec()).tracked());
    }
    if has_bias {
        affine.push(Operand::narrow("bias", &columns, shift.map(f64::from).to_vec()).tracked());
    }
    let affine = fixture(&affine).expect("mixed normalization affine fixture");
    let fixture = Fixture::new(
        std::iter::once(base)
            .chain(affine.bases().iter().cloned())
            .collect(),
        std::iter::once(input)
            .chain(affine.tensors().iter().cloned())
            .collect(),
    );

    // The chosen rows have mean zero and inverse root one with epsilon zero.
    // The real Jacobian reduces to I - xxᵀ/4, with an extra -1/4 for layer norm.
    let output: Vec<_> = source
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let column = index % 4;
            let weight = if has_weight { gain[column] } else { 1.0 };
            let bias = if has_bias { shift[column] } else { 0.0 };
            value * weight + bias
        })
        .collect();

    let mut gradients = Vec::new();
    if has_weight {
        let input_grad: Vec<_> = (0..8)
            .map(|index| {
                let base = index / 4 * 4;
                (0..4)
                    .map(|column| {
                        let flat = base + column;
                        let diagonal = f64::from(index == flat);
                        let centering = if rms { 0.0 } else { 0.25 };
                        let jacobian =
                            diagonal - centering - f64::from(source[index] * source[flat]) * 0.25;
                        f64::from(seed[flat]) * f64::from(gain[column]) * jacobian
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        let weight_grad: Vec<_> = (0..4)
            .map(|column| seed[column] * source[column] + seed[column + 4] * source[column + 4])
            .collect();
        gradients.push(packed(&input_grad, &shape, brain, false));
        gradients.push(packed(&weight_grad, &columns, brain, true));
        if has_bias {
            let bias_grad: Vec<_> = (0..4)
                .map(|column| seed[column] + seed[column + 4])
                .collect();
            gradients.push(packed(&bias_grad, &columns, brain, true));
        }
    }

    let case = match flags {
        1 => "weight",
        2 => "bias",
        _ => "weight_bias",
    };
    let dtype = if brain { "bf16" } else { "f16" };
    Scenario {
        name: format!("half_{dtype}_mixed_f32_{case}"),
        fixture,
        attributes: NormalizationWords([1, flags, 0]).encode(),
        output: packed(&output, &shape, brain, false),
        gradients,
        seed: seed.to_vec(),
        brain,
    }
}

pub(super) fn compare(
    scenario: &Scenario,
    (actual, expected): (&[EncodedTensor], &[EncodedTensor]),
    slot: Option<usize>,
) -> ComparisonOutcome {
    if slot.is_some_and(|slot| slot != 0) {
        compare_values(actual, expected, ComparisonPolicy::F32)
    } else {
        super::super::compare_power(actual, expected, scenario.brain)
    }
}

pub(in crate::correctness) fn native_gradients(
    scenario: &Scenario,
    actual: &[GradSlot],
    native: &[GradSlot],
) -> (CheckStatus, Option<String>) {
    if actual.len() != scenario.gradients.len() || native.len() != actual.len() {
        return (
            CheckStatus::Fail,
            Some("mixed normalization gradient slot count".into()),
        );
    }

    for (slot, (actual, native)) in actual.iter().zip(native).enumerate() {
        let (GradSlot::Defined(actual), GradSlot::Defined(native)) = (actual, native) else {
            return (
                CheckStatus::Fail,
                Some("mixed normalization gradient slot missing".into()),
            );
        };
        let score = compare(
            scenario,
            (std::slice::from_ref(actual), std::slice::from_ref(native)),
            Some(slot),
        );
        if score.status() != CheckStatus::Pass {
            return (score.status(), score.reason().map(str::to_string));
        }
    }

    (CheckStatus::Pass, None)
}
