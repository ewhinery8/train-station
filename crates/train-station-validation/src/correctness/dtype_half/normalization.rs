//! F16/BF16 normalization fixtures and independent opmath enclosures.

use super::{Scenario, decode, operand, packed};
use crate::Fixture;
use crate::contract::NormalizationWords;
use crate::correctness::oracle::{WideOperand, typed_normalization};
use crate::correctness::{CheckStatus, ComparisonOutcome, compare_structure};
use crate::worker::EncodedTensor;

pub(in crate::correctness) mod mixed;
pub(in crate::correctness) mod native_paths;

pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    [
        ("empty", 0, 7),
        ("singleton", 2, 1),
        ("tail", 3, 65),
        ("offset", 1, 7),
        ("zero", 2, 7),
        ("subnormal", 2, 7),
        ("nonfinite", 2, 7),
        ("multiple_axes", 2, 6),
        ("large_constant", 2, 7),
        ("rank_five", 4, 4),
        ("heap_rank", 4, 4),
        ("zero_width", 4, 0),
        ("expanded_rank_five", 4, 4),
        ("expanded_heap_rank", 4, 4),
        ("expanded_zero_width", 4, 0),
    ]
    .into_iter()
    .map(|(name, rows, extent)| make(family, brain, (name, rows, extent)))
    .collect()
}

fn make(family: &str, brain: bool, (name, rows, extent): (&str, usize, usize)) -> Scenario {
    let layer = family == "layer_norm";
    let shape = match name {
        "multiple_axes" => vec![rows, 2, 3],
        "offset" => vec![extent],
        "rank_five" | "expanded_rank_five" => vec![2, 1, 2, 1, extent],
        "heap_rank" | "expanded_heap_rank" => vec![2, 1, 1, 1, 1, 1, 2, 1, extent],
        "zero_width" | "expanded_zero_width" => vec![2, 1, 2, 1, 0],
        _ => vec![rows, extent],
    };

    let affine_shape = if name == "multiple_axes" {
        vec![2, 3]
    } else {
        vec![extent]
    };

    let source: Vec<_> = (0..rows * extent)
        .map(|index| match name {
            "zero" => -0.0,
            "subnormal" => decode(1 + index as u16, brain) as f32,
            "nonfinite" if index == 0 => f32::NAN,
            "large_constant" => {
                if brain {
                    1e10
                } else {
                    4096.0
                }
            }
            _ => ((index % 13) as f32 - 6.0) * 0.125,
        })
        .collect();

    let weights: Vec<_> = (0..extent)
        .map(|index| 0.5 + (index % 5) as f32 * 0.25)
        .collect();

    let (base, tensor) = if name.starts_with("expanded_") {
        let values: Vec<_> = source[..extent]
            .iter()
            .map(|&value| f64::from(value))
            .collect();
        let bits: Vec<_> = values
            .iter()
            .map(|&value| super::encode(value, brain))
            .collect();
        let source = crate::correctness::dtype_f64::Operand::half_bits(
            "input",
            &[1, extent],
            (if brain { "bf16" } else { "f16" }, &bits, values),
        )
        .expanded(&shape)
        .tracked();
        let fixture =
            crate::correctness::dtype_f64::fixture(&[source]).expect("expanded half norm");
        (fixture.bases()[0].clone(), fixture.tensors()[0].clone())
    } else {
        operand("input", &source, &shape, (brain, name == "offset"))
    };

    let (weight, weight_tensor) = operand("weight", &weights, &affine_shape, (brain, false));
    let mut bases = vec![base, weight];
    let mut tensors = vec![tensor, weight_tensor];

    if layer {
        let (base, tensor) = operand("bias", &vec![-0.25; extent], &affine_shape, (brain, false));
        bases.push(base);
        tensors.push(tensor);
    }

    let fixture = Fixture::new(bases, tensors);
    let attributes = NormalizationWords([
        if name == "multiple_axes" { 2 } else { 1 },
        if layer { 3 } else { 1 },
        (if layer { 1e-5 } else { f64::from(f32::EPSILON) }).to_bits(),
    ])
    .encode();

    let seed: Vec<_> = (0..rows * extent)
        .map(|index| [-1.0, 0.25, 0.5, -0.75, 1.5][index % 5])
        .collect();

    let operands = operands(&fixture, brain);
    let seed_wide: Vec<_> = seed.iter().map(|&value| f64::from(value)).collect();

    let evaluation = if layer {
        typed_normalization::evaluate_half_layer(&operands, (&attributes, &seed_wide), brain)
    } else {
        typed_normalization::evaluate(family, &operands, (&attributes, Some(&seed_wide)), true)
    }
    .expect("normalization fixture")
    .stored_gradients(&fixture, brain);
    let (output, gradients) = evaluation.midpoints();

    Scenario {
        name: format!("half_{}_{name}", if brain { "bf16" } else { "f16" }),
        output: packed(
            &output.iter().map(|&value| value as f32).collect::<Vec<_>>(),
            &shape,
            brain,
            false,
        ),
        gradients: gradients
            .iter()
            .zip(fixture.bases())
            .map(|(values, base)| {
                packed(
                    &values.iter().map(|&value| value as f32).collect::<Vec<_>>(),
                    base.shape(),
                    brain,
                    false,
                )
            })
            .collect(),
        fixture,
        attributes,
        seed,
        brain,
    }
}

fn operands(fixture: &Fixture, brain: bool) -> Vec<WideOperand> {
    crate::correctness::oracle::half_storage::logical_operands(fixture, brain)
}

pub(in crate::correctness) fn compare(
    family: &str,
    scenario: &Scenario,
    actual: &[EncodedTensor],
    slot: Option<usize>,
) -> ComparisonOutcome {
    let expected = slot.map_or(&scenario.output, |slot| &scenario.gradients[slot]);
    if mixed::is_mixed(&scenario.name) {
        return mixed::compare(scenario, (actual, std::slice::from_ref(expected)), slot);
    }

    let structure = compare_structure(actual, std::slice::from_ref(expected));
    if structure.status() != CheckStatus::Pass {
        return structure;
    }

    let operands = operands(&scenario.fixture, scenario.brain);
    let seed: Vec<_> = scenario
        .seed
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let evaluation = if family == "layer_norm" && slot.is_some() {
        typed_normalization::evaluate_half_layer(
            &operands,
            (&scenario.attributes, &seed),
            scenario.brain,
        )
    } else {
        typed_normalization::evaluate(family, &operands, (&scenario.attributes, Some(&seed)), true)
    }
    .expect("normalization fixture")
    .stored_gradients(&scenario.fixture, scenario.brain);
    let accepted = evaluation.accepts_half(actual[0].bytes(), slot, scenario.brain);

    ComparisonOutcome {
        status: if accepted {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        reason: (!accepted).then(|| "normalization outside opmath enclosure".into()),
        metrics: None,
    }
}

#[cfg(test)]
mod tests;
