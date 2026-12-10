//! Exact pinned layer-norm path conflicts; candidate interval bounds remain unchanged.

mod shape_paths;

use crate::correctness::dtype_half::{Scenario, compare_power, encode};
use crate::correctness::{CheckStatus, ComparisonOutcome, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, ValidationOperation};

pub(crate) const DECISION: &str = "DIV-half-layer-norm-native-paths-20261128";

pub(crate) fn is_shape_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    shape_paths::is_divergence(family, scenario, order)
}

pub(crate) fn is_divergence(family: &str, scenario: &Scenario, order: u32) -> bool {
    if shape_paths::is_divergence(family, scenario, order) {
        return true;
    }

    let multiple = !scenario.brain && order == 1 && scenario.name == "half_f16_multiple_axes";
    let selected = family == "layer_norm"
        && ((scenario.brain
            && ((order == 0 && scenario.name == "half_bf16_large_constant")
                || (order == 1
                    && matches!(
                        scenario.name.as_str(),
                        "half_bf16_tail" | "half_bf16_subnormal"
                    ))))
            || multiple);

    selected
        && scenario.fixture == frozen_fixture(scenario)
        && scenario.attributes
            == crate::contract::NormalizationWords([
                if multiple { 2 } else { 1 },
                3,
                1e-5f64.to_bits(),
            ])
            .encode()
        && scenario
            .seed
            .iter()
            .map(|value| value.to_bits())
            .eq((0..if multiple {
                12
            } else if order == 0 || scenario.name == "half_bf16_subnormal" {
                14
            } else {
                195
            })
                .map(|index| [-1.0f32, 0.25, 0.5, -0.75, 1.5][index % 5].to_bits()))
}

fn frozen_fixture(scenario: &Scenario) -> Fixture {
    let multiple = scenario.name == "half_f16_multiple_axes";
    let constant = scenario.name == "half_bf16_large_constant";
    let subnormal = scenario.name == "half_bf16_subnormal";
    let (rows, extent) = if multiple {
        (2, 6)
    } else if constant || subnormal {
        (2, 7)
    } else {
        (3, 65)
    };
    let shape = if multiple {
        vec![rows, 2, 3]
    } else {
        vec![rows, extent]
    };
    let affine = if multiple { vec![2, 3] } else { vec![extent] };
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (name, shape, values) in [
        (
            "input",
            shape,
            (0..rows * extent)
                .map(|index| {
                    if constant {
                        1e10f32
                    } else if subnormal {
                        crate::correctness::dtype_half::decode(1 + index as u16, true) as f32
                    } else {
                        ((index % 13) as f32 - 6.0) * 0.125
                    }
                })
                .collect::<Vec<_>>(),
        ),
        (
            "weight",
            affine.clone(),
            (0..extent)
                .map(|index| 0.5 + (index % 5) as f32 * 0.25)
                .collect(),
        ),
        ("bias", affine, vec![-0.25; extent]),
    ] {
        let (base, tensor) =
            crate::correctness::dtype_half::operand(name, &values, &shape, (scenario.brain, false));
        bases.push(base);
        tensors.push(tensor);
    }

    Fixture::new(bases, tensors)
}

pub(crate) fn covers(case: &SeedCase, scenario: &Scenario) -> bool {
    is_divergence(&case.family, scenario, case.derivative_order)
        && case.scenario == scenario.name
        && case.contract
            == crate::contract::LayerNormValidation::contract()
                .dtypes(&["f16", "bf16", "f32", "f64"])
        && case.fixture == scenario.fixture
        && case.attributes == scenario.attributes
        && typed_path(&case.path)
        && case
            .force_path
            .as_ref()
            .is_none_or(|(name, version)| typed_path(name) && version == "1.0.0")
        && !case.gap
        && !case.expected_error
        && case.expected_error_kind.is_none()
        && case.seed_wide.is_none()
        && case.seed.as_ref().is_some_and(|seed| {
            seed.iter()
                .map(|value| value.to_bits())
                .eq(scenario.seed.iter().map(|value| value.to_bits()))
        })
}

fn typed_path(name: &str) -> bool {
    matches!(
        name,
        "layer_norm_cpu_typed"
            | "layer_norm_cpu_typed_sse"
            | "layer_norm_cpu_typed_avx2"
            | "layer_norm_cpu_typed_avx512"
    )
}

pub(crate) fn forward(
    case: &SeedCase,
    scenario: &Scenario,
    (actual, native): (&[EncodedTensor], &[EncodedTensor]),
) -> ComparisonOutcome {
    if !covers(case, scenario) || case.derivative_order != 0 {
        return failure("layer-norm native forward conflict does not cover this case");
    }

    let independent = super::compare("layer_norm", scenario, actual, None);
    if independent.status() != CheckStatus::Pass {
        return independent;
    }

    if !is_divergence("layer_norm", scenario, 0) {
        return compare_power(actual, native, scenario.brain);
    }

    let direct = compare_power(actual, native, true);
    if direct.status() == CheckStatus::Pass {
        return direct;
    }

    let observed = [
        -57344.0, -86016.0, -114688.0, -143360.0, -172032.0, -57344.0, -86016.0,
    ];
    let target = EncodedTensor::new(
        vec![2, 7],
        observed
            .iter()
            .cycle()
            .take(14)
            .flat_map(|&value| encode(value, true).to_le_bytes())
            .collect(),
    );

    compare_power(native, &[target], true)
}

pub(crate) fn gradients(
    case: &SeedCase,
    scenario: &Scenario,
    (actual, native): (&[GradSlot], &[GradSlot]),
) -> (CheckStatus, Option<String>) {
    if !covers(case, scenario) || case.derivative_order != 1 {
        return (
            CheckStatus::Fail,
            Some("layer-norm native VJP conflict does not cover this case".into()),
        );
    }

    if actual.len() != scenario.gradients.len() || native.len() != actual.len() {
        return (
            CheckStatus::Fail,
            Some("layer-norm gradient slot count".into()),
        );
    }

    if is_shape_divergence("layer_norm", scenario, 1)
        && !shape_paths::matches_gradients(scenario, actual, native)
    {
        return (
            CheckStatus::Fail,
            Some("unobserved N10 layer-norm complete gradient publication".into()),
        );
    }

    for (slot, (actual, native)) in actual.iter().zip(native).enumerate() {
        let (GradSlot::Defined(actual), GradSlot::Defined(native)) = (actual, native) else {
            return (
                CheckStatus::Fail,
                Some("layer-norm gradient slot missing".into()),
            );
        };

        let independent = super::compare(
            "layer_norm",
            scenario,
            std::slice::from_ref(actual),
            Some(slot),
        );

        if independent.status() != CheckStatus::Pass {
            return (
                independent.status(),
                independent.reason().map(str::to_string),
            );
        }

        let compared = if slot == 1 {
            parameter_comparison(scenario, actual, native)
        } else {
            compare_power(
                std::slice::from_ref(actual),
                std::slice::from_ref(native),
                scenario.brain,
            )
        };

        if compared.status() != CheckStatus::Pass {
            return (compared.status(), compared.reason().map(str::to_string));
        }
    }

    (CheckStatus::Pass, None)
}

fn parameter_comparison(
    scenario: &Scenario,
    actual: &EncodedTensor,
    native: &EncodedTensor,
) -> ComparisonOutcome {
    if shape_paths::is_divergence("layer_norm", scenario, 1) {
        return shape_paths::parameter_comparison(scenario, actual, native);
    }

    if scenario.brain && scenario.name == "half_bf16_subnormal" {
        return subnormal_parameter_comparison(actual, native);
    }

    let target = if !scenario.brain {
        let forms = [
            [0x3c64u16, 0xb945, 0x2caf, 0x3307, 0x3707, 0xbc64],
            [0x3c64, 0xb944, 0x2cae, 0x3306, 0x3708, 0xbc64],
            [0x3c64, 0xb944, 0x2cae, 0x3306, 0x3704, 0xbc64],
        ];

        let encoded = forms.map(|form| {
            form.into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        });

        if native.shape() != [2, 3]
            || actual.bytes() != encoded[1].as_slice()
            || !encoded
                .iter()
                .any(|bytes| bytes.as_slice() == native.bytes())
        {
            return failure("unobserved layer-norm parameter thread publication");
        }

        actual.clone()
    } else {
        // These exact five residuals change sign between native DEFAULT/AVX2;
        // the composite fallback and independently centered canonical mean give zero.
        let residuals = [
            (6, 0xb0a1u16, 0x311au16),
            (19, 0xb1f1, 0x3267),
            (32, 0xb121, 0x319a),
            (45, 0x31a1, 0xb21a),
            (58, 0x3171, 0xb1e7),
        ];

        let mut bytes = native.bytes().to_vec();
        if native.shape() != [65] || bytes.len() != 130 || actual.bytes().len() != 130 {
            return failure("layer-norm conflict shape");
        }

        let observed: Vec<_> = residuals
            .iter()
            .map(|(index, _, _)| {
                u16::from_le_bytes(bytes[index * 2..index * 2 + 2].try_into().unwrap())
            })
            .collect();
        let avx2: Vec<_> = residuals.iter().map(|(_, bits, _)| *bits).collect();
        let default: Vec<_> = residuals.iter().map(|(_, _, bits)| *bits).collect();

        if observed != [0; 5] && observed != avx2 && observed != default {
            return failure("unobserved mixed layer-norm residual publication");
        }

        for (index, _, _) in residuals {
            let offset = index * 2;
            if actual.bytes()[offset..offset + 2] != [0, 0] {
                return failure("layer-norm native residual outside pinned paths");
            }
            bytes[offset..offset + 2].copy_from_slice(&[0, 0]);
        }

        EncodedTensor::new(native.shape().to_vec(), bytes)
    };

    compare_power(std::slice::from_ref(actual), &[target], scenario.brain)
}

fn subnormal_parameter_comparison(
    actual: &EncodedTensor,
    native: &EncodedTensor,
) -> ComparisonOutcome {
    let forms = [
        [0x016du16, 0x011e, 0x819e, 0, 0x018a, 0x811e, 0x816d],
        [0x016d, 0x011e, 0x819e, 0, 0x018a, 0x811e, 0x816e],
    ];
    let encoded = forms.map(|form| {
        form.into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    });

    if actual.shape() != [7]
        || native.shape() != [7]
        || !encoded
            .iter()
            .any(|bytes| bytes.as_slice() == native.bytes())
    {
        return failure("unobserved layer-norm subnormal parameter publication");
    }

    let target = EncodedTensor::new(vec![7], encoded[1].clone());
    compare_power(std::slice::from_ref(actual), &[target], true)
}

fn failure(reason: &str) -> ComparisonOutcome {
    ComparisonOutcome {
        status: CheckStatus::Fail,
        reason: Some(reason.into()),
        metrics: None,
    }
}

#[cfg(test)]
mod tests;
