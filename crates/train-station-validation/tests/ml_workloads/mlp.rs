//! Independent dense-layer arithmetic and complete B1 trajectory checker sensitivity.
use train_station_examples::layers::Activation;
use train_station_validation::ml_workload::{MlpOptimizer, MlpSpec, Workload};

use super::adaptive::independent;
use super::budget::{A_PRIORI_C, Packs, judge};

/// The scalar activation and its derivative, from the defining mathematical expression.
fn activate(activation: Activation, value: f64) -> (f64, f64) {
    match activation {
        Activation::Relu => (value.max(0.0), f64::from(value > 0.0)),
        Activation::Gelu => {
            let scale = (2.0 / std::f64::consts::PI).sqrt();
            let tangent = (scale * (value + 0.044715 * value.powi(3))).tanh();
            let slope = scale * (1.0 + 3.0 * 0.044715 * value * value);
            (
                0.5 * value * (1.0 + tangent),
                0.5 * (1.0 + tangent) + 0.5 * value * (1.0 - tangent * tangent) * slope,
            )
        }
        Activation::Tanh => {
            let tangent = value.tanh();
            (tangent, 1.0 - tangent * tangent)
        }
    }
}

/// Explicit two-affine/activation/MSE sums and reverse derivatives for one batch.
pub(super) fn batch(
    spec: &MlpSpec,
    parameters: &[Vec<f64>],
    (input, target, total_rows): (&[f64], &[f64], usize),
) -> (f64, Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let [inputs, hidden, outputs] = spec.widths;
    let rows = input.len() / inputs;
    let mut gradients: Vec<_> = parameters
        .iter()
        .map(|parameter| vec![0.0; parameter.len()])
        .collect();
    let mut input_gradient = vec![0.0; input.len()];
    let mut prediction = Vec::with_capacity(rows * outputs);
    let mut loss = 0.0;
    let denominator = (total_rows * outputs) as f64;

    for row in 0..rows {
        let activation: Vec<_> = (0..hidden)
            .map(|unit| {
                let sum = (0..inputs).fold(parameters[1][unit], |sum, feature| {
                    sum + input[row * inputs + feature] * parameters[0][unit * inputs + feature]
                });
                activate(spec.activation, sum)
            })
            .collect();
        let mut hidden_gradient = vec![0.0; hidden];

        for output in 0..outputs {
            let value = (0..hidden).fold(parameters[3][output], |sum, unit| {
                sum + activation[unit].0 * parameters[2][output * hidden + unit]
            });
            prediction.push(value);
            let difference = value - target[row * outputs + output];
            loss += difference * difference / denominator;
            let seed = 2.0 * difference / denominator;
            gradients[3][output] += seed;

            for unit in 0..hidden {
                gradients[2][output * hidden + unit] += seed * activation[unit].0;
                hidden_gradient[unit] += seed * parameters[2][output * hidden + unit];
            }
        }

        for unit in 0..hidden {
            let seed = hidden_gradient[unit] * activation[unit].1;
            gradients[1][unit] += seed;
            for feature in 0..inputs {
                gradients[0][unit * inputs + feature] += seed * input[row * inputs + feature];
                input_gradient[row * inputs + feature] +=
                    seed * parameters[0][unit * inputs + feature];
            }
        }
    }

    (loss, gradients, prediction, input_gradient)
}

#[test]
fn independent_mlp_checker_rejects_each_update_group_and_absent_gradient_faults() {
    let rows = super::rows::rows().into_iter().filter(|row| {
        !row.invariance_only
            && matches!(&row.spec.workload, Workload::Mlp(spec) if matches!(spec.settings, MlpOptimizer::AdamW(_)))
    });

    let mut checked = 0;
    for row in rows {
        checked += 1;
        let data = super::data::generate(&row.spec, super::rows::SEEDS[0], row.plan);
        let expected = independent(&row.spec, &data);
        let exact: Vec<_> = expected.iter().map(|value| *value as f32).collect();
        let layout = row.spec.layout();

        let baseline = judge(
            &layout,
            Packs {
                candidate: &exact,
                reference: &exact,
                shadow: &expected,
            },
            A_PRIORI_C,
        );

        assert_eq!(baseline.candidate_failures(), 0, "{} baseline", row.name);
        assert_eq!(baseline.reference_failures(), 0, "{} baseline", row.name);

        let mut offset = 0;
        for segment in &layout {
            let elements = if segment.group.is_exact() {
                segment.len
            } else {
                1
            };

            for element in 0..elements {
                let mut bad = exact.clone();
                bad[offset + element] += 1.0;

                let verdict = judge(
                    &layout,
                    Packs {
                        candidate: &bad,
                        reference: &bad,
                        shadow: &expected,
                    },
                    A_PRIORI_C,
                );

                assert!(
                    verdict.candidate_failures() > 0 && verdict.reference_failures() > 0,
                    "{} step{} {:?} element{}",
                    row.name,
                    segment.step,
                    segment.group,
                    element
                );
            }

            offset += segment.len;
        }
    }

    assert_eq!(checked, 6, "all six B1 parity MLP rows");
}
