//! Frozen W03 four-update geometry and a distinct externally seeded vector VJP control.

use train_station_examples::layers::Activation;
use train_station_examples::optimizers::AdamWSettings;

use super::census::Census;
use super::frozen::{
    BUDGETS, literal_fixture, permission_name, seed_fixture, staged, values_fixture, words,
};
use crate::ml_workload::{
    MlpOptimizer, MlpSpec, Precision, Scope, Workload, WorkloadSpec, words_to_bytes,
};
use crate::worker::stages::Stage;
use crate::worker::{TimingScope, TimingTicket};
use crate::{Fixture, ValidationError};

// Native-only conditioning selected the first passing integer divisor on 2 December 2026.
const VALUE_SEED: usize = 101;
const VALUE_DIVISOR: usize = 1405;

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    let origin = "workload-ppo64-step";
    for changing in [false, true] {
        let spec = specification(changing);
        let shapes = spec
            .input_specs()
            .into_iter()
            .map(|input| input.shape)
            .collect::<Vec<_>>();
        let fixture = fixture(&shapes, 0, (VALUE_SEED, VALUE_DIVISOR));
        for scope in [Scope::Forward, Scope::ForwardBackward, Scope::Update] {
            let attributes = words_to_bytes(&spec.to_scoped_words(scope)?);
            for lifecycle in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
                for (permission, workers) in BUDGETS {
                    let request = staged(
                        (
                            format!(
                                "{origin}-changing{changing}-scalar-loss-{scope:?}-{}-{}-w{workers}",
                                lifecycle.as_str(),
                                permission_name(permission)
                            ),
                            "graph_probe",
                        ),
                        Stage::new(attributes.clone(), fixture.clone(), None),
                        (
                            permission,
                            TimingTicket::new(lifecycle, 1, workers)
                                .with_tracking(0)
                                .with_warmup(u16::from(lifecycle == TimingScope::ForwardWarm)),
                        ),
                    )?;
                    census.insert(&request, origin)?;
                }
            }
        }
    }
    for batch in [64, 32, 1] {
        let shapes = [
            vec![64, 64],
            vec![64],
            vec![64, 64],
            vec![64],
            vec![batch, 64],
        ];
        for scope in [TimingScope::ForwardBackward, TimingScope::BackwardOnly] {
            for (permission, workers) in BUDGETS {
                let request = staged(
                    (
                        format!(
                            "{origin}-seeded-vector-batch{batch}-{}-{}-w{workers}",
                            scope.as_str(),
                            permission_name(permission)
                        ),
                        "graph_probe",
                    ),
                    Stage::new(
                        words(&[28, 1]),
                        values_fixture(&shapes, ("f32", 31), false),
                        Some(seed_fixture(&[batch, 64], "f32")),
                    ),
                    (
                        permission,
                        TimingTicket::new(scope, 1, workers).with_tracking(31),
                    ),
                )?;
                census.insert(&request, origin)?;
            }
        }
    }
    Ok(())
}

fn fixture(shapes: &[Vec<usize>], tracking: u8, (seed, divisor): (usize, usize)) -> Fixture {
    literal_fixture(shapes, ("f32", tracking), |index, ordinal| {
        (((17 * index + 13 * ordinal + seed) % 251) as f64 - 125.0) / divisor as f64
    })
}

fn specification(changing: bool) -> WorkloadSpec {
    WorkloadSpec {
        steps: 4,
        precision: Precision::F32,
        workload: Workload::Mlp(MlpSpec {
            widths: [64, 64, 64],
            activation: Activation::Relu,
            batches: if changing { vec![] } else { vec![64] },
            update_batches: if changing {
                vec![64, 32, 64, 1]
            } else {
                vec![]
            },
            settings: MlpOptimizer::AdamW(AdamWSettings {
                learning_rate: 0.05,
                beta1: 0.9,
                beta2: 0.99,
                epsilon: 1e-6,
                weight_decay: 0.2,
                amsgrad: false,
            }),
            unused_parameter: false,
            zero_gate: false,
            skip_zero_grad: false,
            adagrad_clock_offset: false,
        }),
    }
}

#[cfg(test)]
mod tests;
