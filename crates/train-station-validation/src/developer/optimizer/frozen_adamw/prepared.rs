//! Resettable numerical work; host packet collection follows the invocation boundary.

use train_station::plan::Fusion;
use train_station::{Runtime, Tensor};
use train_station_examples::optimizers::AdamW;

use super::{PARAMETERS, Recipe, State, UPDATES, observe, settings, validate};
use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

enum Parameters {
    Separate {
        parameters: Vec<Tensor>,
        optimizer: AdamW,
    },
    Fused(State),
}

struct Snapshot {
    parameters: Vec<Tensor>,
    gradients: Vec<Option<Tensor>>,
    first: Vec<Tensor>,
    second: Vec<Tensor>,
    steps: Vec<u64>,
}

pub(crate) struct Prepared {
    recipe: Recipe,
    inputs: Vec<Tensor>,
    state: Parameters,
    fusion: Option<Fusion>,
    snapshots: Vec<Snapshot>,
}

impl Prepared {
    pub(crate) fn publications(&self) -> Vec<Tensor> {
        match &self.state {
            Parameters::Separate {
                parameters,
                optimizer,
            } => parameters
                .iter()
                .chain(optimizer.first_moment())
                .chain(optimizer.second_moment())
                .cloned()
                .collect(),
            Parameters::Fused(state) => state
                .parameters
                .iter()
                .chain(&state.first)
                .chain(&state.second)
                .cloned()
                .collect(),
        }
    }

    pub(crate) fn new(
        runtime: &Runtime,
        inputs: &[Tensor],
        words: &GraphWords,
    ) -> Result<Self, ValidationError> {
        let recipe = Recipe::decode(words)?;
        validate(inputs, recipe)?;
        let state = Self::initial(inputs, recipe)?;

        let fusion = (recipe.variant == 2)
            .then(|| crate::developer::optimizer::definition(runtime, recipe.optimizer()))
            .transpose()
            .map_err(operation_error)?;

        Ok(Self {
            recipe,
            inputs: inputs.to_vec(),
            state,
            fusion,
            snapshots: Vec::new(),
        })
    }

    fn initial(inputs: &[Tensor], recipe: Recipe) -> Result<Parameters, ValidationError> {
        if recipe.variant == 0 {
            let parameters = inputs[..PARAMETERS].to_vec();
            let optimizer = AdamW::new(settings(), &parameters).map_err(operation_error)?;
            Ok(Parameters::Separate {
                parameters,
                optimizer,
            })
        } else {
            State::new(inputs).map(Parameters::Fused)
        }
    }

    /// Snapshot semantics preserve immutable inputs; resetting happens outside a warm clock.
    pub(crate) fn reset(&mut self) -> Result<(), ValidationError> {
        self.snapshots.clear();
        self.state = Self::initial(&self.inputs, self.recipe)?;
        Ok(())
    }

    pub(crate) fn invoke(
        &mut self,
        runtime: &Runtime,
        capture: bool,
    ) -> Result<(), ValidationError> {
        let _guard = train_station::no_grad();

        for update in 0..UPDATES {
            let gradients = self.recipe.gradients(&self.inputs, update);
            let (parameters, first, second, steps) = match &mut self.state {
                Parameters::Separate {
                    parameters,
                    optimizer,
                } => {
                    optimizer
                        .step(parameters, &gradients)
                        .map_err(operation_error)?;
                    (
                        &*parameters,
                        optimizer.first_moment(),
                        optimizer.second_moment(),
                        optimizer.steps(),
                    )
                }
                Parameters::Fused(state) => {
                    if let Some(fusion) = &self.fusion {
                        state.packed((runtime, fusion), &gradients)?;
                    } else {
                        state.inplace(&gradients)?;
                    }
                    (
                        &state.parameters,
                        &state.first[..],
                        &state.second[..],
                        &state.steps[..],
                    )
                }
            };

            for tensor in parameters.iter().chain(first).chain(second) {
                tensor.eval().map_err(operation_error)?;
                std::hint::black_box(tensor.layout().address_span());
            }

            if capture {
                self.snapshots.push(Snapshot {
                    parameters: parameters.to_vec(),
                    gradients,
                    first: first.to_vec(),
                    second: second.to_vec(),
                    steps: steps.to_vec(),
                });
            }
        }

        Ok(())
    }

    pub(crate) fn observe(&self) -> Result<Tensor, ValidationError> {
        if self.snapshots.len() != UPDATES {
            return Err(ValidationError::setup(
                "AdamW observation requires captured invocation",
            ));
        }

        let mut packet = vec![
            1,
            self.recipe.variant as i64,
            self.recipe.control as i64,
            UPDATES as i64,
            PARAMETERS as i64,
        ];

        for snapshot in &self.snapshots {
            observe(
                (&snapshot.parameters, &snapshot.gradients),
                (&snapshot.first, &snapshot.second, &snapshot.steps),
                &mut packet,
            )?;
        }

        let count = packet.len();
        Tensor::from_iter(packet, &[count]).map_err(operation_error)
    }
}

#[cfg(test)]
mod tests;
