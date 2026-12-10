//! B5 W04/W05/W06 four-update AdamW recipes. Inputs and observations retain their identities.

use train_station::{F32_DTYPE, Tensor};
use train_station_examples::optimizers::{AdamW, AdamWSettings};

use super::{Optimizer, OptimizerKind};
use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

pub(crate) const OPCODE: u32 = 26;
const PARAMETERS: usize = 12;
const UPDATES: usize = 4;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Recipe {
    variant: u32,
    control: u32,
}

impl Recipe {
    fn decode(words: &GraphWords) -> Result<Self, ValidationError> {
        if words.len() != 4
            || words.get(0)? != OPCODE
            || words.get(1)? != 1
            || words.get(2)? > 2
            || words.get(3)? > 3
        {
            return Err(ValidationError::setup(
                "B5 AdamW requires opcode 26, revision 1, variant and control",
            ));
        }
        Ok(Self {
            variant: words.get(2)?,
            control: words.get(3)?,
        })
    }

    fn active(self) -> usize {
        if self.control & 1 != 0 { 11 } else { 12 }
    }

    fn optimizer(self) -> Optimizer {
        Optimizer {
            kind: OptimizerKind::AdamW,
            parameters: self.active(),
        }
    }

    fn gradients(self, inputs: &[Tensor], update: usize) -> Vec<Option<Tensor>> {
        (0..PARAMETERS)
            .map(|parameter| {
                (parameter < self.active())
                    .then(|| inputs[PARAMETERS + update * PARAMETERS + parameter].clone())
            })
            .collect()
    }
}

/// Packed-provider inclusion only; the older opcode-7 timed grammar remains separate.
pub fn provider(operation: &str, attributes: &[u8]) -> Option<Optimizer> {
    if operation != "graph_probe" {
        return None;
    }

    let words = GraphWords::decode(attributes).ok()?;
    let recipe = Recipe::decode(&words).ok()?;
    (recipe.variant == 2).then(|| recipe.optimizer())
}

fn shape(parameter: usize) -> &'static [usize] {
    match parameter % 3 {
        0 => &[64, 64],
        1 => &[64],
        _ => &[8, 64],
    }
}

fn settings() -> AdamWSettings {
    AdamWSettings {
        learning_rate: 0.05,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-6,
        weight_decay: 0.2,
        amsgrad: false,
    }
}

fn validate(inputs: &[Tensor], recipe: Recipe) -> Result<(), ValidationError> {
    if inputs.len() != PARAMETERS * (1 + UPDATES) {
        return Err(ValidationError::setup(
            "B5 AdamW requires 12 parameters and four sets of 12 gradients",
        ));
    }

    for (ordinal, input) in inputs.iter().enumerate() {
        if input.dtype().identity() != F32_DTYPE.identity()
            || input.shape() != shape(ordinal % PARAMETERS)
            || !input.layout().is_contiguous()
            || input.layout().byte_offset() != 0
        {
            return Err(ValidationError::setup(
                "B5 AdamW input shape, dtype or layout differs",
            ));
        }
        if ordinal >= PARAMETERS
            && ordinal % PARAMETERS == 10
            && recipe.control & 2 != 0
            && input
                .logical_elements::<f32>()
                .map_err(operation_error)?
                .any(|value| value.to_bits() != 0)
        {
            return Err(ValidationError::setup(
                "B5 AdamW present-zero gradient must contain positive zero",
            ));
        }
    }

    Ok(())
}

pub(crate) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    let recipe = Recipe::decode(words)?;
    validate(inputs, recipe)?;
    let _guard = train_station::no_grad();
    let mut packet = vec![
        1,
        recipe.variant as i64,
        recipe.control as i64,
        UPDATES as i64,
        PARAMETERS as i64,
    ];

    if recipe.variant == 0 {
        separate(inputs, recipe, &mut packet)?;
    } else {
        let mut state = State::new(inputs)?;
        let runtime = train_station::default_runtime().map_err(operation_error)?;
        let fusion = (recipe.variant == 2)
            .then(|| super::definition(&runtime, recipe.optimizer()))
            .transpose()
            .map_err(operation_error)?;

        for update in 0..UPDATES {
            let gradients = recipe.gradients(inputs, update);
            if let Some(fusion) = &fusion {
                state.packed((&runtime, fusion), &gradients)?;
            } else {
                state.inplace(&gradients)?;
            }

            observe(
                (&state.parameters, &gradients),
                (&state.first, &state.second, &state.steps),
                &mut packet,
            )?;
        }
    }

    let count = packet.len();
    Tensor::from_iter(packet, &[count]).map_err(operation_error)
}

fn separate(
    inputs: &[Tensor],
    recipe: Recipe,
    packet: &mut Vec<i64>,
) -> Result<(), ValidationError> {
    let mut parameters: Vec<_> = inputs[..PARAMETERS].to_vec();
    let mut optimizer = AdamW::new(settings(), &parameters).map_err(operation_error)?;

    for update in 0..UPDATES {
        let gradients = recipe.gradients(inputs, update);
        optimizer
            .step(&mut parameters, &gradients)
            .map_err(operation_error)?;

        observe(
            (&parameters, &gradients),
            (
                optimizer.first_moment(),
                optimizer.second_moment(),
                optimizer.steps(),
            ),
            packet,
        )?;
    }

    Ok(())
}

struct State {
    parameters: Vec<Tensor>,
    first: Vec<Tensor>,
    second: Vec<Tensor>,
    steps: [u64; PARAMETERS],
}

impl State {
    fn new(inputs: &[Tensor]) -> Result<Self, ValidationError> {
        let zeros = || -> Result<Vec<Tensor>, ValidationError> {
            (0..PARAMETERS)
                .map(|parameter| Tensor::zeros(shape(parameter)).map_err(operation_error))
                .collect()
        };
        Ok(Self {
            parameters: inputs[..PARAMETERS].to_vec(),
            first: zeros()?,
            second: zeros()?,
            steps: [0; PARAMETERS],
        })
    }

    fn inplace(&mut self, gradients: &[Option<Tensor>]) -> Result<(), ValidationError> {
        let settings = settings();

        for (index, gradient) in gradients.iter().enumerate() {
            let Some(gradient) = gradient else { continue };
            self.steps[index] += 1;
            let coefficients = coefficients(self.steps[index]);

            self.parameters[index]
                .mul_scalar_(f64::from(coefficients[4]))
                .map_err(operation_error)?;
            self.first[index]
                .lerp_(gradient, f64::from(1.0 - settings.beta1))
                .map_err(operation_error)?;
            self.second[index]
                .mul_scalar_(f64::from(settings.beta2))
                .map_err(operation_error)?;
            self.second[index]
                .addcmul_scaled_(gradient, gradient, f64::from(1.0 - settings.beta2))
                .map_err(operation_error)?;

            let denominator = self.second[index]
                .sqrt()
                .and_then(|value| value.div_scalar(f64::from(coefficients[6])))
                .and_then(|value| value.add_scalar(f64::from(settings.epsilon)))
                .map_err(operation_error)?;
            self.parameters[index]
                .addcdiv_scaled_(
                    &self.first[index],
                    &denominator,
                    f64::from(-coefficients[7]),
                )
                .map_err(operation_error)?;
        }

        Ok(())
    }

    fn packed(
        &mut self,
        execution: (&train_station::Runtime, &train_station::Fusion),
        gradients: &[Option<Tensor>],
    ) -> Result<(), ValidationError> {
        let (runtime, fusion) = execution;
        let active = gradients
            .iter()
            .filter(|gradient| gradient.is_some())
            .count();
        let mut inputs = Vec::with_capacity(active * 4 + 8);

        for (index, gradient) in gradients.iter().enumerate() {
            let Some(gradient) = gradient else { continue };
            for value in [
                &self.parameters[index],
                gradient,
                &self.first[index],
                &self.second[index],
            ] {
                inputs.push(value.flatten(0, -1).map_err(operation_error)?);
            }
        }

        for coefficient in coefficients(self.steps[0] + 1) {
            inputs.push(Tensor::scalar(coefficient).map_err(operation_error)?);
        }

        let outputs = fusion
            .apply(runtime, &inputs.iter().collect::<Vec<_>>())
            .map_err(operation_error)?;

        for output in &outputs {
            output.eval().map_err(operation_error)?;
        }

        for (index, group) in outputs.as_chunks::<3>().0.iter().enumerate() {
            self.parameters[index] = group[0].reshape(shape(index)).map_err(operation_error)?;
            self.first[index] = group[1].reshape(shape(index)).map_err(operation_error)?;
            self.second[index] = group[2].reshape(shape(index)).map_err(operation_error)?;
            self.steps[index] += 1;
        }

        Ok(())
    }
}

fn coefficients(step: u64) -> [f32; 8] {
    let settings = settings();
    let correction1 = 1.0 - f64::from(settings.beta1).powi(step as i32);
    let correction2 = 1.0 - f64::from(settings.beta2).powi(step as i32);

    [
        settings.beta1,
        settings.beta2,
        1.0 - settings.beta1,
        1.0 - settings.beta2,
        1.0 - settings.learning_rate * settings.weight_decay,
        settings.epsilon,
        correction2.sqrt() as f32,
        (f64::from(settings.learning_rate) / correction1) as f32,
    ]
}

fn observe(
    arguments: (&[Tensor], &[Option<Tensor>]),
    state: (&[Tensor], &[Tensor], &[u64]),
    packet: &mut Vec<i64>,
) -> Result<(), ValidationError> {
    let (parameters, gradients) = arguments;
    let (first, second, steps) = state;

    for index in 0..PARAMETERS {
        packet.extend([steps[index] as i64, i64::from(gradients[index].is_some())]);
        observe_tensor(&parameters[index], packet)?;
        if let Some(gradient) = &gradients[index] {
            observe_tensor(gradient, packet)?;
        }
        observe_tensor(&first[index], packet)?;
        observe_tensor(&second[index], packet)?;
    }

    Ok(())
}

fn observe_tensor(tensor: &Tensor, packet: &mut Vec<i64>) -> Result<(), ValidationError> {
    packet.push(tensor.rank() as i64);
    packet.extend(tensor.shape().iter().map(|&extent| extent as i64));
    packet.push(tensor.numel() as i64);
    packet.extend(
        tensor
            .logical_elements::<f32>()
            .map_err(operation_error)?
            .map(|value| i64::from(value.to_bits())),
    );
    Ok(())
}

/// One immutable byte population feeds all three engines; no engine uses an independent RNG.
pub(crate) fn request(
    variant: u32,
    control: u32,
) -> Result<crate::worker::CaseRequest, ValidationError> {
    use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

    let attributes: Vec<_> = [OPCODE, 1, variant, control]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let recipe = Recipe::decode(&GraphWords::decode(&attributes)?)?;

    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for ordinal in 0..PARAMETERS * (1 + UPDATES) {
        let parameter = ordinal % PARAMETERS;
        let shape = shape(parameter);
        let count = shape.iter().product::<usize>();
        let population = if ordinal < PARAMETERS {
            ordinal
        } else {
            ordinal - PARAMETERS
        };

        let bytes: Vec<_> = (0..count)
            .flat_map(|index| {
                let value = if ordinal >= PARAMETERS && parameter == 10 && recipe.control & 2 != 0 {
                    0.0
                } else {
                    (((17 * index + 13 * population + 101) % 251) as f32 - 125.0) / 1024.0
                };
                value.to_le_bytes()
            })
            .collect();

        let id = format!("b5-adamw-{ordinal}");
        bases.push(StorageBase::new(&id, shape.to_vec(), bytes));

        let strides = if shape.len() == 1 {
            vec![4]
        } else {
            vec![256, 4]
        };
        tensors.push(FixtureTensor::new(
            id.clone(),
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id,
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Ok(crate::worker::CaseRequest::new(
        format!("workload-adamw-v{variant}-c{control}"),
        ("graph_probe", "1.0.0"),
        (attributes, Fixture::new(bases, tensors).encode()?),
    ))
}

#[cfg(test)]
mod tests;

mod prepared;
pub(crate) use prepared::Prepared;
