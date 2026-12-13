//! Generated values of a workload row. Every worker receives the same bytes: the data is made by
//! the examples' counter-based `Stream` and imported, never regenerated from a seed on one side.
use train_station::{Distribution, GeneratorState, Tensor};
use train_station_examples::data::Stream;
use train_station_validation::ml_workload::{
    DropoutSpec, ElementType, MaskKind, TransformerSpec, Workload, WorkloadSpec,
};

use crate::common::selection_rows::{Input, bool_in, f32_plain, i64_in};

/// The values of one input tensor.
#[derive(Clone)]
pub enum Values {
    F32(Vec<f32>),
    I64(Vec<i64>),
    Bool(Vec<u8>),
}

#[derive(Clone)]
pub struct Data {
    pub shapes: Vec<Vec<usize>>,
    pub values: Vec<Values>,
}

impl Data {
    /// Literal timing transport for the same typed workload inputs used by correctness.
    pub fn timing_fixture(&self) -> train_station_validation::Fixture {
        use train_station_validation::{
            Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
        };
        let mut bases = Vec::new();
        let mut tensors = Vec::new();

        for (ordinal, input) in self.inputs().into_iter().enumerate() {
            let name = format!("workload-input-{ordinal}");
            bases.push(StorageBase::typed(
                &name,
                input.dtype,
                (input.base_shape, input.bytes),
            ));

            tensors.push(FixtureTensor::new(
                &name,
                TensorLayout {
                    shape: input.view_shape,
                    byte_strides: input.strides,
                    byte_offset: input.offset,
                },
                TensorIdentity {
                    base_id: name.clone(),
                    leaf_id: None,
                    view_recipe: ViewRecipe::Identity,
                },
            ));
        }

        Fixture::new(bases, tensors)
    }

    /// Fresh fixture inputs (unchecked leaves: the worker creates its own).
    pub fn inputs(&self) -> Vec<Input> {
        self.shapes
            .iter()
            .zip(&self.values)
            .map(|(shape, values)| match values {
                Values::F32(values) => f32_plain(shape, values),
                Values::I64(values) => i64_in(shape, values),
                Values::Bool(values) => bool_in(shape, values),
            })
            .collect()
    }

    /// The same data with every update's microbatches joined into one batch (F32 inputs only).
    pub fn concatenated(&self, parameters: usize, (per_step, steps): (usize, usize)) -> Data {
        let mut shapes: Vec<Vec<usize>> = self.shapes[..parameters].to_vec();
        let mut values: Vec<Values> = self.values[..parameters].to_vec();

        for step in 0..steps {
            let start = parameters + step * per_step;

            for role in 0..2 {
                let mut rows = 0;
                let mut joined = Vec::new();

                for batch in 0..per_step / 2 {
                    let index = start + 2 * batch + role;
                    rows += self.shapes[index][0];
                    let Values::F32(part) = &self.values[index] else {
                        unreachable!("microbatches are F32")
                    };
                    joined.extend_from_slice(part);
                }

                shapes.push(vec![rows, self.shapes[start + role][1]]);
                values.push(Values::F32(joined));
            }
        }

        Data { shapes, values }
    }
}

/// How a row picks labels: the ignore value sits at every position `(i + step) % 4 == 0`
/// unless the whole batch is ignored.
#[derive(Clone, Copy)]
pub struct LabelPlan {
    pub ignored: Option<i64>,
    pub all_ignored: bool,
}

fn draw(stream: &mut Stream, shape: &[usize], scale: f32) -> Vec<f32> {
    stream
        .normal(shape, scale)
        .and_then(|tensor| tensor.to_vec::<f32>())
        .expect("seeded normal draw")
}

fn uniform(stream: &mut Stream, count: usize) -> Vec<f32> {
    stream
        .uniform(&[count])
        .and_then(|tensor| tensor.to_vec::<f32>())
        .expect("seeded uniform draw")
}

/// Values for every input of `spec`: weights scaled by `1/sqrt(fan_in)`, nonzero biases,
/// standard-normal batches, class weights in `[0.5, 2)` and labels per `plan`.
pub fn generate(spec: &WorkloadSpec, seed: u64, plan: LabelPlan) -> Data {
    match &spec.workload {
        Workload::Transformer(body) if body.tied_output => super::transformer::data(spec),
        Workload::Lstm(_) => super::lstm::data(spec),
        Workload::Gru(_) => super::gru::data(spec),
        Workload::Rnn(_) => super::rnn::data(spec),
        Workload::GroupNorm(_) => super::group_norm::data(spec),
        Workload::Embedding(_) => super::embedding::data(spec),
        Workload::Bce(_) => super::bce::data(spec),
        Workload::Kl(_) => super::kl::data(spec),
        Workload::Regression(_) => super::regression::data(spec),
        Workload::Mlp(_) | Workload::ClassLoss(_) => generate_dense(spec, seed, plan),
        Workload::Cnn(_) | Workload::Norm(_) | Workload::Transformer(_) => {
            generate_networks(spec, seed)
        }
    }
}

fn generate_dense(spec: &WorkloadSpec, seed: u64, plan: LabelPlan) -> Data {
    let mut stream = Stream::new(seed);
    let inputs = spec.input_specs();
    let mut values = Vec::new();
    let mut label_step = 0;

    for (index, input) in inputs.iter().enumerate() {
        let count: usize = input.shape.iter().product();

        values.push(match (&spec.workload, input.element) {
            (Workload::ClassLoss(class), ElementType::I64) => {
                let draws = uniform(&mut stream, count);
                let step = label_step;
                let labels = draws.iter().enumerate().map(|(position, draw)| {
                    let class_index =
                        ((draw * class.classes as f32) as i64).min(class.classes as i64 - 1);
                    let hit = (position + step) % 4 == 0;
                    match (plan.ignored, plan.all_ignored || hit) {
                        (Some(ignored), true) => ignored,
                        _ => class_index,
                    }
                });

                label_step += 1;
                Values::I64(labels.collect())
            }
            (Workload::Mlp(mlp), ElementType::F32) => {
                let parameters = mlp.parameter_shapes().len();
                let scale = if index < parameters {
                    // Weights by fan-in; biases and the unused vector at 0.3.
                    if input.shape.len() == 2 {
                        1.0 / (input.shape[1] as f32).sqrt()
                    } else {
                        0.3
                    }
                } else if (index - parameters) % 2 == 0 {
                    1.0
                } else {
                    0.5
                };

                Values::F32(draw(&mut stream, &input.shape, scale))
            }
            (Workload::ClassLoss(class), ElementType::F32) => {
                if input.shape.len() == 2 {
                    Values::F32(draw(&mut stream, &input.shape, 1.5))
                } else {
                    let uniforms = uniform(&mut stream, class.classes);
                    Values::F32(uniforms.iter().map(|value| 0.5 + 1.5 * value).collect())
                }
            }
            _ => unreachable!("dense workloads have MLP or class-loss inputs"),
        });
    }

    Data {
        shapes: inputs.into_iter().map(|input| input.shape).collect(),
        values,
    }
}

/// An initial parameter or state tensor, by role: gains near one, running means small, running
/// variances positive, embedding rows unit scale, weights by fan-in and everything else
/// (biases, shifts, the gate) at 0.3.
fn parameter(stream: &mut Stream, (name, shape): (&str, &[usize])) -> Vec<f32> {
    if name.ends_with(".gain") {
        draw(stream, shape, 0.2)
            .iter()
            .map(|value| 1.0 + value)
            .collect()
    } else if name.ends_with("running_mean") {
        draw(stream, shape, 0.2)
    } else if name.ends_with("running_variance") {
        uniform(stream, shape.iter().product())
            .iter()
            .map(|value| 0.5 + value)
            .collect()
    } else if name == "emb" {
        draw(stream, shape, 1.0)
    } else if name.ends_with(".weight") {
        let fan_in: usize = shape[1..].iter().product();
        draw(stream, shape, 1.0 / (fan_in as f32).sqrt())
    } else {
        draw(stream, shape, 0.3)
    }
}

/// The inverted-dropout keep-scale tensor for `shape` at `key`, computed from the raw uniform
/// draws and the definition (zero below the rate, `1 / (1 - rate)` at or above it, all zero at
/// rate one), independently of the examples' `Dropout`; and the key after the call.
fn keep_scale(
    dropout: DropoutSpec,
    shape: &[usize],
    key: GeneratorState,
) -> (Vec<f32>, GeneratorState) {
    let count: usize = shape.iter().product();
    let next = key.advance(count as u64).expect("key advance");

    if dropout.rate >= 1.0 {
        return (vec![0.0; count], next);
    }

    let draws = Tensor::uniform(shape, key, Distribution::uniform(0.0, 1.0))
        .and_then(|tensor| tensor.to_vec::<f32>())
        .expect("seeded uniform draw");
    let scale = 1.0f32 / (1.0 - dropout.rate);
    let keep = draws
        .iter()
        .map(|value| if *value >= dropout.rate { scale } else { 0.0 });

    (keep.collect(), next)
}

/// Token ids in `[0, vocabulary)`; a small vocabulary repeats tokens within a batch.
fn token_ids(stream: &mut Stream, shape: &[usize], vocabulary: usize) -> Vec<i64> {
    let count: usize = shape.iter().product();
    uniform(stream, count)
        .iter()
        .map(|value| ((value * vocabulary as f32) as i64).min(vocabulary as i64 - 1))
        .collect()
}

/// A per-sample padding mask (sample `b` sees `keys - 2 b` keys) ANDed with a bottom-right
/// window (`key <= query + keys - queries`): every query keeps key 0, so no row is fully masked.
fn explicit_mask(spec: &TransformerSpec) -> Vec<u8> {
    let (queries, keys) = (spec.queries, spec.keys);
    let mut mask = Vec::new();

    for sample in 0..spec.batch {
        let length = keys.saturating_sub(2 * sample).max(1);

        for query in 0..queries {
            for key in 0..keys {
                let inside = key + queries <= query + keys;
                mask.push(u8::from(key < length && inside));
            }
        }
    }

    mask
}

fn parameters_of(workload: &Workload) -> Vec<(String, Vec<usize>)> {
    match workload {
        Workload::Cnn(cnn) => cnn.parameter_shapes(),
        Workload::Norm(norm) => norm.parameter_shapes(),
        Workload::Transformer(transformer) => transformer.parameter_shapes(),
        Workload::Lstm(_)
        | Workload::Gru(_)
        | Workload::Rnn(_)
        | Workload::GroupNorm(_)
        | Workload::Embedding(_)
        | Workload::Mlp(_)
        | Workload::ClassLoss(_)
        | Workload::Regression(_)
        | Workload::Bce(_)
        | Workload::Kl(_) => {
            unreachable!("network workloads")
        }
    }
}

/// Parameters (and state), then the per-update data in the order of `input_specs`.
fn generate_networks(spec: &WorkloadSpec, seed: u64) -> Data {
    let mut stream = Stream::new(seed);
    let inputs = spec.input_specs();
    let mut values: Vec<Values> = parameters_of(&spec.workload)
        .iter()
        .map(|(name, shape)| Values::F32(parameter(&mut stream, (name, shape))))
        .collect();

    // The shape of the input about to be generated.
    let shape_of = |values: &Vec<Values>| inputs[values.len()].shape.clone();

    match &spec.workload {
        Workload::Cnn(_) => {
            for _ in 0..spec.steps {
                for scale in [1.0, 0.5] {
                    let shape = shape_of(&values);
                    values.push(Values::F32(draw(&mut stream, &shape, scale)));
                }
            }
        }
        Workload::Norm(norm) => {
            let mut key = norm
                .dropout
                .map(|dropout| GeneratorState::new(dropout.seed).with_counter(0));

            for _ in 0..spec.steps {
                for scale in [1.0, 0.5] {
                    let shape = shape_of(&values);
                    values.push(Values::F32(draw(&mut stream, &shape, scale)));
                }

                if let (Some(dropout), Some(current)) = (norm.dropout, key) {
                    let (keep, next) = keep_scale(dropout, &shape_of(&values), current);
                    key = Some(next);
                    values.push(Values::F32(keep));
                }
            }

            let shape = shape_of(&values);
            values.push(Values::F32(draw(&mut stream, &shape, 1.0)));
        }
        Workload::Transformer(transformer) => {
            for _ in 0..spec.steps {
                let shape = shape_of(&values);
                values.push(Values::I64(token_ids(
                    &mut stream,
                    &shape,
                    transformer.vocabulary,
                )));

                if transformer.mask == MaskKind::Explicit {
                    let shape = shape_of(&values);
                    values.push(Values::I64(token_ids(
                        &mut stream,
                        &shape,
                        transformer.vocabulary,
                    )));
                    values.push(Values::Bool(explicit_mask(transformer)));
                }

                let shape = shape_of(&values);
                values.push(Values::F32(draw(&mut stream, &shape, 0.5)));
            }
        }
        Workload::Lstm(_)
        | Workload::Gru(_)
        | Workload::Rnn(_)
        | Workload::GroupNorm(_)
        | Workload::Embedding(_)
        | Workload::Mlp(_)
        | Workload::ClassLoss(_)
        | Workload::Regression(_)
        | Workload::Bce(_)
        | Workload::Kl(_) => {
            unreachable!("network workloads")
        }
    }

    assert_eq!(values.len(), inputs.len(), "one value per input");

    Data {
        shapes: inputs.into_iter().map(|input| input.shape).collect(),
        values,
    }
}

/// Position of the first per-update input and the number of inputs per update, for a workload
/// whose update data starts after its parameters (the planted-fault and divergence helpers).
pub fn update_inputs(spec: &WorkloadSpec) -> (usize, usize) {
    let parameters = parameters_of(&spec.workload).len();
    let per_update = match &spec.workload {
        Workload::Norm(norm) => 2 + usize::from(norm.dropout.is_some()),
        Workload::Transformer(transformer) if transformer.mask == MaskKind::Explicit => 4,
        _ => 2,
    };

    (parameters, per_update)
}
