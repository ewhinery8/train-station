//! Network plumbing for the reinforcement-learning programs: scaled initialization of a
//! multilayer perceptron, a learning rate that can change between updates, and one clipped
//! AdamW step over several networks.
use train_station::{Tensor, TensorError};

use crate::ExampleError;
use crate::layers::Activation;
use crate::layers::feedforward::Feedforward;
use crate::layers::linear::Linear;
use crate::optimizers::{AdamW, AdamWSettings, clip_global_norm};
use crate::store::{Builder, Parameters};

/// A [`Feedforward`] over `widths` whose hidden layers start with normal weights of standard
/// deviation `hidden_gain / sqrt(fan_in)` and whose last layer uses `output_gain / sqrt(fan_in)`;
/// biases are zero. This is the scale an orthogonal initialization with those gains has (the
/// library has no orthogonal initializer). PPO uses gains `sqrt(2)`, `0.01` for a policy head
/// and `1.0` for a value head (Andrychowicz et al., 2021, <https://arxiv.org/abs/2006.05990>).
pub fn mlp(
    builder: &mut Builder,
    name: &str,
    (widths, activation, gains): (&[usize], Activation, (f32, f32)),
) -> Result<Feedforward, ExampleError> {
    let (hidden_gain, output_gain) = gains;
    let last = widths.len() - 2;
    let mut layers = Vec::with_capacity(last + 1);
    for (index, pair) in widths.windows(2).enumerate() {
        let gain = if index == last {
            output_gain
        } else {
            hidden_gain
        };
        let scale = gain / (pair[0] as f32).sqrt();
        layers.push(Linear {
            weight: builder.normal(
                &format!("{name}.{index}.weight"),
                (&[pair[1], pair[0]], scale),
            )?,
            bias: Some(builder.constant(&format!("{name}.{index}.bias"), (&[pair[1]], 0.0))?),
        });
    }
    Ok(Feedforward { layers, activation })
}

/// AdamW as PPO uses it: betas (0.9, 0.999), no weight decay, and the given `epsilon`.
pub const fn adam_settings(learning_rate: f32, epsilon: f32) -> AdamWSettings {
    AdamWSettings {
        learning_rate,
        beta1: 0.9,
        beta2: 0.999,
        epsilon,
        weight_decay: 0.0,
        amsgrad: false,
    }
}

/// Changes the learning rate of `adam` and keeps its moments and step counts, so a schedule can
/// anneal it between updates.
pub fn set_learning_rate(adam: &mut AdamW, learning_rate: f32) -> Result<(), TensorError> {
    let settings = AdamWSettings {
        learning_rate,
        ..adam.settings()
    };
    let moments = [
        adam.first_moment().to_vec(),
        adam.second_moment().to_vec(),
        adam.second_moment_max().to_vec(),
    ];
    *adam = AdamW::from_parts(settings, adam.steps().to_vec(), moments)?;
    Ok(())
}

/// [`set_learning_rate`] for each optimizer of a run.
pub fn set_learning_rates(optimizers: &mut [AdamW], learning_rate: f32) -> Result<(), TensorError> {
    optimizers
        .iter_mut()
        .try_for_each(|adam| set_learning_rate(adam, learning_rate))
}

/// After a backward pass: clips the global gradient norm over both networks together to
/// `max_norm`, takes one AdamW step on each, and clears their gradients.
pub fn step_networks(
    [first, second]: [&mut Parameters; 2],
    [first_adam, second_adam]: &mut [AdamW; 2],
    max_norm: f32,
) -> Result<Tensor, ExampleError> {
    let mut gradients = first.gradients();
    let split = gradients.len();
    gradients.extend(second.gradients());
    let norm = clip_global_norm(&mut gradients, max_norm)?;

    let second_gradients = gradients.split_off(split);
    first_adam.step(first.parameters_mut(), &gradients)?;
    second_adam.step(second.parameters_mut(), &second_gradients)?;
    first.zero_gradients()?;
    second.zero_gradients()?;
    Ok(norm)
}
