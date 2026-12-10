//! The pieces of Soft Actor-Critic (Haarnoja et al., 2018, <https://arxiv.org/abs/1812.05905>)
//! that the shared [`TwinCritic`] does not have: a tanh-squashed Gaussian actor, the entropy
//! temperature that is learned instead of tuned, the soft critic target and the actor loss.
use train_station::{GradientOptions, Tensor, TensorError, no_grad};

use crate::ExampleError;
use crate::data::Stream;
use crate::layers::Activation;
use crate::layers::feedforward::Feedforward;
use crate::optimizers::AdamW;
use crate::rl::critic::{TwinCritic, actor_network, adam, bellman_target};
use crate::rl::heads::{soft_log_std, squashed_mode, squashed_sample};
use crate::rl::replay::Transitions;
use crate::store::{Builder, Initializer, Param, Parameters};

/// A policy that outputs the mean and a state-dependent log standard deviation of a Gaussian per
/// axis, and acts with the tanh of a draw, so every command lies in `(-1, 1)`.
pub struct SoftActor {
    network: Feedforward,
    /// The trained parameters: tracked leaves.
    pub store: Parameters,
    axes: usize,
}

impl SoftActor {
    /// An `[inputs, hidden, hidden, 2 * axes]` ReLU network with a small output layer: the first
    /// `axes` outputs are the mean, the rest the raw log standard deviation.
    pub fn new(
        seed: u64,
        (inputs, hidden, axes): (usize, usize, usize),
    ) -> Result<Self, ExampleError> {
        let mut builder = Builder::new(Initializer::random(seed));
        let widths = [inputs, hidden, hidden, 2 * axes];
        let network = actor_network(&mut builder, "pi", (&widths, Activation::Relu))?;
        Ok(Self {
            network,
            store: builder.finish(),
            axes,
        })
    }

    /// `(mean, log_std)`, both `[B, axes]`; the log standard deviation is bounded smoothly.
    pub fn distribution(&self, observations: &Tensor) -> Result<(Tensor, Tensor), TensorError> {
        let output = self.network.forward(&self.store, observations)?;
        let mean = output.narrow(1, 0, self.axes)?;
        let raw = output.narrow(1, self.axes as i64, self.axes)?;
        Ok((mean, soft_log_std(&raw)?))
    }

    /// A reparameterized `(action, log_prob)` for standard-normal `noise` `[B, axes]`, attached
    /// to the graph of the actor's parameters. Wrap in `no_grad` to act.
    pub fn sample(
        &self,
        observations: &Tensor,
        noise: &Tensor,
    ) -> Result<(Tensor, Tensor), TensorError> {
        let (mean, log_std) = self.distribution(observations)?;
        squashed_sample(&mean, &log_std, noise)
    }

    /// One optimizer step with the gradients of [`actor_update`]. The new values are evaluated,
    /// so the deferred history stays one update deep.
    pub fn step(
        &mut self,
        optimizer: &mut AdamW,
        gradients: &[Option<Tensor>],
    ) -> Result<(), ExampleError> {
        optimizer.step(self.store.parameters_mut(), gradients)?;
        for parameter in self.store.parameters() {
            parameter.eval()?;
        }
        Ok(())
    }

    /// A collection action: a draw of the policy, no gradient.
    pub fn act(&self, observations: &Tensor, noise: &mut Stream) -> Result<Tensor, TensorError> {
        let _guard = no_grad();
        let draw = noise.normal(&[observations.shape()[0], self.axes], 1.0)?;
        Ok(self.sample(observations, &draw)?.0)
    }

    /// The deterministic evaluation action `tanh(mean)`.
    pub fn mode(&self, observations: &Tensor) -> Result<Tensor, TensorError> {
        let _guard = no_grad();
        squashed_mode(&self.distribution(observations)?.0)
    }
}

/// The entropy temperature `alpha = exp(log_alpha)`, trained so the policy's entropy settles at
/// the target `-axes` (one nat of randomness lost per axis is the usual aim): entropy above the
/// target lowers alpha, entropy below it raises alpha.
pub struct Temperature {
    store: Parameters,
    log_alpha: Param,
    optimizer: AdamW,
    target_entropy: f32,
}

impl Temperature {
    /// Starts at `alpha = initial` and learns with AdamW at `learning_rate`.
    pub fn new((initial, axes): (f32, usize), learning_rate: f32) -> Result<Self, ExampleError> {
        let mut builder = Builder::new(Initializer::Blank);
        let log_alpha = builder.constant("log_alpha", (&[1], initial.ln()))?;
        let store = builder.finish();
        let optimizer = AdamW::new(adam(learning_rate), store.parameters())?;
        Ok(Self {
            store,
            log_alpha,
            optimizer,
            target_entropy: -(axes as f32),
        })
    }

    #[inline]
    pub const fn target_entropy(&self) -> f32 {
        self.target_entropy
    }

    /// `alpha` as a detached `[1]` Tensor: a constant in every other loss.
    pub fn alpha(&self) -> Result<Tensor, TensorError> {
        self.store.value(self.log_alpha).detach().exp()
    }

    /// `-mean(log_alpha * (log_prob + target_entropy))` with the bracket held constant: the
    /// gradient on `log_alpha` is `-(mean log_prob + target)`, positive when the entropy
    /// `-mean log_prob` exceeds the target, so descent lowers alpha then.
    pub fn loss(&self, log_prob: &Tensor) -> Result<Tensor, TensorError> {
        let gap = log_prob.detach().add_scalar(self.target_entropy)?;
        self.store.value(self.log_alpha).mul(&gap)?.mean()?.neg()
    }

    /// One optimizer step on [`Self::loss`] of the sampled `log_prob`.
    pub fn step(&mut self, log_prob: &Tensor) -> Result<(), ExampleError> {
        self.loss(log_prob)?.backward()?;
        let gradients = self.store.gradients();
        self.optimizer
            .step(self.store.parameters_mut(), &gradients)?;
        self.store.zero_gradients()?;
        for parameter in self.store.parameters() {
            parameter.eval()?;
        }
        Ok(())
    }
}

/// The critics' goal `y = r + gamma (1 - terminated) (min(Q1', Q2')(s', a') - alpha log pi(a'|s'))`,
/// a constant, with `a'` drawn from the current actor (there is no target actor). A terminated
/// row bootstraps nothing, entropy included; a time limit keeps both.
pub fn soft_target(
    (actor, critic): (&SoftActor, &TwinCritic),
    (batch, noise, alpha): (&Transitions, &Tensor, &Tensor),
    discount: f32,
) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let (next, log_prob) = actor.sample(&batch.final_observations, noise)?;
    let value = critic.target_minimum((&batch.final_observations, &next))?;
    let soft_value = value.sub(&log_prob.mul(alpha)?)?;
    bellman_target((&batch.rewards, &batch.terminated), &soft_value, discount)
}

/// The actor loss and what it produced.
pub struct ActorUpdate {
    /// `mean(alpha log pi(a|s) - min(Q1, Q2)(s, a))`, detached.
    pub loss: Tensor,
    /// `log pi(a|s)` of the draws, detached: the temperature's input.
    pub log_prob: Tensor,
    /// One per actor parameter.
    pub gradients: Vec<Option<Tensor>>,
}

/// The actor loss for a fresh draw `a ~ pi(.|s)` and its gradients for the actor's parameters
/// only. The critics are read through frozen views: their values are constants, the loss flows
/// through their layers to the action and from it to the actor, and no critic parameter gets a
/// gradient. `alpha` is a constant.
pub fn actor_update(
    (actor, critic): (&SoftActor, &TwinCritic),
    (observations, noise, alpha): (&Tensor, &Tensor, &Tensor),
) -> Result<ActorUpdate, ExampleError> {
    let frozen = critic.frozen_online();
    let (action, log_prob) = actor.sample(observations, noise)?;
    let pair = (observations, &action);
    let value = critic
        .value(&frozen[0], pair)?
        .minimum(&critic.value(&frozen[1], pair)?)?;
    let loss = log_prob.mul(alpha)?.sub(&value)?.mean()?;

    let inputs: Vec<&Tensor> = actor.store.parameters().iter().collect();
    let gradients = Tensor::gradients(&[&loss], &inputs, GradientOptions::default())?;

    // Evaluate before the views go away: the gradients read the critics' values.
    let (loss, log_prob) = (loss.detach(), log_prob.detach());
    loss.eval()?;
    log_prob.eval()?;
    for gradient in gradients.iter().flatten() {
        gradient.eval()?;
    }
    Ok(ActorUpdate {
        loss,
        log_prob,
        gradients,
    })
}
