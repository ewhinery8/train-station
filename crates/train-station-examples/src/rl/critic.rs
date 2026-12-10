//! What the off-policy learners share: the Bellman target, a pair of critics with their slowly
//! moving target copies, and the policy network whose output layer starts small.
use train_station::{F32_DTYPE, Tensor, TensorError, no_grad};

use crate::ExampleError;
use crate::layers::Activation;
use crate::layers::feedforward::Feedforward;
use crate::layers::linear::{Linear, LinearShape};
use crate::losses::mse_loss;
use crate::optimizers::{AdamW, AdamWSettings};
use crate::store::{Builder, Initializer, Parameters};

/// Factor on the usual `1/sqrt(fan_in)` standard deviation of a policy's output layer, so an
/// untrained policy acts near zero and `tanh` starts in its linear range, not saturated at a
/// bound where the gradient to the actor would vanish.
pub const OUTPUT_SCALE: f32 = 0.1;

/// The one-step Bellman target `r + gamma (1 - terminated) next_value`, all `[B, 1]` and
/// detached. Only `terminated` (a delivery) removes the bootstrap; a lane that merely reached
/// the time limit was not at the end of the task, so its next state still has value.
pub fn bellman_target(
    (rewards, terminated): (&Tensor, &Tensor),
    next_value: &Tensor,
    discount: f32,
) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let continuing = terminated.cast(&F32_DTYPE)?.neg()?.add_scalar(1.0f32)?;
    let bootstrap = next_value.mul(&continuing)?.mul_scalar(discount)?;
    rewards.add(&bootstrap)
}

/// AdamW without weight decay at `learning_rate`, the optimizer of the off-policy learners.
pub const fn adam(learning_rate: f32) -> AdamWSettings {
    AdamWSettings {
        learning_rate,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.0,
        amsgrad: false,
    }
}

/// Target-policy smoothing: `clamp(action + clamp(std * noise, -clip, clip), -1, 1)`, detached.
/// `noise` is standard normal, and the clip bounds how far the smoothing can move the action,
/// so the target critic is evaluated near the policy's action and not at an arbitrary one.
pub fn smoothed_action(
    action: &Tensor,
    noise: &Tensor,
    (std, clip): (f32, f32),
) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let smoothing = noise.mul_scalar(std)?.clamp(-clip, clip)?;
    action.add(&smoothing)?.clamp(-1.0, 1.0)
}

/// A feed-forward policy network over `widths = [in, h1, ..., out]` whose last layer starts
/// [`OUTPUT_SCALE`] times smaller than an ordinary [`Feedforward`] layer. Apply `tanh` to its
/// output to bound an action.
pub fn actor_network(
    builder: &mut Builder,
    name: &str,
    (widths, activation): (&[usize], Activation),
) -> Result<Feedforward, ExampleError> {
    let last = widths.len().saturating_sub(2);
    let mut layers = Vec::with_capacity(last + 1);

    for (index, pair) in widths.windows(2).enumerate() {
        let layer_name = format!("{name}.{index}");
        layers.push(if index == last {
            let scale = OUTPUT_SCALE / (pair[0] as f32).sqrt();
            Linear {
                weight: builder.normal(
                    &format!("{layer_name}.weight"),
                    (&[pair[1], pair[0]], scale),
                )?,
                bias: Some(builder.constant(&format!("{layer_name}.bias"), (&[pair[1]], 0.0))?),
            }
        } else {
            let shape = LinearShape {
                input: pair[0],
                output: pair[1],
                bias: true,
            };
            Linear::new(builder, &layer_name, shape)?
        });
    }
    Ok(Feedforward { layers, activation })
}

/// Two critics `Q1` and `Q2` of one layout and independent initial values, plus a slowly
/// moving target copy of each. Taking the smaller of the two target values (clipped double-Q)
/// counters the over-estimation a single critic gets from maximizing over its own errors.
/// A critic reads `concatenate([observation, action])` and returns `[batch, 1]`.
pub struct TwinCritic {
    network: Feedforward,
    /// The trained critics: tracked leaves.
    pub online: [Parameters; 2],
    /// Frozen independent copies, moved only by [`TwinCritic::soft_update`].
    pub target: [Parameters; 2],
}

impl TwinCritic {
    /// Two `[input_width, hidden, hidden, 1]` ReLU critics, each initialized from its own seed.
    /// The targets start as copies of the online values.
    pub fn new(input_width: usize, hidden: usize, seeds: [u64; 2]) -> Result<Self, ExampleError> {
        let widths = [input_width, hidden, hidden, 1];
        let build = |seed: u64| -> Result<(Feedforward, Parameters), ExampleError> {
            let mut builder = Builder::new(Initializer::random(seed));
            let network = Feedforward::new(&mut builder, "q", (&widths, Activation::Relu))?;
            Ok((network, builder.finish()))
        };

        // Both builds register the same names in the same order, so one layout reads both.
        let ((network, first), (_, second)) = (build(seeds[0])?, build(seeds[1])?);
        let target = [first.frozen_copy()?, second.frozen_copy()?];
        Ok(Self {
            network,
            online: [first, second],
            target,
        })
    }

    /// `Q(observation, action)` read from `store`, which is one critic's online, target or
    /// frozen-view parameters. The action enters through `concatenate`, so a gradient with
    /// respect to the action, and through it to whatever produced the action, flows when the
    /// store's values are constants.
    pub fn value(
        &self,
        store: &Parameters,
        (observations, actions): (&Tensor, &Tensor),
    ) -> Result<Tensor, TensorError> {
        let joined = Tensor::concatenate(&[observations, actions], 1)?;
        self.network.forward(store, &joined)
    }

    /// Both online values, attached to the graph.
    pub fn values(&self, pair: (&Tensor, &Tensor)) -> Result<[Tensor; 2], TensorError> {
        Ok([
            self.value(&self.online[0], pair)?,
            self.value(&self.online[1], pair)?,
        ])
    }

    /// `min(Q1'(s', a'), Q2'(s', a'))` of the target critics, detached.
    pub fn target_minimum(&self, pair: (&Tensor, &Tensor)) -> Result<Tensor, TensorError> {
        let _guard = no_grad();
        let first = self.value(&self.target[0], pair)?;
        first.minimum(&self.value(&self.target[1], pair)?)
    }

    /// `mse(Q1, y) + mse(Q2, y)` for the taken actions and a detached `target` `y`. The terms
    /// read disjoint parameters, so each critic receives the gradient of its own term only.
    pub fn loss(&self, pair: (&Tensor, &Tensor), target: &Tensor) -> Result<Tensor, TensorError> {
        let [first, second] = self.values(pair)?;
        mse_loss(&first, target)?.add(&mse_loss(&second, target)?)
    }

    /// Detached views of the online critics, to train an actor through them: their values are
    /// constants of the graph, while the path from the actor's action through the critic's
    /// layers to the actor's parameters stays differentiable. A view tracks the live values, so
    /// drop it before the critics change.
    pub fn frozen_online(&self) -> [Parameters; 2] {
        [self.online[0].frozen_view(), self.online[1].frozen_view()]
    }

    /// One AdamW per online critic.
    pub fn optimizers(&self, settings: AdamWSettings) -> Result<[AdamW; 2], ExampleError> {
        Ok([
            AdamW::new(settings, self.online[0].parameters())?,
            AdamW::new(settings, self.online[1].parameters())?,
        ])
    }

    /// One optimizer step per critic from the gradients a `loss(..).backward()` left in its
    /// parameters, then clears them. Each critic receives only its own term's gradient. The new
    /// values are evaluated, so the deferred history stays one update deep.
    pub fn step(&mut self, optimizers: &mut [AdamW; 2]) -> Result<(), ExampleError> {
        for (store, optimizer) in self.online.iter_mut().zip(optimizers) {
            let gradients = store.gradients();
            optimizer.step(store.parameters_mut(), &gradients)?;
            store.zero_gradients()?;
            for parameter in store.parameters() {
                parameter.eval()?;
            }
        }
        Ok(())
    }

    /// Polyak averaging of both targets: `target <- tau * online + (1 - tau) * target`. Both
    /// new stores are built before either is stored, so nothing changes on failure.
    pub fn soft_update(&mut self, tau: f32) -> Result<(), ExampleError> {
        let first = self.target[0].blended(&self.online[0], tau)?;
        let second = self.target[1].blended(&self.online[1], tau)?;
        self.target = [first, second];
        Ok(())
    }
}

/// The Double DQN value of the next states (van Hasselt et al., 2016,
/// <https://arxiv.org/abs/1509.06461>): the online scores `[B, A]` choose the action and the
/// target scores `[B, A]` value it, giving `[B, 1]`. Taking the maximum of one network's own
/// scores, as vanilla DQN does, picks the action whose value is most overestimated.
pub fn double_dqn_value(
    online_scores: &Tensor,
    target_scores: &Tensor,
) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let chosen = online_scores.argmax(Some(1), true)?;
    target_scores.gather(1, &chosen)
}
