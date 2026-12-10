//! Normalization layers. Layer and RMS normalization use the fused F32 CPU operations (one
//! pass, no stored intermediates) and have a readable composition beside them
//! ([`layer_norm_composed`], [`rms_norm_composed`]) that the tests and the fused-execution
//! tutorial compare against. Batch normalization has no fused operation: it is composed from
//! `mean`, `var` and `rsqrt` with running statistics the application owns.
use train_station::{ErrorKind, ReduceOptions, Tensor, TensorError, VarOptions, no_grad};

use super::Mode;
use crate::ExampleError;
use crate::store::{Buffer, Builder, Param, Parameters};

/// Epsilon of `Tensor::layer_norm` and of [`BatchNorm`].
pub const EPSILON: f32 = 1e-5;
/// Epsilon of `Tensor::rms_norm`.
pub const RMS_EPSILON: f32 = f32::EPSILON;

/// `(x - mean) / sqrt(var + epsilon) * gain + shift` over the last dimension, with the
/// biased (divide by `n`) variance, written as separate Tensor operations.
pub fn layer_norm_composed(
    input: &Tensor,
    gain: &Tensor,
    shift: &Tensor,
) -> Result<Tensor, TensorError> {
    let last = [-1isize];
    let mean = input.mean_dims(&ReduceOptions::new(last, true))?;
    let variance = input.var_dims(&VarOptions::new(last, true, 0))?;
    let scale = variance.add(&Tensor::scalar(EPSILON)?)?.rsqrt()?;
    input.sub(&mean)?.mul(&scale)?.mul(gain)?.add(shift)
}

/// `x / sqrt(mean(x^2) + epsilon) * gain` over the last dimension.
pub fn rms_norm_composed(input: &Tensor, gain: &Tensor) -> Result<Tensor, TensorError> {
    let mean_square = input
        .square()?
        .mean_dims(&ReduceOptions::new([-1isize], true))?;
    let scale = mean_square.add(&Tensor::scalar(RMS_EPSILON)?)?.rsqrt()?;
    input.mul(&scale)?.mul(gain)
}

/// `torch.nn.LayerNorm`: fused layer normalization over the last dimension `[..., width]` with gain and shift.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LayerNorm {
    pub gain: Param,
    pub shift: Param,
    pub width: usize,
}

impl LayerNorm {
    pub fn new(builder: &mut Builder, name: &str, width: usize) -> Result<Self, ExampleError> {
        Ok(Self {
            gain: builder.constant(&format!("{name}.gain"), (&[width], 1.0))?,
            shift: builder.constant(&format!("{name}.shift"), (&[width], 0.0))?,
            width,
        })
    }

    pub fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        input.layer_norm(
            &[self.width],
            Some(&store.value(self.gain)),
            Some(&store.value(self.shift)),
        )
    }
}

/// `torch.nn.RMSNorm`: fused RMS normalization over the last dimension with a gain.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RmsNorm {
    pub gain: Param,
    pub width: usize,
}

impl RmsNorm {
    pub fn new(builder: &mut Builder, name: &str, width: usize) -> Result<Self, ExampleError> {
        Ok(Self {
            gain: builder.constant(&format!("{name}.gain"), (&[width], 1.0))?,
            width,
        })
    }

    pub fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        input.rms_norm_eps(
            &[self.width],
            Some(&store.value(self.gain)),
            f64::from(RMS_EPSILON),
        )
    }
}

/// `torch.nn.BatchNorm1d`/`BatchNorm2d`: per-channel batch normalization of `[batch, channels]`
/// or `[batch, channels, ...]` input, composed from public operations. Two non-trainable
/// [`Buffer`]s, the running mean and running variance (`[channels]`), live in the
/// [`Parameters`].
///
/// - `Mode::Train` normalizes with the batch mean and biased batch variance, and updates
///   `running = (1 - momentum) * running + momentum * batch_statistic` under `no_grad`; the
///   running variance uses the unbiased estimate `n / (n - 1)` times the biased one.
/// - `Mode::Inference` normalizes with the running statistics and changes nothing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct BatchNorm {
    pub gain: Param,
    pub shift: Param,
    pub running_mean: Buffer,
    pub running_variance: Buffer,
    pub channels: usize,
}

/// Weight of the batch statistic in each running-statistic update.
pub const MOMENTUM: f32 = 0.1;

impl BatchNorm {
    pub fn new(builder: &mut Builder, name: &str, channels: usize) -> Result<Self, ExampleError> {
        Ok(Self {
            gain: builder.constant(&format!("{name}.gain"), (&[channels], 1.0))?,
            shift: builder.constant(&format!("{name}.shift"), (&[channels], 0.0))?,
            running_mean: builder.buffer(&format!("{name}.running_mean"), (&[channels], 0.0))?,
            running_variance: builder
                .buffer(&format!("{name}.running_variance"), (&[channels], 1.0))?,
            channels,
        })
    }

    pub fn forward(
        &self,
        store: &mut Parameters,
        (input, mode): (&Tensor, Mode),
    ) -> Result<Tensor, TensorError> {
        // A channel axis of the wrong width would broadcast silently (a width-one axis) or
        // index past a rank-one shape, so both are refused before any statistic is read.
        if input.rank() < 2 || input.shape()[1] != self.channels {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "batch normalization needs input [batch, channels, ...] with the layer's channel count",
            ));
        }

        let mut broadcast = vec![1usize; input.rank()];
        broadcast[1] = self.channels;

        let (mean, variance) = match mode {
            Mode::Train => {
                let others: Vec<isize> =
                    (0..input.rank() as isize).filter(|&dim| dim != 1).collect();
                let mean = input.mean_dims(&ReduceOptions::new(others.clone(), true))?;
                let variance = input.var_dims(&VarOptions::new(others, true, 0))?;
                let count = input.numel() / self.channels;
                self.update_running(store, (&mean, &variance, count))?;
                (mean, variance)
            }
            Mode::Inference => (
                store.buffer(self.running_mean).reshape(&broadcast)?,
                store.buffer(self.running_variance).reshape(&broadcast)?,
            ),
        };

        let scale = variance.add(&Tensor::scalar(EPSILON)?)?.rsqrt()?;
        let gain = store.value(self.gain).reshape(&broadcast)?;
        let shift = store.value(self.shift).reshape(&broadcast)?;

        input.sub(&mean)?.mul(&scale)?.mul(&gain)?.add(&shift)
    }

    fn update_running(
        &self,
        store: &mut Parameters,
        (mean, variance, count): (&Tensor, &Tensor, usize),
    ) -> Result<(), TensorError> {
        if count < 2 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "batch normalization needs more than one value per channel in training",
            ));
        }

        let _guard = no_grad();
        let unbiased = variance
            .detach()
            .mul(&Tensor::scalar(count as f32 / (count - 1) as f32)?)?;

        for (buffer, batch) in [
            (self.running_mean, mean.detach()),
            (self.running_variance, unbiased),
        ] {
            let batch = batch
                .reshape(&[self.channels])?
                .mul(&Tensor::scalar(MOMENTUM)?)?;
            let running = store.buffer_mut(buffer);
            running.mul_(&Tensor::scalar(1.0 - MOMENTUM)?)?;
            running.add_(&batch)?;
        }

        Ok(())
    }
}
