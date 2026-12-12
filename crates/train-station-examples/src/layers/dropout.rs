//! Inverted dropout with an application-owned random key. The caller passes the key of the
//! next unreserved sample, receives the key after this call, and stores it in its own state:
//! a replay with the same key draws the same mask, and an evaluation call reserves nothing.
use train_station::{Distribution, ErrorKind, F32_DTYPE, GeneratorState, Tensor, TensorError};

use super::Mode;

/// `torch.nn.Dropout` with an application-owned random key instead of global random state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dropout {
    /// Probability of zeroing an element, in `[0, 1]`.
    pub rate: f32,
}

impl Dropout {
    /// In `Mode::Train`, zeroes each element with probability `rate` and scales survivors by
    /// `1 / (1 - rate)`; returns the advanced key. `rate = 0` keeps everything and `rate = 1`
    /// returns zeros (`inf * 0` is NaN, as in PyTorch), both handled before the division. In
    /// `Mode::Inference` the input is returned unchanged and the key is not advanced.
    ///
    /// # Errors
    /// A rate that is NaN or outside `[0, 1]` is `Shape` in either mode. A training call with
    /// a positive rate on a non-floating input is `Dtype` (an integer input would otherwise
    /// be silently promoted to F32); a rate of zero and inference return any dtype unchanged.
    pub fn forward(
        &self,
        input: &Tensor,
        (mode, key): (Mode, GeneratorState),
    ) -> Result<(Tensor, GeneratorState), TensorError> {
        if !(0.0..=1.0).contains(&self.rate) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "dropout rate must be in [0, 1]",
            ));
        }

        if mode == Mode::Inference || self.rate == 0.0 {
            return Ok((input.clone(), key));
        }

        if !input.dtype().caps().real_float {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "dropout needs a floating input",
            ));
        }

        let next = key.advance(input.numel() as u64)?;
        if self.rate >= 1.0 {
            return Ok((input.mul(&Tensor::scalar(0.0f32)?)?, next));
        }

        let draws = Tensor::uniform(input.shape(), key, Distribution::uniform(0.0, 1.0))?;
        let keep = draws
            .ge(&Tensor::scalar(self.rate)?)?
            .cast(&F32_DTYPE)?
            .div(&Tensor::scalar(1.0 - self.rate)?)?;

        Ok((input.mul(&keep)?, next))
    }
}
