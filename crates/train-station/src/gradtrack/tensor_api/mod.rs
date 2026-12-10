//! The `Tensor` gradient-tracking methods and `backward` options.

use std::rc::Rc;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::backhaul;
use crate::gradtrack::graph::{TrackRef, TrackSlot};
use crate::tensor::Tensor;

/// Seed and graph-retention options for [`Tensor::backward_with`].
#[derive(Clone, Debug, Default)]
pub struct BackwardOptions {
    pub(crate) seed: Option<Tensor>,
    /// Retain graph saves; unrelated to [`Tensor::retain_grad`].
    pub(crate) retain: bool,
}

impl BackwardOptions {
    #[inline]
    /// Uses an implicit unit seed where valid and releases consumed graph saves.
    pub const fn new() -> Self {
        Self {
            seed: None,
            retain: false,
        }
    }

    #[inline]
    /// Explicit output cotangent, or `None` for an implicit unit seed.
    pub const fn seed(&self) -> Option<&Tensor> {
        self.seed.as_ref()
    }

    #[inline]
    /// Supplies a cotangent matching the output's shape, dtype and device.
    pub fn with_seed(mut self, seed: Tensor) -> Self {
        self.seed = Some(seed);
        self
    }

    #[inline]
    /// Whether graph saves survive this reverse-mode pass.
    pub const fn retain(&self) -> bool {
        self.retain
    }

    #[inline]
    /// Selects whether graph saves remain available for another pass.
    pub const fn with_retain(mut self, retain: bool) -> Self {
        self.retain = retain;
        self
    }
}

impl Tensor {
    /// Marks this handle as a differentiable leaf, or clears leaf tracking.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if the value is not differentiable,
    /// [`ErrorKind::Gradient`] if a nonleaf history cannot be cleared.
    pub fn requires_grad(self, enabled: bool) -> Result<Self, TensorError> {
        if enabled {
            if self.value().runtime().catalog().gradient_support() == crate::GradientSupport::None {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "restricted catalog does not support gradients",
                ));
            }

            if !self.dtype().caps().is_differentiable() {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    "dtype is not differentiable",
                ));
            }

            if self.track().is_some() {
                return Ok(self);
            }

            let slot = TrackSlot::new(self.value().runtime());
            let mut tensor = self;
            tensor.set_track(Some(TrackRef::Leaf {
                slot,
                generation: 0,
            }));
            Ok(tensor)
        } else if matches!(self.track(), Some(TrackRef::Node { .. })) {
            Err(TensorError::new(
                ErrorKind::Gradient,
                "requires_grad cannot clear nonleaf history",
            ))
        } else {
            let mut tensor = self;
            tensor.set_track(None);
            Ok(tensor)
        }
    }

    /// Whether this tensor participates in reverse-mode recording.
    ///
    /// This reads the flag set by [`Self::requires_grad`]. A recorded output
    /// also returns true. The current thread's recording mode does not change
    /// the answer.
    #[inline]
    pub fn tracks_grad(&self) -> bool {
        self.track().is_some()
    }

    /// Whether this tensor has no recorded producer.
    ///
    /// True when the tensor does not track gradients, and true for a tracked
    /// leaf. A recorded output is not a leaf.
    #[inline]
    pub fn is_leaf(&self) -> bool {
        !matches!(self.track(), Some(TrackRef::Node { .. }))
    }

    /// Reverse-mode pass from a real rank-0 output with a unit seed.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] or seed/shape/device mismatches.
    pub fn backward(&self) -> Result<(), TensorError> {
        self.backward_with(BackwardOptions::default())
    }

    /// Reverse-mode pass with an explicit seed and optional save retention.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`], [`ErrorKind::Shape`], [`ErrorKind::Dtype`], or
    /// [`ErrorKind::Device`].
    pub fn backward_with(&self, options: BackwardOptions) -> Result<(), TensorError> {
        if self.value().runtime().catalog().gradient_support() == crate::GradientSupport::None {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "restricted catalog does not support gradients",
            ));
        }

        if self.value().runtime().air_brake_held() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "nested reverse-mode pass on this owner",
            ));
        }

        backhaul::run(self, options)
    }

    /// Replaces this leaf's published gradient, or clears it.
    ///
    /// `None` clears the slot. A gradient must match this tensor in shape, dtype,
    /// and device. The value is stored detached, so the assignment records nothing.
    /// The next reverse-mode pass adds its contribution to the stored value.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] with `"cannot set gradients during reverse-mode pass"`,
    /// `"set_grad requires a tracked leaf"`, `"set_grad requires a leaf"`,
    /// `"stale leaf clone cannot be set"`, or
    /// `"cannot assign a tensor as its own gradient"`.
    /// [`ErrorKind::Execution`] with `"assigned gradient uses another runtime"`.
    /// [`ErrorKind::Shape`] with `"assigned gradient shape does not match the tensor"`.
    /// [`ErrorKind::Dtype`] with `"assigned gradient dtype does not match the tensor"`.
    /// [`ErrorKind::Device`] with `"assigned gradient device does not match the tensor"`.
    pub fn set_grad(&self, gradient: Option<Tensor>) -> Result<(), TensorError> {
        if self.value().runtime().air_brake_held() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "cannot set gradients during reverse-mode pass",
            ));
        }

        let (slot, generation) = match self.track() {
            None => {
                return match gradient {
                    None => Ok(()),
                    Some(_) => Err(TensorError::new(
                        ErrorKind::Gradient,
                        "set_grad requires a tracked leaf",
                    )),
                };
            }
            Some(TrackRef::Leaf { slot, generation }) => (Rc::clone(slot), *generation),
            Some(TrackRef::Node { .. }) => {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "set_grad requires a leaf",
                ));
            }
        };

        if slot.generation() != generation {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "stale leaf clone cannot be set",
            ));
        }

        let Some(gradient) = gradient else {
            slot.clear_grad();
            return Ok(());
        };

        if Rc::ptr_eq(self.value(), gradient.value()) {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "cannot assign a tensor as its own gradient",
            ));
        }

        if !self
            .value()
            .runtime()
            .same_owner(gradient.value().runtime())
        {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "assigned gradient uses another runtime",
            ));
        }

        if gradient.shape() != self.shape() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "assigned gradient shape does not match the tensor",
            ));
        }

        if gradient.dtype().identity() != self.dtype().identity() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "assigned gradient dtype does not match the tensor",
            ));
        }

        if gradient.device().identity() != self.device().identity() {
            return Err(TensorError::new(
                ErrorKind::Device,
                "assigned gradient device does not match the tensor",
            ));
        }

        // Installing the value is not a recorded op, including while recording is on.
        super::dark_territory(|| {
            gradient.eval()?;
            if slot.generation() != generation {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "stale leaf clone cannot be set",
                ));
            }
            slot.publish(Rc::clone(gradient.value()));
            Ok(())
        })
    }

    /// Detached snapshot of the published gradient, if any.
    #[inline]
    pub fn grad(&self) -> Option<Tensor> {
        match self.track()? {
            TrackRef::Leaf { slot, generation } => {
                if slot.generation() != *generation {
                    return None;
                }
                slot.grad_value().map(Tensor::from_value)
            }
            TrackRef::Node { node, ordinal } => {
                node.retained_value(*ordinal).map(Tensor::from_value)
            }
        }
    }

    /// Clears the published gradient on this identity.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if a reverse-mode pass is active or the leaf is stale.
    pub fn zero_grad(&self) -> Result<(), TensorError> {
        if self.value().runtime().air_brake_held() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "cannot zero gradients during reverse-mode pass",
            ));
        }

        match self.track() {
            Some(TrackRef::Leaf { slot, generation }) => {
                if slot.generation() != *generation {
                    return Err(TensorError::new(
                        ErrorKind::Gradient,
                        "stale leaf clone cannot be zeroed",
                    ));
                }
                slot.clear_grad();
                Ok(())
            }
            Some(TrackRef::Node { node, ordinal }) => {
                node.clear_retained(*ordinal);
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// Requests a nonleaf gradient slot for this output.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if this handle is untracked.
    pub fn retain_grad(&self) -> Result<(), TensorError> {
        if self.value().runtime().air_brake_held() {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "cannot change retention during reverse-mode pass",
            ));
        }

        match self.track() {
            Some(TrackRef::Leaf { .. }) => Ok(()),
            Some(TrackRef::Node { node, ordinal }) => {
                node.request_retain_grad(*ordinal);
                Ok(())
            }
            None => Err(TensorError::new(
                ErrorKind::Gradient,
                "retain_grad requires a tracked tensor",
            )),
        }
    }

    /// Same value, no gradient identity.
    #[inline]
    pub fn detach(&self) -> Tensor {
        Tensor::from_value(Rc::clone(self.value()))
    }
}

#[cfg(test)]
mod tests;
