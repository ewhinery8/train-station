//! The `Tensor` gradient-tracking methods and `backward` options.

use std::rc::Rc;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    backhaul,
    graph::{TrackRef, TrackSlot},
};
use crate::tensor::Tensor;

/// Seed and graph-retention options for [`Tensor::backward_with`].
///
/// The default uses an implicit unit seed and releases the graph's saved values after the pass.
#[derive(Clone, Debug, Default)]
pub struct BackwardOptions {
    pub(crate) seed: Option<Tensor>,
    /// Retain graph saves; unrelated to [`Tensor::retain_grad`].
    pub(crate) retain: bool,
}

impl BackwardOptions {
    #[inline]
    /// Creates options with an implicit unit seed that release the graph's saves after the pass.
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
    /// Supplies an explicit output cotangent, which must match the output's shape, dtype,
    /// device and runtime.
    pub fn with_seed(mut self, seed: Tensor) -> Self {
        self.seed = Some(seed);
        self
    }

    #[inline]
    /// Whether the graph's saves survive the pass.
    pub const fn retain(&self) -> bool {
        self.retain
    }

    #[inline]
    /// Selects whether the graph's saves stay available for another pass
    /// (`retain_graph`).
    pub const fn with_retain(mut self, retain: bool) -> Self {
        self.retain = retain;
        self
    }
}

impl Tensor {
    /// Marks this tensor as a differentiable leaf, or clears leaf tracking when `enabled` is false
    /// (`torch.Tensor.requires_grad_`).
    ///
    /// A tensor that already tracks gradients is returned unchanged by `requires_grad(true)`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if the dtype is not differentiable (real floating or complex),
    /// [`ErrorKind::Gradient`] if the runtime's catalog does not support gradients or if
    /// `enabled` is false for a tensor with recorded history.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let weight = Tensor::scalar(2.0_f32)?.requires_grad(true)?;
    /// assert!(weight.tracks_grad() && weight.is_leaf());
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn requires_grad(self, enabled: bool) -> Result<Self, TensorError> {
        if enabled {
            if self.value().runtime().catalog().gradient_support()
                == crate::plan::GradientSupport::None
            {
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
    /// True for a leaf marked by [`Self::requires_grad`] and for a recorded output. The
    /// thread's recording mode does not change the answer.
    #[inline]
    pub fn tracks_grad(&self) -> bool {
        self.track().is_some()
    }

    /// Whether this tensor has no recorded producer (`torch.Tensor.is_leaf`).
    ///
    /// True for a tensor that does not track gradients and for a tracked leaf; false for a
    /// recorded output.
    #[inline]
    pub fn is_leaf(&self) -> bool {
        !matches!(self.track(), Some(TrackRef::Node { .. }))
    }

    /// Runs reverse-mode differentiation from this output with a unit seed
    /// (`torch.Tensor.backward`).
    ///
    /// The output must track gradients and be a real floating rank-0 tensor. Each reachable
    /// leaf accumulates its gradient, read with [`Self::grad`] and cleared with
    /// [`Self::zero_grad`]. The graph's saves are released, so another pass needs a new
    /// forward computation unless [`BackwardOptions::with_retain`] was used. Use
    /// [`Self::backward_with`] for a non-scalar output.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if the output does not track gradients, is not a real rank-0
    /// tensor, has had its history consumed, or a pass is already running on this runtime;
    /// realization failures from the forward computation.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::Tensor;
    ///
    /// let weight = Tensor::scalar(3.0_f32)?.requires_grad(true)?;
    /// let loss = weight.mul(&weight)?;
    /// loss.backward()?;
    /// assert_eq!(weight.grad().expect("gradient").item::<f32>()?, 6.0);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn backward(&self) -> Result<(), TensorError> {
        self.backward_with(BackwardOptions::default())
    }

    /// Runs reverse-mode differentiation with an explicit seed and optional save retention.
    ///
    /// Without a seed the output must be a real rank-0 tensor, as in [`Self::backward`]. A
    /// seed is required for a complex or non-scalar output and must match the output's shape,
    /// dtype and device.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] as for [`Self::backward`] (or a complex output without a seed),
    /// [`ErrorKind::Shape`], [`ErrorKind::Dtype`] or [`ErrorKind::Device`] if the seed does not
    /// match the output, [`ErrorKind::Execution`] if the seed belongs to another runtime.
    pub fn backward_with(&self, options: BackwardOptions) -> Result<(), TensorError> {
        if self.value().runtime().catalog().gradient_support() == crate::plan::GradientSupport::None
        {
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

    /// Replaces this leaf's published gradient, or clears it when `gradient` is `None`.
    ///
    /// A gradient must match this tensor in shape, dtype, device and runtime. The value is
    /// stored detached, so the assignment records nothing, and the next reverse-mode pass
    /// adds its contribution to it.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if a reverse-mode pass is running, this tensor is not a
    /// tracked leaf (unless `gradient` is `None` and the tensor is untracked), the leaf is
    /// stale, or `gradient` is this tensor itself. [`ErrorKind::Execution`] if `gradient`
    /// belongs to another runtime. [`ErrorKind::Shape`], [`ErrorKind::Dtype`] or
    /// [`ErrorKind::Device`] if it does not match this tensor.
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

    /// Returns a detached snapshot of the published gradient, if any.
    ///
    /// A leaf has one after [`Self::backward`]. A nonleaf has one only after
    /// [`Self::retain_grad`]. A stale leaf clone has none.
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

    /// Clears the published gradient of this leaf, or the retained gradient of a nonleaf
    /// (`torch.Tensor.grad = None`).
    ///
    /// Does nothing for an untracked tensor.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if a reverse-mode pass is running or the leaf is stale.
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

    /// Requests that this nonleaf output keeps its gradient after the next backward pass
    /// (`torch.Tensor.retain_grad`).
    ///
    /// Read the result with [`Self::grad`]. Does nothing for a leaf.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if this tensor is untracked or a reverse-mode pass is
    /// running.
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

    /// Returns a handle to the same value without gradient history (`torch.Tensor.detach`).
    #[inline]
    pub fn detach(&self) -> Tensor {
        Tensor::from_value(Rc::clone(self.value()))
    }
}

#[cfg(test)]
mod tests;
