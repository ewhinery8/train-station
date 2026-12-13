//! The `Tensor` handle: shared value, gradient slot, accessors and rebind.

use std::rc::Rc;

use crate::dtype::Dtype;
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::layout::Layout;
use crate::runtime::DeviceInstance;

/// Handle to an n-dimensional array with a dtype, a device and optional gradient history.
///
/// Cloning is cheap and shares the underlying value. Constructors place the tensor on the
/// runtime's default device. Fill constructors such as [`Self::zeros`] default to F32; slice
/// and scalar constructors take the element type of their values, and
/// [`Self::from_bool_slice`] builds a Boolean tensor.
///
/// # Examples
///
/// ```
/// use train_station::Tensor;
///
/// let a = Tensor::from_slice(&[1.0_f32, 2.0, 3.0, 4.0])?.reshape(&[2, 2])?;
/// let w = Tensor::ones(&[2, 2])?.requires_grad(true)?;
///
/// let y = a.matmul(&w)?;
/// assert_eq!(y.shape(), &[2, 2]);
/// assert_eq!(y.to_vec::<f32>()?, vec![3.0, 3.0, 7.0, 7.0]);
///
/// y.sum()?.backward()?;
/// let grad = w.grad().expect("backward sets the gradient");
/// assert_eq!(grad.to_vec::<f32>()?, vec![4.0, 4.0, 6.0, 6.0]);
/// # Ok::<(), train_station::TensorError>(())
/// ```
///
/// # Deferred execution
///
/// A result may be computed later than the call that created it, and no later than its first
/// observation. Errors that depend on shapes, dtypes and devices are returned by the call.
/// Errors that depend on tensor contents may be returned by a later call that observes the
/// value.
///
/// By default, pending forward history is realized automatically above 64 invocations or 16 MiB,
/// and automatic realization retains content failures for observation.
/// [`Runtime::deferral_policy`](crate::Runtime::deferral_policy) selects other bounds:
/// [`DeferralPolicy::immediate`](crate::runtime::DeferralPolicy::immediate) completes calls and
/// reports content errors before returning (at the cost of deferred fusion), and
/// [`DeferralPolicy::unbounded`](crate::runtime::DeferralPolicy::unbounded) retains history until
/// observation, which can increase memory use and observation latency.
/// [`Runtime::deferral_scope`](crate::Runtime::deferral_scope) overrides the policy temporarily on
/// the current thread. Backward keeps its internal 64-invocation/16 MiB cut under every forward
/// policy.
///
/// # In-place methods
///
/// A `foo_` method writes the result of `foo` into `self`. The rules are shared:
///
/// - An operand may broadcast to `self`'s shape, but `self` never expands.
/// - The result is stored in `self`'s dtype; if it cannot be, the call returns
///   [`ErrorKind::Dtype`].
/// - While gradient recording is on, a requires-grad leaf cannot be updated in place
///   ([`ErrorKind::Gradient`]).
/// - Clones and views of the previous value keep their old values (PyTorch writes through
///   shared storage).
/// - A failed call leaves `self` unchanged.
/// - The timing contract above applies. A method may write `self`'s storage when it is uniquely
///   owned, but the underscore does not promise zero allocation.
///
/// # Formatting
///
/// `Display` prints `tensor([[1.0, 2.0], [3.0, 4.0]], dtype=f32)` like PyTorch: values nested
/// by shape, summarized above 1000 elements, then `device=` off the CPU and
/// `requires_grad=true` when tracking gradients. `Debug` adds the shape, device and gradient
/// state. Printing a deferred host result realizes it, as any first observation may; a
/// realization failure prints `<error: kind>` and is still returned by the next observation.
/// Device values are not copied back and print as a placeholder. The `Display` impl documents
/// the full format.
///
/// # Panics
///
/// Named operation methods return `Result`. The corresponding Rust operators panic at the
/// caller with the [`ErrorKind`] and message of the failure. With unwinding enabled, a CPU
/// worker panic is rethrown on the calling thread; under `panic = "abort"` the process aborts
/// at the panic, including one on a worker.
pub struct Tensor {
    /// `None` only while [`Drop`] retires the value. `Rc` is non-null, so this
    /// does not add a word.
    value: Option<Rc<Value>>,
    track: Option<crate::gradtrack::TrackRef>,
}

impl Tensor {
    /// Exports a completed immutable snapshot that another thread can receive with
    /// [`Transfer::receive`](crate::Transfer::receive).
    ///
    /// Use `detach().transfer()` to discard gradient history explicitly.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Transfer`] for a tensor that tracks gradients; realization failures
    /// propagate.
    pub fn transfer(&self) -> Result<crate::Transfer, TensorError> {
        if self.track.is_some() {
            return Err(TensorError::new(
                ErrorKind::Transfer,
                "tracked tensors require detach before transfer",
            ));
        }

        crate::transfer::Transfer::capture(self)
    }

    /// Captures this deferred operation or proven region as an immutable
    /// [`Executable`](crate::plan::Executable).
    ///
    /// Region operands follow the external slot order in
    /// [`Plan::fusion`](crate::plan::Plan::fusion). The tensor itself stays usable.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Execution`] if the tensor is a ready value, a view, an effect, or an
    /// operation without replayable semantic attributes.
    pub fn executable(&self) -> Result<std::sync::Arc<crate::plan::Executable>, TensorError> {
        if let Some((executable, _)) = crate::plan::make_up(self.value()) {
            return Ok(executable);
        }

        let execution = self.value().execution().ok_or_else(|| {
            TensorError::new(
                ErrorKind::Execution,
                "tensor has no deferred kernel operation",
            )
        })?;

        self.value().runtime().executable_for(execution)
    }

    #[inline]
    /// Element representation registered in this tensor's runtime.
    pub fn dtype(&self) -> &Dtype {
        match self.value().runtime().dtype(self.value().dtype()) {
            Some(dtype) => dtype,
            None => unreachable!("value dtype is installed in its catalog"),
        }
    }

    #[inline]
    /// Device that owns this value's storage.
    pub fn device(&self) -> &DeviceInstance {
        self.value().device()
    }

    #[inline]
    /// Logical extents in axis order.
    pub fn shape(&self) -> &[usize] {
        self.value().layout().shape()
    }

    #[inline]
    /// Number of logical axes; zero for a scalar.
    pub fn rank(&self) -> usize {
        self.value().layout().rank()
    }

    #[inline]
    /// Logical element count; one for a scalar and zero for an empty tensor.
    pub fn numel(&self) -> usize {
        self.value().layout().numel()
    }

    #[inline]
    /// Checked mapping from logical indices to storage bytes.
    pub fn layout(&self) -> &Layout {
        self.value().layout()
    }

    /// Realizes deferred storage. Ready constructors skip work.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Execution`] if realization fails.
    pub fn eval(&self) -> Result<&Self, TensorError> {
        Value::eval(self.value())?;
        Ok(self)
    }

    pub(crate) fn from_value(value: Rc<Value>) -> Self {
        value.add_handle();
        Self {
            value: Some(value),
            track: None,
        }
    }

    #[inline]
    pub(crate) fn value(&self) -> &Rc<Value> {
        // SAFETY: `value` stays `Some` until `Drop`, which does not call back in.
        unsafe { self.value.as_ref().unwrap_unchecked() }
    }

    #[inline]
    pub(crate) fn value_mut(&mut self) -> &mut Rc<Value> {
        // SAFETY: `value` stays `Some` until `Drop`, which does not call back in.
        unsafe { self.value.as_mut().unwrap_unchecked() }
    }

    #[inline]
    pub(crate) fn track(&self) -> Option<&crate::gradtrack::TrackRef> {
        self.track.as_ref()
    }

    #[inline]
    pub(crate) fn set_track(&mut self, track: Option<crate::gradtrack::TrackRef>) {
        self.track = track;
    }

    #[inline]
    pub(crate) fn track_slot_mut(&mut self) -> &mut Option<crate::gradtrack::TrackRef> {
        &mut self.track
    }

    #[inline]
    pub(crate) fn set_value(&mut self, value: Rc<Value>) {
        value.add_handle();
        let old = self.value.replace(value);
        if let Some(old) = old {
            old.remove_handle();
            crate::execution::retire_value(old);
        }
    }

    pub(crate) fn into_parts(self) -> (Rc<Value>, Option<crate::gradtrack::TrackRef>) {
        let mut this = std::mem::ManuallyDrop::new(self);
        let value = this.value.take().expect("tensor value");
        value.remove_handle();
        let track = this.track.take();
        (value, track)
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if let Some(value) = self.value.take() {
            value.remove_handle();
            crate::execution::retire_value(value);
        }
    }
}

/// Infallible commit after validation and evaluation.
///
/// Leaf no-grad mutation keeps the slot and bumps generation. Tracked nonleaf
/// rebind takes the replacement history.
#[inline]
pub(crate) fn rebind(target: &mut Tensor, replacement: Tensor) {
    crate::gradtrack::rebind_tracked(target, replacement);
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        self.value().add_handle();
        Self {
            value: Some(Rc::clone(self.value())),
            track: self.track.clone(),
        }
    }
}
