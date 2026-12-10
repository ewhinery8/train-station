//! The `Tensor` handle: shared value, gradient slot, accessors and rebind.

use std::rc::Rc;

use crate::dtype::Dtype;
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::layout::Layout;
use crate::runtime::DeviceInstance;

/// User-facing tensor. Shares a heap value. Constructors use the runtime's default device;
/// value constructors default to F32 and [`Self::from_bool_slice`] builds a Boolean tensor.
///
/// A result may be computed later than the call that created it, and no later than
/// its first observation. Errors depending on shapes, dtypes and devices are
/// returned by the call. Errors depending on tensor contents may be returned by a
/// later call that observes the value. By default, pending forward history is
/// automatically realized above 64 invocations or 16 MiB; automatic realization
/// retains content failures for observation. [`crate::Runtime::deferral_policy`]
/// selects other bounds. [`crate::DeferralPolicy::immediate`] completes pure
/// calls and reports content errors before returning; it gives up deferred fusion
/// capture without changing values. `unbounded()` retains history until observation,
/// which can increase memory use and observation latency. Raising bounds above 64
/// does not widen automatic fusion (at most 64 nodes); no speed benefit is claimed.
/// Backward keeps its internal 64-invocation/16 MiB cut under every forward policy.
/// [`crate::Runtime::deferral_scope`] temporarily overrides one runtime family on
/// this thread. In-place `foo_` methods follow the same timing contract and complete
/// at the call under `immediate()`. They may write their own storage when uniquely
/// owned; the underscore does not promise zero allocation.
///
/// `Debug` and `Display` show metadata and up to twelve logical host values.
/// Larger tensors show the first and last three values. Formatting never
/// evaluates pending work, initializes empty storage, transfers device data or
/// allocates an element buffer from the pool. Device values and encodings other
/// than the built-in native dtypes are represented by metadata only.
/// Use [`Self::eval`] before formatting to see a deferred host result's values,
/// or [`Self::item`] to read a one-element result with error propagation.
///
/// Named operation methods return `Result`. The corresponding Rust operators
/// panic at the caller with the [`ErrorKind`] and error message on failure.
/// With unwinding enabled, a CPU worker panic is rethrown on the calling thread.
/// A downstream `panic = "abort"` profile instead aborts the process at the panic,
/// including a panic on a worker; it cannot be caught and rethrown.
pub struct Tensor {
    /// `None` only while [`Drop`] retires the value. `Rc` is non-null, so this
    /// does not add a word.
    value: Option<Rc<Value>>,
    track: Option<crate::gradtrack::TrackRef>,
}

impl Tensor {
    /// Exports a completed immutable snapshot for another owner thread.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Transfer`] for tracked tensors; realization failures propagate.
    /// Use `detach().transfer()` to explicitly discard gradient history.
    pub fn transfer(&self) -> Result<crate::Transfer, TensorError> {
        if self.track.is_some() {
            return Err(TensorError::new(
                ErrorKind::Transfer,
                "tracked tensors require detach before transfer",
            ));
        }

        crate::transfer::Transfer::capture(self)
    }

    /// Captures this deferred operation or proven region as an immutable artifact.
    /// Region operands follow the external slot order in `Plan::fusion`.
    ///
    /// Ready values, views, effects and operations without replayable semantic
    /// attributes return an error. The original Tensor remains usable directly.
    pub fn executable(&self) -> Result<std::sync::Arc<crate::Executable>, TensorError> {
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
