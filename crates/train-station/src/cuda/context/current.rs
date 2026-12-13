//! Scoped original-context entry and restoration.

use crate::TensorError;
use crate::cuda::ffi::{self, check};

pub(crate) struct Current(std::marker::PhantomData<std::rc::Rc<()>>);
impl Current {
    pub(crate) fn enter(context: ffi::Handle) -> Result<Self, TensorError> {
        Self::try_enter(context).map_err(|status| check(status, "push context").unwrap_err())
    }

    pub(super) fn try_enter(context: ffi::Handle) -> Result<Self, i32> {
        // SAFETY: context is held by a live owner through this scoped guard.
        let status = unsafe { ffi::cuCtxPushCurrent_v2(context) };
        if status != 0 {
            return Err(status);
        }
        Ok(Self(std::marker::PhantomData))
    }
}

impl Drop for Current {
    fn drop(&mut self) {
        let mut previous = std::ptr::null_mut();
        // SAFETY: this guard balances exactly one successful context push.
        if unsafe { ffi::cuCtxPopCurrent_v2(&mut previous) } != 0 {
            // A failed restore cannot safely leave a foreign CUDA context current
            // for the caller. Ordinary native failures still return Device errors.
            std::process::abort();
        }
    }
}
