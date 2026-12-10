//! Construction options for non-default dtype constructors.

use std::hash::{Hash, Hasher};

use crate::dtype::{Dtype, F32_DTYPE};

/// Options for constructors that take more than the default F32 element.
///
/// An omitted device uses the entered runtime's constructor placement.
/// [`Default`] is F32, so `TensorOptions::default()` matches the plain constructors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorOptions {
    pub(crate) dtype: &'static Dtype,
    pub(crate) device: Option<crate::DeviceInstance>,
}

impl TensorOptions {
    #[inline]
    /// Selects a dtype while inheriting constructor placement from the entered runtime.
    pub const fn new(dtype: &'static Dtype) -> Self {
        Self {
            dtype,
            device: None,
        }
    }

    #[inline]
    /// Element representation selected for construction.
    pub const fn dtype(self) -> &'static Dtype {
        self.dtype
    }

    #[inline]
    /// Explicit device, or `None` to inherit the entered runtime's placement.
    pub const fn device(self) -> Option<crate::DeviceInstance> {
        self.device
    }

    #[inline]
    /// Replaces the element representation.
    pub const fn with_dtype(mut self, dtype: &'static Dtype) -> Self {
        self.dtype = dtype;
        self
    }

    #[inline]
    /// Overrides the entered runtime's constructor placement.
    pub const fn with_device(mut self, device: crate::DeviceInstance) -> Self {
        self.device = Some(device);
        self
    }
}

impl Default for TensorOptions {
    #[inline]
    fn default() -> Self {
        Self::new(&F32_DTYPE)
    }
}

impl Hash for TensorOptions {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dtype.identity().hash(state);
        self.device.hash(state);
    }
}

impl From<&'static Dtype> for TensorOptions {
    #[inline]
    fn from(dtype: &'static Dtype) -> Self {
        Self::new(dtype)
    }
}
