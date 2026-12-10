//! CPU representations copied without interpreting their element bits.

use crate::dtype::{DtypeIdentity, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::runtime::CPU_DEVICE;

#[inline]
pub(in crate::ops) fn width(dtype: DtypeIdentity) -> Option<usize> {
    NumericKind::from_identity(dtype).map(|kind| kind.dtype().element_stride())
}

pub(in crate::ops) fn require(spec: &TensorSpec<&Layout>) -> Result<usize, TensorError> {
    if spec.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            "composition requires cpu",
        ));
    }

    width(spec.dtype)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "composition requires a built-in dtype"))
}
