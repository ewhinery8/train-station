//! Common dtype selection and fused placement conversions.

use crate::dtype::{Dtype, DtypeIdentity, NumericKind, promote};
use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::copy::require_host;

/// Same-dtype pieces use memcpy; mixed pieces bind one cast body outside the walk.
pub(super) type Conversion = unsafe fn(*const u8, *mut u8, usize) -> bool;

pub(in crate::ops) fn compose_dtype(
    inputs: &[TensorSpec<&Layout>],
) -> Result<&'static Dtype, TensorError> {
    let mut kinds = inputs.iter().map(|input| {
        require_host(input)?;
        Ok(NumericKind::from_identity(input.dtype).expect("built-in host representation"))
    });

    let first = kinds.next().expect("inference checked a nonempty list")?;
    let common = kinds.try_fold(first, |common, kind: Result<NumericKind, TensorError>| {
        let kind = kind?;
        // cat promotes Bool as a category, rather than as the arithmetic U8 superset.
        let promoted = if common == NumericKind::Bool {
            Some(kind)
        } else if kind == NumericKind::Bool {
            Some(common)
        } else {
            promote(common, kind)
        };
        promoted.ok_or_else(|| TensorError::new(ErrorKind::Dtype, "join has no common dtype"))
    })?;

    Ok(common.dtype())
}

pub(super) fn conversion(source: DtypeIdentity, target: DtypeIdentity) -> Option<Conversion> {
    if source == target {
        return None;
    }

    let source = NumericKind::from_identity(source).expect("inference checked the input dtype");
    let target = NumericKind::from_identity(target).expect("inference selected a built-in dtype");
    Some(crate::ops::cast::promotion_block(source, target))
}
