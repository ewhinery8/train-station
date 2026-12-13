//! Owned typed attributes shared by deferred recipes and backward saves.

use std::any::Any;
use std::sync::Arc;

use crate::ops::shared::normalization::Normalization;
use crate::ops::{AddcdivScalar, AddcmulScalar, LerpWeight, Linear, Matmul, ScalarBits};
use crate::tensor::ScalarRhs;

/// Small value attributes; the enum preserves their types and exact scalar bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum CopyAttributes {
    Dimension(i64),
    Linear(Linear),
    ScalarBits(ScalarBits),
    Scalar(ScalarRhs),
    Addcmul(AddcmulScalar),
    Addcdiv(AddcdivScalar),
    Lerp(LerpWeight),
}

impl CopyAttributes {
    #[inline]
    fn capture(attributes: &dyn Any) -> Option<Self> {
        macro_rules! capture {
            ($($variant:ident($value:ty)),+ $(,)?) => {
                $(if let Some(value) = attributes.downcast_ref::<$value>() {
                    return Some(Self::$variant(*value));
                })+
            };
        }

        capture!(
            Dimension(i64),
            Linear(Linear),
            ScalarBits(ScalarBits),
            Scalar(ScalarRhs),
            Addcmul(AddcmulScalar),
            Addcdiv(AddcdivScalar),
            Lerp(LerpWeight),
        );

        None
    }

    #[inline]
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        match self {
            Self::Dimension(value) => value,
            Self::Linear(value) => value,
            Self::ScalarBits(value) => value,
            Self::Scalar(value) => value,
            Self::Addcmul(value) => value,
            Self::Addcdiv(value) => value,
            Self::Lerp(value) => value,
        }
    }
}

/// Invocation attributes owned inline when small, or shared for extension payloads.
#[derive(Clone)]
pub(crate) enum InvocationAttributes {
    Unit,
    Matmul(Matmul),
    Word(usize),
    Copy(CopyAttributes),
    // Normalization owns a short shape, so it is Clone rather than Copy. Keep its
    // existing inline shape here too; large normalized ranks retain their spill.
    Normalization(Normalization),
    Shared(Arc<dyn Any + Send + Sync>),
}

impl InvocationAttributes {
    #[inline]
    pub(crate) fn capture<A: Clone + Send + Sync + 'static>(attributes: &A) -> Self {
        let erased = attributes as &dyn Any;
        if erased.is::<()>() {
            Self::Unit
        } else if let Some(value) = erased.downcast_ref::<Matmul>() {
            Self::Matmul(*value)
        } else if let Some(value) = erased.downcast_ref::<usize>() {
            Self::Word(*value)
        } else if let Some(value) = CopyAttributes::capture(erased) {
            Self::Copy(value)
        } else if let Some(value) = erased
            .downcast_ref::<Normalization>()
            .filter(|value| value.shape.len() <= 2)
        {
            Self::Normalization(value.clone())
        } else {
            Self::Shared(Arc::new(attributes.clone()))
        }
    }

    #[inline]
    pub(crate) fn as_any(&self) -> &(dyn Any + Send + Sync) {
        match self {
            Self::Unit => &(),
            Self::Matmul(value) => value,
            Self::Word(value) => value,
            Self::Copy(value) => value.as_any(),
            Self::Normalization(value) => value,
            Self::Shared(value) => value.as_ref(),
        }
    }

    /// Transfer the same snapshot to the backward owner without recapturing it.
    #[inline]
    pub(crate) fn into_saved(self) -> Self {
        self
    }
}

impl std::fmt::Debug for InvocationAttributes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("Attributes")
            .field(&self.as_any().type_id())
            .finish()
    }
}
