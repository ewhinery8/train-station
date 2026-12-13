//! Typed operation authorship and semantic keys.

use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::{FailureBehavior, InferredOutputs, Promotion, TensorSpec};
use crate::tensor::Tensor;

/// Canonical typed cache key. Uncacheable operations return [`None`] from
/// [`Operation::key`] and still dispatch by registered identity.
#[derive(Clone)]
pub struct OperationKey {
    bytes: KeyBytes,
}

/// Keys are built on every dispatch; the usual few bytes stay in the key itself.
#[derive(Clone)]
enum KeyBytes {
    /// Bytes past `len` are zero, so two short keys compare as whole arrays.
    Short {
        len: u8,
        bytes: [u8; SHORT_KEY],
    },
    Long(Box<[u8]>),
}

const SHORT_KEY: usize = 22;

impl OperationKey {
    /// Copies the canonical semantic bytes into an owned key.
    #[inline]
    pub fn new(bytes: impl AsRef<[u8]>) -> Self {
        let source = bytes.as_ref();
        let bytes = if source.len() <= SHORT_KEY {
            let mut bytes = [0; SHORT_KEY];
            bytes[..source.len()].copy_from_slice(source);
            KeyBytes::Short {
                len: source.len() as u8,
                bytes,
            }
        } else {
            KeyBytes::Long(Box::from(source))
        };

        Self { bytes }
    }

    #[inline]
    /// Canonical bytes used for exact cache-key equality.
    pub fn as_bytes(&self) -> &[u8] {
        match &self.bytes {
            KeyBytes::Short { len, bytes } => &bytes[..usize::from(*len)],
            KeyBytes::Long(bytes) => bytes,
        }
    }
}

impl PartialEq for OperationKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.bytes, &other.bytes) {
            (
                KeyBytes::Short { len, bytes },
                KeyBytes::Short {
                    len: other_len,
                    bytes: other_bytes,
                },
            ) => len == other_len && bytes == other_bytes,
            _ => self.as_bytes() == other.as_bytes(),
        }
    }
}

impl Eq for OperationKey {}

impl std::hash::Hash for OperationKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl std::fmt::Debug for OperationKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OperationKey")
            .field("bytes", &self.as_bytes())
            .finish()
    }
}

/// Typed operation: attributes, inference, and an optional cache key.
pub trait Operation: Sized + 'static {
    /// Content-failure contract. Conservative default: contents may fail.
    ///
    /// Totality is never inferred from [`EffectSet::PURE`](crate::operation::EffectSet::PURE).
    /// Override only through this typed authoring contract; a spec cannot forge
    /// [`FailureBehavior::ContentTotal`] when this stays at the default.
    const FAILURE: FailureBehavior = FailureBehavior::ContentFallible;
    /// Mixed-dtype handling. The default requires operands of one dtype; a binary
    /// arithmetic operation declares [`Promotion::Pairwise`].
    const PROMOTION: Promotion = Promotion::Exact;
    /// Owned semantic snapshot captured at apply; use `()` when absent.
    ///
    /// Cloning must preserve the invocation independently of later caller changes.
    type Attributes: Clone + Send + Sync + 'static;
    /// The owned semantic snapshot this operation carries.
    fn attributes(&self) -> &Self::Attributes;
    /// Resolves data-dependent attributes before [`Self::infer`], so no tensor
    /// is ever returned with an unresolved shape.
    ///
    /// Called once per apply, after arity, dtype, device and rank admission and
    /// before inference. An operation that overrides it checks every domain,
    /// dtype and shape condition **before** it evaluates any input (for example
    /// with [`Tensor::eval`]), then returns itself with the resolved attributes.
    /// Evaluating an input here makes that input a fusion barrier. The default
    /// keeps the operation unchanged and inlines to nothing.
    ///
    /// # Errors
    ///
    /// Any [`TensorError`]; the apply fails before an output is created.
    #[inline]
    fn discover(self, inputs: &[&Tensor]) -> Result<Self, TensorError> {
        let _ = inputs;
        Ok(self)
    }

    /// Public return form constructed from the inferred tensors.
    type Output;
    /// Infers the output layouts and dtypes from the attributes and input specs.
    ///
    /// # Errors
    ///
    /// Any [`TensorError`], typically [`ErrorKind::Shape`], [`ErrorKind::Dtype`] or
    /// [`ErrorKind::Layout`] when the inputs are incompatible.
    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError>;
    /// Returns a canonical key only for a replayable semantic snapshot.
    ///
    /// The attributes must remain applicable to fresh input contents with the same
    /// metadata. Attributes derived from input contents (discovery tables) must return
    /// `None`, which keeps the operation out of reusable executable lowering.
    fn key(attributes: &Self::Attributes) -> Option<OperationKey>;
}

/// Checked conversion from inferred output tensors to an operation's output form.
pub trait FromTensors: Sized {
    /// Converts the inferred tensors, rejecting an incompatible count or form.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] if the tensor count does not match this output form.
    fn from_tensors(tensors: Vec<Tensor>) -> Result<Self, TensorError>;

    #[doc(hidden)]
    fn from_no_tensors() -> Result<Self, TensorError> {
        Self::from_tensors(Vec::new())
    }

    #[doc(hidden)]
    fn from_one_tensor(tensor: Tensor) -> Result<Self, TensorError> {
        Self::from_tensors(vec![tensor])
    }

    #[doc(hidden)]
    fn from_two_tensors(left: Tensor, right: Tensor) -> Result<Self, TensorError> {
        Self::from_tensors(vec![left, right])
    }

    #[doc(hidden)]
    fn from_three_tensors(tensors: [Tensor; 3]) -> Result<Self, TensorError> {
        Self::from_tensors(Vec::from(tensors))
    }

    #[doc(hidden)]
    fn from_four_tensors(tensors: [Tensor; 4]) -> Result<Self, TensorError> {
        Self::from_tensors(Vec::from(tensors))
    }
}

impl FromTensors for Tensor {
    fn from_tensors(tensors: Vec<Tensor>) -> Result<Self, TensorError> {
        match <[Tensor; 1]>::try_from(tensors) {
            Ok([tensor]) => Ok(tensor),
            Err(tensors) => Err(arity_mismatch(1, tensors.len())),
        }
    }

    #[inline]
    fn from_no_tensors() -> Result<Self, TensorError> {
        Err(arity_mismatch(1, 0))
    }

    #[inline]
    fn from_one_tensor(tensor: Tensor) -> Result<Self, TensorError> {
        Ok(tensor)
    }

    fn from_two_tensors(_: Tensor, _: Tensor) -> Result<Self, TensorError> {
        Err(arity_mismatch(1, 2))
    }
}

impl FromTensors for (Tensor, Tensor) {
    fn from_tensors(tensors: Vec<Tensor>) -> Result<Self, TensorError> {
        match <[Tensor; 2]>::try_from(tensors) {
            Ok([left, right]) => Ok((left, right)),
            Err(tensors) => Err(arity_mismatch(2, tensors.len())),
        }
    }

    fn from_no_tensors() -> Result<Self, TensorError> {
        Err(arity_mismatch(2, 0))
    }

    fn from_one_tensor(_: Tensor) -> Result<Self, TensorError> {
        Err(arity_mismatch(2, 1))
    }

    #[inline]
    fn from_two_tensors(left: Tensor, right: Tensor) -> Result<Self, TensorError> {
        Ok((left, right))
    }
}

impl FromTensors for (Tensor, Tensor, Tensor) {
    fn from_tensors(tensors: Vec<Tensor>) -> Result<Self, TensorError> {
        match <[Tensor; 3]>::try_from(tensors) {
            Ok([first, second, third]) => Ok((first, second, third)),
            Err(tensors) => Err(arity_mismatch(3, tensors.len())),
        }
    }

    fn from_no_tensors() -> Result<Self, TensorError> {
        Err(arity_mismatch(3, 0))
    }

    fn from_one_tensor(_: Tensor) -> Result<Self, TensorError> {
        Err(arity_mismatch(3, 1))
    }

    fn from_two_tensors(_: Tensor, _: Tensor) -> Result<Self, TensorError> {
        Err(arity_mismatch(3, 2))
    }

    #[inline]
    fn from_three_tensors([first, second, third]: [Tensor; 3]) -> Result<Self, TensorError> {
        Ok((first, second, third))
    }
}

impl FromTensors for Vec<Tensor> {
    fn from_tensors(tensors: Vec<Tensor>) -> Result<Self, TensorError> {
        Ok(tensors)
    }

    fn from_no_tensors() -> Result<Self, TensorError> {
        Ok(Vec::new())
    }

    fn from_one_tensor(tensor: Tensor) -> Result<Self, TensorError> {
        Ok(vec![tensor])
    }

    fn from_two_tensors(left: Tensor, right: Tensor) -> Result<Self, TensorError> {
        Ok(vec![left, right])
    }
}

fn arity_mismatch(expected: usize, actual: usize) -> TensorError {
    TensorError::new(
        ErrorKind::Catalog,
        format!("output arity mismatch: expected {expected}, got {actual}"),
    )
}

impl FromTensors for () {
    fn from_tensors(tensors: Vec<Tensor>) -> Result<Self, TensorError> {
        if tensors.is_empty() {
            Ok(())
        } else {
            Err(arity_mismatch(0, tensors.len()))
        }
    }

    #[inline]
    fn from_no_tensors() -> Result<Self, TensorError> {
        Ok(())
    }

    fn from_one_tensor(_: Tensor) -> Result<Self, TensorError> {
        Err(arity_mismatch(0, 1))
    }

    fn from_two_tensors(_: Tensor, _: Tensor) -> Result<Self, TensorError> {
        Err(arity_mismatch(0, 2))
    }
}
