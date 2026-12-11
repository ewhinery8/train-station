//! Axis reduction options, including an optional input and output dtype.

use crate::dtype::{Dtype, DtypeIdentity, NumericKind};
use crate::error::{ErrorKind, TensorError};

/// Axes, keep-dimension flag and optional dtype for one reduction.
///
/// Empty `dims` reduces every axis, except in [`all_dims`](crate::Tensor::all_dims) and
/// [`any_dims`](crate::Tensor::any_dims), where it converts each element to truth without
/// reducing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReduceOptions {
    /// Axes to reduce, wrapped later against the input rank.
    pub dims: Box<[isize]>,
    /// Keep reduced axes as size 1. Rank 0 stays rank 0.
    pub keepdim: bool,
    /// Convert input elements to this dtype before accumulating.
    pub dtype: Option<DtypeIdentity>,
}

impl ReduceOptions {
    /// Options that reduce every axis (empty `dims`, `keepdim` false).
    #[inline]
    pub fn all() -> Self {
        Self {
            dims: Box::new([]),
            keepdim: false,
            dtype: None,
        }
    }

    /// Options for the axes `dims`. Negative axes count from the end, and axes are
    /// checked against the input rank when the reduction runs.
    #[inline]
    pub fn new(dims: impl Into<Box<[isize]>>, keepdim: bool) -> Self {
        Self {
            dims: dims.into(),
            keepdim,
            dtype: None,
        }
    }

    /// Converts the input to `dtype` before accumulating and returns that dtype. Without it
    /// the reduction uses the input dtype's own rule.
    #[inline]
    pub fn with_dtype(mut self, dtype: &Dtype) -> Self {
        self.dtype = Some(dtype.identity());
        self
    }

    /// The requested input conversion and result dtype, if any.
    #[inline]
    pub const fn dtype(&self) -> Option<DtypeIdentity> {
        self.dtype
    }

    /// The axes as given, before negative axes are wrapped.
    #[inline]
    pub fn dims(&self) -> &[isize] {
        &self.dims
    }

    /// Refuses a requested dtype for an operation that has no `dtype=` argument, so the shared
    /// options never drop it silently.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] when a dtype is set.
    pub(crate) fn require_no_dtype(&self, operation: &str) -> Result<(), TensorError> {
        if self.dtype.is_some() {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                format!("{operation} does not take a dtype argument"),
            ));
        }
        Ok(())
    }

    /// Whether reduced axes stay in the output as size 1.
    #[inline]
    pub const fn keepdim(&self) -> bool {
        self.keepdim
    }

    /// Serializes the options: `keepdim`, then a little-endian `u32` axis count, then
    /// the axes as little-endian `i64`.
    pub fn encode(&self) -> Vec<u8> {
        let dtype_bytes = self
            .dtype
            .map_or(0, |dtype| 2 + dtype.name.len() + dtype.version.len());
        let mut bytes = Vec::with_capacity(5 + self.dims.len() * 8 + dtype_bytes);
        bytes.push(u8::from(self.keepdim));
        bytes.extend(
            u32::try_from(self.dims.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );

        for dim in &self.dims {
            bytes.extend((*dim as i64).to_le_bytes());
        }
        encode_dtype(self.dtype, &mut bytes);

        bytes
    }

    /// Inverse of [`Self::encode`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] when the byte string is truncated or the count does not fit.
    pub fn decode(bytes: &[u8]) -> Result<Self, TensorError> {
        if bytes.len() < 5 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "reduction attributes are truncated",
            ));
        }

        let keepdim = bytes[0] != 0;
        let count = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
        let axes_end = 5usize.saturating_add(count.saturating_mul(8));

        if bytes.len() < axes_end {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "reduction attributes are truncated",
            ));
        }

        let rest = &bytes[5..axes_end];
        let mut dims = Vec::with_capacity(count);
        let (chunks, _) = rest.as_chunks::<8>();
        for chunk in chunks.iter().take(count) {
            let word = *chunk;
            let dim = isize::try_from(i64::from_le_bytes(word))
                .map_err(|_| TensorError::new(ErrorKind::Shape, "reduction axis does not fit"))?;
            dims.push(dim);
        }

        let mut options = Self::new(dims, keepdim);
        options.dtype = decode_dtype(&bytes[axes_end..])?;

        Ok(options)
    }
}

pub(crate) fn encode_dtype(dtype: Option<DtypeIdentity>, bytes: &mut Vec<u8>) {
    if let Some(dtype) = dtype {
        bytes.push(255);
        bytes.extend(dtype.name.as_bytes());
        bytes.push(0);
        bytes.extend(dtype.version.as_bytes());
    }
}

pub(crate) fn decode_dtype(bytes: &[u8]) -> Result<Option<DtypeIdentity>, TensorError> {
    if bytes.is_empty() {
        return Ok(None);
    }

    NumericKind::ALL
        .into_iter()
        .map(|kind| kind.dtype().identity())
        .find(|dtype| {
            bytes.first() == Some(&255)
                && bytes[1..]
                    .strip_prefix(dtype.name.as_bytes())
                    .is_some_and(|rest| {
                        rest.first() == Some(&0) && &rest[1..] == dtype.version.as_bytes()
                    })
        })
        .map(Some)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, "unknown reduction dtype"))
}
