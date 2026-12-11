//! Preallocated key and value buffers for autoregressive decoding.

use crate::{
    Dtype, Element, ErrorKind, F32_DTYPE, F64_DTYPE, Tensor, TensorError, TensorOptions, no_grad,
};

/// The keys and values of the positions decoded so far, `[B, Hkv, capacity, D]` each, in
/// host memory, detached from gradient tracking.
///
/// The keys are stored depth-major, `[B, Hkv, D, capacity]`, so that the score product reads
/// each depth lane as a run of adjacent elements; [`Self::keys`] is the transposed view of
/// that storage. The values are stored as they are read, `[B, Hkv, capacity, D]`.
///
/// [`Self::append`] writes new positions behind the filled ones in place: nothing is
/// reallocated and no earlier position is copied. A full cache refuses more positions;
/// [`Self::grow`] reallocates explicitly. Tensors follow value semantics, so a view from
/// [`Self::keys`] or [`Self::values`] that is still alive at the next append keeps its
/// contents, and that append then copies the buffers once. A recorded gradient history
/// holds such views, so decoding belongs under [`no_grad`].
#[derive(Clone, Debug)]
pub struct KeyValueCache {
    keys: Tensor,
    values: Tensor,
    shape: [usize; 4],
    length: usize,
}

/// Projected rows in host memory: element `(sequence, position, head, depth)` is at
/// `(sequence · positions + position) · stride + first + head · D + depth`.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a, T> {
    pub(super) data: &'a [T],
    pub(super) stride: usize,
    pub(super) first: usize,
}

fn buffer_shape(buffer: &Tensor) -> [usize; 4] {
    <[usize; 4]>::try_from(buffer.shape()).expect("cache buffers are rank 4")
}

fn double(tensor: &Tensor) -> Result<bool, TensorError> {
    wide(tensor.dtype())
}

fn wide(dtype: &Dtype) -> Result<bool, TensorError> {
    let dtype = dtype.identity();
    if dtype == F64_DTYPE.identity() {
        Ok(true)
    } else if dtype == F32_DTYPE.identity() {
        Ok(false)
    } else {
        Err(TensorError::new(
            ErrorKind::Dtype,
            "a key/value cache holds F32 or F64",
        ))
    }
}

fn zeros(shape: [usize; 4], double: bool) -> Result<Tensor, TensorError> {
    let dtype = if double { &F64_DTYPE } else { &F32_DTYPE };
    let buffer = Tensor::zeros_with(&shape, TensorOptions::new(dtype))?;
    buffer.eval()?;
    Ok(buffer)
}

/// Positions `first..first + count` of a buffer, depth-major when `lanes`.
#[derive(Clone, Copy)]
struct Span {
    first: usize,
    count: usize,
    lanes: bool,
}

/// Writes the span's positions of `rows` into `buffer`, in place when the buffer's storage
/// is exclusive.
fn store<T: Element>(
    buffer: &mut Tensor,
    rows: Rows<'_, T>,
    span: Span,
) -> Result<(), TensorError> {
    let [batch, heads, third, fourth] = buffer_shape(buffer);
    let (capacity, depth) = if span.lanes {
        (fourth, third)
    } else {
        (third, fourth)
    };
    let write = |elements: &mut [T]| {
        for (sequence, position) in (0..batch)
            .flat_map(|sequence| (0..span.count).map(move |position| (sequence, position)))
        {
            let start = (sequence * span.count + position) * rows.stride + rows.first;
            let row = &rows.data[start..start + heads * depth];
            let slot = span.first + position;
            if span.lanes {
                // Lane `head · D + depth` of the sequence is one run of `capacity` positions.
                let runs =
                    elements[sequence * heads * depth * capacity..].chunks_exact_mut(capacity);
                for (run, &value) in runs.zip(row) {
                    run[slot] = value;
                }
            } else {
                for (head, values) in row.chunks_exact(depth.max(1)).enumerate() {
                    let at = ((sequence * heads + head) * capacity + slot) * depth;
                    elements[at..at + depth].copy_from_slice(values);
                }
            }
        }
    };

    match buffer.try_write::<T, _>(write) {
        Err(error) if error.kind() == ErrorKind::Allocation => buffer.host_write::<T, _>(write),
        result => result,
    }
}

/// The first `held` elements of each of the `runs` runs of `old` into the longer runs of
/// `grown`.
fn moved<T: Element>(
    old: &Tensor,
    grown: &mut Tensor,
    extent: (usize, usize),
) -> Result<(), TensorError> {
    let (runs, held) = extent;
    let source = old.host_read::<T>()?;
    let source = source.as_slice();
    if runs == 0 || source.is_empty() {
        return Ok(());
    }

    let short = source.len() / runs;
    grown.host_write::<T, _>(|elements| {
        let long = elements.len() / runs;
        for (from, to) in source
            .chunks_exact(short)
            .zip(elements.chunks_exact_mut(long))
        {
            to[..held].copy_from_slice(&from[..held]);
        }
    })
}

/// The depth-major shape of a key buffer for the logical `[B, Hkv, capacity, D]`.
const fn lanes(shape: [usize; 4]) -> [usize; 4] {
    [shape[0], shape[1], shape[3], shape[2]]
}

impl KeyValueCache {
    /// Empty F32 buffers of `[batch, key/value heads, capacity, head width]`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] if the shape cannot be laid out.
    /// [`ErrorKind::Allocation`] if the buffers cannot be allocated.
    pub fn new(shape: [usize; 4]) -> Result<Self, TensorError> {
        Self::with_options(shape, TensorOptions::new(&F32_DTYPE))
    }

    /// Empty buffers of the given shape in F32 or F64.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] for another dtype. Otherwise as for [`Self::new`].
    pub fn with_options(shape: [usize; 4], options: TensorOptions) -> Result<Self, TensorError> {
        let double = wide(options.dtype)?;
        Ok(Self {
            keys: zeros(lanes(shape), double)?,
            values: zeros(shape, double)?,
            shape,
            length: 0,
        })
    }

    /// A full cache of the head-split keys and values `[B, Hkv, S, D]`, copied once: the
    /// static memory of cross-attention.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] unless both are rank 4 with one shape; [`ErrorKind::Dtype`]
    /// unless both are F32 or both F64.
    pub fn from_heads(keys: &Tensor, values: &Tensor) -> Result<Self, TensorError> {
        if keys.rank() != 4 || keys.shape() != values.shape() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "cached keys and values are [B, Hkv, S, D] with one shape",
            ));
        }
        if double(keys)? != double(values)? {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "cached keys and values share a dtype",
            ));
        }

        let held = |tensor: Tensor| -> Result<Tensor, TensorError> {
            let held = tensor.contiguous()?;
            held.eval()?;
            Ok(held)
        };
        Ok(Self {
            keys: held(keys.detach().transpose(2, 3)?)?,
            values: held(values.detach())?,
            shape: buffer_shape(values),
            length: keys.shape()[2],
        })
    }

    /// `[batch, key/value heads, capacity, head width]`.
    #[inline]
    pub const fn shape(&self) -> [usize; 4] {
        self.shape
    }

    /// Positions the buffers can hold.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.shape[2]
    }

    /// Positions held.
    #[inline]
    pub const fn len(&self) -> usize {
        self.length
    }

    /// Whether no position is held.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// The held keys `[B, Hkv, len, D]`, a transposed view of the depth-major buffer.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] if the view cannot be formed.
    pub fn keys(&self) -> Result<Tensor, TensorError> {
        self.keys.narrow(3, 0, self.length)?.transpose(2, 3)
    }

    /// The held values `[B, Hkv, len, D]`, a view of the buffer.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] if the view cannot be formed.
    pub fn values(&self) -> Result<Tensor, TensorError> {
        self.values.narrow(2, 0, self.length)
    }

    /// Forgets every position and keeps the buffers.
    #[inline]
    pub const fn reset(&mut self) {
        self.length = 0;
    }

    /// Appends the head-split keys and values `[B, Hkv, T, D]` of `T` new positions.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] when the operands do not fit the buffers or fewer than `T`
    /// positions are free; [`ErrorKind::Dtype`] for another dtype.
    pub fn append(&mut self, keys: &Tensor, values: &Tensor) -> Result<(), TensorError> {
        let [batch, heads, _, depth] = self.shape();
        let fits = |tensor: &Tensor| {
            let shape = tensor.shape();
            shape.len() == 4 && (shape[0], shape[1], shape[3]) == (batch, heads, depth)
        };
        if !fits(keys) || keys.shape() != values.shape() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "appended keys and values are [B, Hkv, T, D] as the cache holds them",
            ));
        }

        let count = keys.shape()[2];
        let rows = |tensor: &Tensor| tensor.detach().transpose(1, 2);
        if double(&self.keys)? {
            let (keys, values) = (rows(keys)?.to_vec::<f64>()?, rows(values)?.to_vec::<f64>()?);
            self.extend((self.rows(&keys), self.rows(&values)), count)
        } else {
            let (keys, values) = (rows(keys)?.to_vec::<f32>()?, rows(values)?.to_vec::<f32>()?);
            self.extend((self.rows(&keys), self.rows(&values)), count)
        }
    }

    /// Reallocates to hold at least `capacity` positions and moves the held ones over.
    ///
    /// A `capacity` no larger than the current one changes nothing.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] or [`ErrorKind::Allocation`] as for [`Self::new`].
    pub fn grow(&mut self, capacity: usize) -> Result<(), TensorError> {
        let [batch, heads, held, depth] = self.shape();
        if capacity <= held {
            return Ok(());
        }

        let _guard = no_grad();
        let double = double(&self.keys)?;
        let shape = [batch, heads, capacity, depth];
        let plans = [
            (
                &mut self.keys,
                lanes(shape),
                (batch * heads * depth, self.length),
            ),
            (
                &mut self.values,
                shape,
                (batch * heads, self.length * depth),
            ),
        ];
        for (buffer, shape, extent) in plans {
            let mut grown = zeros(shape, double)?;
            if double {
                moved::<f64>(buffer, &mut grown, extent)?;
            } else {
                moved::<f32>(buffer, &mut grown, extent)?;
            }
            *buffer = grown;
        }

        self.shape = shape;
        Ok(())
    }

    /// The whole buffers, for tests of where appends write.
    #[cfg(test)]
    pub(super) const fn buffers(&self) -> (&Tensor, &Tensor) {
        (&self.keys, &self.values)
    }

    /// Position-major rows `[B, T, Hkv · D]` of a gathered operand.
    fn rows<'a, T>(&self, data: &'a [T]) -> Rows<'a, T> {
        let [_, heads, _, depth] = self.shape();
        Rows {
            data,
            stride: heads * depth,
            first: 0,
        }
    }

    /// Appends `count` positions of projected key and value rows.
    pub(super) fn extend<T: Element>(
        &mut self,
        rows: (Rows<'_, T>, Rows<'_, T>),
        count: usize,
    ) -> Result<(), TensorError> {
        if self.length + count > self.capacity() {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "the key/value cache is full: grow or reset it",
            ));
        }

        let _guard = no_grad();
        let span = Span {
            first: self.length,
            count,
            lanes: true,
        };
        store(&mut self.keys, rows.0, span)?;
        let span = Span {
            lanes: false,
            ..span
        };
        store(&mut self.values, rows.1, span)?;
        self.length += count;
        Ok(())
    }
}
