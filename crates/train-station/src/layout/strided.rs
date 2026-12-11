//! The strided layout and its checked construction.

use crate::error::{ErrorKind, TensorError};
use crate::layout::axes::{Axes, INLINE_RANK};

/// Checked mapping from logical tensor indices to storage bytes, with signed byte strides.
///
/// A layout records the shape, the byte stride of each axis, the byte offset of the origin
/// and the element stride. The logical element count and the address span are distinct, and
/// all index arithmetic is checked once, when the layout is built. Get a tensor's layout with
/// [`Tensor::layout`](crate::Tensor::layout).
#[derive(PartialEq, Eq)]
pub struct Layout {
    pub(super) byte_offset: usize,
    axes: Axes,
    pub(super) element_stride: usize,
    pub(super) numel: usize,
    span: Option<(usize, usize)>,
    pub(super) contiguous: bool,
}

const _: () = assert!(
    std::mem::size_of::<Layout>() <= 256,
    "Layout is per-tensor metadata; keep it ≤ 256 bytes"
);

impl Layout {
    /// Creates a rank-0 layout: shape `[]`, no strides, byte offset 0.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] if `element_stride` is zero.
    pub fn scalar(element_stride: usize) -> Result<Self, TensorError> {
        Self::from_shape(&[], element_stride)
    }

    /// Creates a contiguous row-major layout for `shape`, with elements `element_stride`
    /// bytes apart.
    ///
    /// An empty `shape` is a scalar. If a layout with a zero extent cannot represent its
    /// row-major strides, those strides are zero.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Layout`] if `element_stride` is zero, or if the strides, the element count
    /// or the address span of a nonempty layout overflow.
    pub fn from_shape(shape: &[usize], element_stride: usize) -> Result<Self, TensorError> {
        if shape.len() <= INLINE_RANK {
            let mut strides = [0isize; INLINE_RANK];
            fill_row_major(&mut strides[..shape.len()], shape, element_stride)?;
            Self::with_offset_strides(shape, 0, &strides[..shape.len()], element_stride)
        } else {
            let mut strides = vec![0isize; shape.len()];
            fill_row_major(&mut strides, shape, element_stride)?;
            Self::with_offset_strides(shape, 0, &strides, element_stride)
        }
    }

    #[inline]
    /// Logical extents in axis order.
    pub fn shape(&self) -> &[usize] {
        self.axes.shape()
    }

    #[inline]
    /// Number of logical axes; zero for a scalar.
    pub fn rank(&self) -> usize {
        self.shape().len()
    }

    /// Logical element count: the product of the dimensions, 1 for a scalar and 0 if any
    /// dimension is 0.
    #[inline]
    pub const fn numel(&self) -> usize {
        self.numel
    }

    #[inline]
    /// Byte displacement of the logical origin from the allocation base.
    pub const fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    #[inline]
    /// Signed byte displacement for advancing one element on each axis.
    pub fn byte_strides(&self) -> &[isize] {
        self.axes.strides()
    }

    #[inline]
    /// Packed element spacing in bytes, including dtype alignment padding.
    pub const fn element_stride(&self) -> usize {
        self.element_stride
    }

    /// Whether the elements are compact row-major from the byte offset.
    ///
    /// Empty and scalar layouts are contiguous.
    #[inline]
    pub const fn is_contiguous(&self) -> bool {
        self.contiguous
    }

    #[inline]
    /// Whether any axis has zero extent.
    pub const fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// Reachable byte range `(start, end)` from the allocation base, including element width.
    ///
    /// Returns `None` for an empty layout.
    #[inline]
    pub const fn address_span(&self) -> Option<(usize, usize)> {
        self.span
    }

    /// Arbitrary signed-stride layout. Shape and stride ranks must match.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Layout`] on rank mismatch, shape-product overflow, or
    /// an overflowing address span for a nonempty layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_offset_strides(
        shape: &[usize],
        byte_offset: usize,
        byte_strides: &[isize],
        element_stride: usize,
    ) -> Result<Self, TensorError> {
        if element_stride == 0 {
            return Err(invalid_layout("element stride must be nonzero"));
        }
        if shape.len() != byte_strides.len() {
            return Err(invalid_layout("shape and byte-stride ranks differ"));
        }

        let numel = checked_logical_len(shape)?;

        let span = if numel == 0 {
            None
        } else {
            Some(compute_span(
                (shape, byte_strides),
                byte_offset,
                element_stride,
            )?)
        };

        let contiguous = is_row_major_contiguous(shape, byte_strides, element_stride);

        // Every check has read the argument slices by now, so the axes are the last thing
        // built and are stored straight into the returned layout. Building them before a
        // check keeps them in a temporary that is copied here afterwards.
        Ok(Self {
            byte_offset,
            axes: Axes::from_slices(shape, byte_strides),
            element_stride,
            numel,
            span,
            contiguous,
        })
    }

    /// Rank-0 layout at `byte_offset`: one element, contiguous.
    ///
    /// The offset must be a reachable element start of a layout whose address span the
    /// caller already checked, so `byte_offset + element_stride` cannot overflow.
    #[inline]
    pub(crate) fn point(byte_offset: usize, element_stride: usize) -> Self {
        debug_assert!(element_stride != 0 && byte_offset.checked_add(element_stride).is_some());
        Self {
            byte_offset,
            axes: Axes::Inline {
                rank: 0,
                shape: [0; INLINE_RANK],
                strides: [0; INLINE_RANK],
            },
            element_stride,
            numel: 1,
            span: Some((byte_offset, byte_offset.wrapping_add(element_stride))),
            contiguous: true,
        }
    }

    /// This shape and strides with the base moved to `byte_offset`.
    ///
    /// The address span moves with the offset (an empty layout keeps none). The caller names
    /// an offset of a sibling layout whose own span was already checked, such as the next
    /// slab of a `select` axis, so no overflow can occur; the shift wraps as the walks do.
    #[inline]
    pub(crate) fn rebased(&self, byte_offset: usize) -> Self {
        let shift = byte_offset.wrapping_sub(self.byte_offset);
        let mut layout = self.clone();
        layout.byte_offset = byte_offset;
        layout.span = self
            .span
            .map(|(start, end)| (start.wrapping_add(shift), end.wrapping_add(shift)));

        layout
    }

    /// `==` over the four facts every other field derives from, comparing only live axes.
    #[inline]
    pub(crate) fn same_as(&self, other: &Self) -> bool {
        self.byte_offset == other.byte_offset
            && self.element_stride == other.element_stride
            && same_axes(self.shape(), other.shape())
            && same_axes(self.byte_strides(), other.byte_strides())
    }

    /// Allocation capacity needed for encoded elements, including the base offset.
    #[inline]
    pub(crate) fn checkout_bytes(&self, encoded_width: usize) -> usize {
        let Some((_, end)) = self.span else {
            return 0;
        };
        end - self.element_stride + encoded_width
    }
}

impl Clone for Layout {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            byte_offset: self.byte_offset,
            axes: self.axes.clone(),
            element_stride: self.element_stride,
            numel: self.numel,
            span: self.span,
            contiguous: self.contiguous,
        }
    }

    /// Copies straight into `self`; an inline rank takes no temporary layout.
    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.byte_offset = source.byte_offset;
        self.axes.clone_from(&source.axes);
        self.element_stride = source.element_stride;
        self.numel = source.numel;
        self.span = source.span;
        self.contiguous = source.contiguous;
    }
}

impl std::fmt::Debug for Layout {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Layout")
            .field("byte_offset", &self.byte_offset)
            .field("shape", &self.shape())
            .field("byte_strides", &self.byte_strides())
            .field("element_stride", &self.element_stride)
            .finish()
    }
}

#[inline]
fn same_axes<T: PartialEq>(left: &[T], right: &[T]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(left, right)| left == right)
}

pub(super) fn invalid_layout(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Layout, message)
}

pub(super) fn span_overflow() -> TensorError {
    invalid_layout("address span overflowed")
}

pub(super) fn checked_logical_len(shape: &[usize]) -> Result<usize, TensorError> {
    if shape.is_empty() {
        return Ok(1);
    }
    if shape.contains(&0) {
        return Ok(0);
    }

    let mut count = 1usize;
    for &dim in shape {
        count = count
            .checked_mul(dim)
            .ok_or_else(|| invalid_layout("shape product overflowed"))?;
    }

    Ok(count)
}

pub(super) fn fill_row_major(
    strides: &mut [isize],
    shape: &[usize],
    element_stride: usize,
) -> Result<(), TensorError> {
    let mut next = element_stride;

    for i in (0..shape.len()).rev() {
        let Ok(stride) = isize::try_from(next) else {
            return unused_row_major(strides, shape);
        };
        strides[i] = stride;

        if i > 0 {
            let Some(product) = next.checked_mul(shape[i]) else {
                return unused_row_major(strides, shape);
            };
            next = product;
        }
    }

    Ok(())
}

fn unused_row_major(strides: &mut [isize], shape: &[usize]) -> Result<(), TensorError> {
    if shape.contains(&0) {
        // Empty layouts have no reachable addresses, including through views.
        strides.fill(0);
        Ok(())
    } else {
        Err(invalid_layout("contiguous byte stride overflowed"))
    }
}

fn compute_span(
    (shape, strides): (&[usize], &[isize]),
    byte_offset: usize,
    element_stride: usize,
) -> Result<(usize, usize), TensorError> {
    let mut min_start = byte_offset as i128;
    let mut max_start = min_start;

    for (&dim, &stride) in shape.iter().zip(strides) {
        let last_index = (dim - 1) as i128;
        let delta = last_index
            .checked_mul(stride as i128)
            .ok_or_else(span_overflow)?;

        if delta >= 0 {
            max_start = max_start.checked_add(delta).ok_or_else(span_overflow)?;
        } else {
            min_start = min_start.checked_add(delta).ok_or_else(span_overflow)?;
        }
    }

    if min_start < 0 {
        return Err(span_overflow());
    }

    let max_end = max_start
        .checked_add(element_stride as i128)
        .ok_or_else(span_overflow)?;

    let min_start = usize::try_from(min_start).map_err(|_| span_overflow())?;
    let max_end = usize::try_from(max_end).map_err(|_| span_overflow())?;

    Ok((min_start, max_end))
}

fn is_row_major_contiguous(shape: &[usize], strides: &[isize], element_stride: usize) -> bool {
    if shape.is_empty() || shape.contains(&0) {
        return true;
    }

    let mut expected = element_stride;
    for i in (0..shape.len()).rev() {
        let dim = shape[i];
        if dim > 1 {
            if expected > isize::MAX as usize || strides[i] != expected as isize {
                return false;
            }
            let Some(next) = expected.checked_mul(dim) else {
                return false;
            };
            expected = next;
        }
    }

    true
}
