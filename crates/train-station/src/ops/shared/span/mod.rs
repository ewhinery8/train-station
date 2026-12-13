//! Collapsed live-layout spans. One setup per call; the inner loop does not divide.

use crate::layout::Layout;

/// Bound immutable native elements, caching the contiguous addressing fact once.
#[derive(Clone, Copy)]
pub(crate) struct ReadSpan<'a, T: Copy> {
    pointer: *const u8,
    layout: &'a Layout,
    packed: bool,
    element: std::marker::PhantomData<T>,
}

// SAFETY: the caller retains the immutable realized lease through the joined access.
unsafe impl<T: Copy + Send + Sync> Send for ReadSpan<'_, T> {}
// SAFETY: consumers only read initialized native elements of the validated layout.
unsafe impl<T: Copy + Send + Sync> Sync for ReadSpan<'_, T> {}

impl<'a, T: Copy> ReadSpan<'a, T> {
    #[inline]
    pub(crate) fn new(pointer: *const u8, layout: &'a Layout) -> Self {
        Self {
            pointer,
            layout,
            packed: layout.is_contiguous() && layout.element_stride() == std::mem::size_of::<T>(),
            element: std::marker::PhantomData,
        }
    }

    #[inline]
    pub(crate) const fn is_packed(self) -> bool {
        self.packed
    }

    #[inline]
    pub(crate) fn get(self, index: usize) -> T {
        let offset = if self.packed {
            self.layout.byte_offset() + index * std::mem::size_of::<T>()
        } else {
            super::canonical::logical_offset(self.layout, index)
        };

        // SAFETY: the caller proves the logical index and native dtype of this realized lease.
        unsafe { self.pointer.add(offset).cast::<T>().read_unaligned() }
    }

    /// The address of logical element `index` of any layout.
    #[inline]
    pub(crate) fn address(self, index: usize) -> *const u8 {
        let offset = if self.packed {
            self.layout.byte_offset() + index * std::mem::size_of::<T>()
        } else {
            super::canonical::logical_offset(self.layout, index)
        };

        self.pointer.wrapping_add(offset)
    }

    #[inline]
    pub(crate) fn pointer_at(self, index: usize) -> *const T {
        // SAFETY: the caller uses this only on a packed native span at a valid row origin.
        unsafe {
            self.pointer
                .add(self.layout.byte_offset() + index * std::mem::size_of::<T>())
                .cast()
        }
    }
}

pub(super) const INLINE: usize = 8;

pub(crate) use super::span_walk::LayoutWalk;

/// How an elementwise kernel walks its operands.
///
/// [`Self::GeneralStrided`] is the scalar fallback. The other variants are real
/// ISA bodies over the live bytes: no expanded, packed, or padded copy.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum SpanClass {
    PackedContiguous,
    ScalarSplat,
    RowBroadcast,
    ContiguousInner,
    GeneralStrided,
}

impl SpanClass {
    #[inline]
    pub(crate) const fn is_vector(self) -> bool {
        !matches!(self, Self::GeneralStrided)
    }

    #[inline]
    pub(crate) const fn uses_live_cursor(self) -> bool {
        matches!(
            self,
            Self::ScalarSplat | Self::RowBroadcast | Self::ContiguousInner
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct Dim {
    pub(super) size: usize,
    pub(super) stride: [isize; 3],
}

impl Dim {
    pub(super) const EMPTY: Self = Self {
        size: 0,
        stride: [0; 3],
    };
}

struct SpillAxis {
    size: usize,
    stride: [isize; 3],
}

/// Outer-axis cursor plus the contiguous or zero inner stride.
pub(crate) struct SpanPlan {
    pub class: SpanClass,
    pub numel: usize,
    pub inner: usize,
    pub ops: u8,
    pub base: [usize; 3],
    pub inner_stride: [isize; 3],
    outer_len: usize,
    outer_size: [usize; INLINE],
    outer_stride: [[isize; 3]; INLINE],
    spill: Option<Box<[SpillAxis]>>,
}

impl SpanPlan {
    #[inline]
    pub(crate) fn outer_len(&self) -> usize {
        self.outer_len
    }

    #[inline]
    pub(crate) fn outer_size(&self, axis: usize) -> usize {
        match &self.spill {
            Some(spill) => spill[axis].size,
            None => self.outer_size[axis],
        }
    }

    #[inline]
    pub(crate) fn outer_stride(&self, axis: usize, op: usize) -> isize {
        match &self.spill {
            Some(spill) => spill[axis].stride[op],
            None => self.outer_stride[axis][op],
        }
    }
}

pub(crate) fn binary_span_class(left: &Layout, right: &Layout, out: &Layout) -> SpanClass {
    classify::<false>(&[left, right, out], out.numel()).class
}

pub(crate) fn unary_span_class(input: &Layout, out: &Layout) -> SpanClass {
    classify::<false>(&[input, out], out.numel()).class
}

pub(crate) fn binary_plan(left: &Layout, right: &Layout, out: &Layout) -> SpanPlan {
    classify::<false>(&[left, right, out], out.numel())
}

pub(crate) fn unary_plan(input: &Layout, out: &Layout) -> SpanPlan {
    classify::<false>(&[input, out], out.numel())
}

/// Signed-outer F32 Div classification, used only by tests; ordinary eager classification
/// does not use it.
/// Inputs have the call's validated broadcast geometry; the output is fresh.
#[cfg(test)]
pub(super) fn div_signed_outer_plan(
    left: &Layout,
    right: &Layout,
    out: &Layout,
) -> Option<SpanPlan> {
    if !out.is_contiguous()
        || [left, right, out]
            .iter()
            .any(|layout| layout.element_stride() != 4)
    {
        return None;
    }

    let plan = classify::<true>(&[left, right, out], out.numel());

    plan.class.uses_live_cursor().then_some(plan)
}

fn classify<const SIGNED_OUTER: bool>(layouts: &[&Layout], numel: usize) -> SpanPlan {
    #[cfg(test)]
    tests::note();
    let ops = layouts.len();
    let out = layouts[ops - 1];

    if numel == 0 || out.rank() == 0 {
        return trivial(ops, layouts, numel);
    }

    // One element width for every operand: 4 (F32) or 8 (F64). A mixed-width call is general.
    let element = layouts[0].element_stride();
    if (element != 4 && element != 8)
        || layouts
            .iter()
            .any(|layout| layout.element_stride() != element)
    {
        return general(ops, layouts, numel);
    }

    let rank = out.rank();

    if layouts[..ops - 1].iter().any(|layout| layout.rank() > rank) {
        return general(ops, layouts, numel);
    }

    if rank <= INLINE {
        let mut dims = [Dim::EMPTY; INLINE];
        fill_dims(&mut dims[..rank], layouts);
        finish::<SIGNED_OUTER>(layouts, &mut dims[..rank], (ops, numel, element))
    } else {
        let mut dims = vec![Dim::EMPTY; rank];
        fill_dims(&mut dims, layouts);
        finish::<SIGNED_OUTER>(layouts, &mut dims, (ops, numel, element))
    }
}

fn finish<const SIGNED_OUTER: bool>(
    layouts: &[&Layout],
    dims: &mut [Dim],
    shape: (usize, usize, usize),
) -> SpanPlan {
    let (ops, numel, element) = shape;

    let mut len = dims.len();
    len = drop_singular(dims, len);

    if !SIGNED_OUTER && any_negative(dims, len, ops) {
        return general(ops, layouts, numel);
    }

    len = collapse(dims, len, ops);
    // Even the signed-outer classification requires forward unit/zero input steps and
    // a forward unit output step in the collapsed inner run.
    let class = decide(dims, len, (ops, element as isize));

    if !class.uses_live_cursor() && class != SpanClass::PackedContiguous {
        return general(ops, layouts, numel);
    }

    plan_from(Built {
        class,
        dims,
        len,
        ops,
        layouts,
        numel,
    })
}

struct Built<'a> {
    class: SpanClass,
    dims: &'a [Dim],
    len: usize,
    ops: usize,
    layouts: &'a [&'a Layout],
    numel: usize,
}

fn trivial(ops: usize, layouts: &[&Layout], numel: usize) -> SpanPlan {
    plan_from(Built {
        class: SpanClass::PackedContiguous,
        dims: &[],
        len: 0,
        ops,
        layouts,
        numel,
    })
}

fn general(ops: usize, layouts: &[&Layout], numel: usize) -> SpanPlan {
    plan_from(Built {
        class: SpanClass::GeneralStrided,
        dims: &[],
        len: 0,
        ops,
        layouts,
        numel,
    })
}

fn fill_dims(dims: &mut [Dim], layouts: &[&Layout]) {
    let out = layouts[layouts.len() - 1];
    let shape = out.shape();
    let out_strides = out.byte_strides();
    for (axis, dim) in dims.iter_mut().enumerate() {
        dim.size = shape[axis];
        dim.stride[layouts.len() - 1] = out_strides[axis];
        for (op, layout) in layouts.iter().enumerate().take(layouts.len() - 1) {
            dim.stride[op] = broadcast_stride(layout, shape, axis);
        }
    }
}

fn broadcast_stride(input: &Layout, out_shape: &[usize], axis: usize) -> isize {
    let leading = out_shape.len() - input.rank();

    if axis < leading {
        return 0;
    }

    let in_axis = axis - leading;
    if input.shape()[in_axis] == 1 && out_shape[axis] != 1 {
        0
    } else {
        input.byte_strides()[in_axis]
    }
}

pub(super) fn drop_singular(dims: &mut [Dim], len: usize) -> usize {
    let mut write = 0;

    for read in 0..len {
        if dims[read].size > 1 {
            dims[write] = dims[read];
            write += 1;
        }
    }

    write
}

fn any_negative(dims: &[Dim], len: usize, ops: usize) -> bool {
    (0..len).any(|axis| (0..ops).any(|op| dims[axis].stride[op] < 0))
}

pub(super) fn collapse(dims: &mut [Dim], mut len: usize, ops: usize) -> usize {
    if len <= 1 {
        return len;
    }

    let mut inner_at = len - 1;
    while inner_at > 0 {
        let outer_at = inner_at - 1;
        if let Some(merged) = try_merge(dims[outer_at], dims[inner_at], ops) {
            dims[outer_at] = merged;
            for index in inner_at..len - 1 {
                dims[index] = dims[index + 1];
            }
            len -= 1;
            inner_at = if outer_at + 1 < len {
                outer_at + 1
            } else {
                outer_at
            };
            if inner_at == 0 {
                break;
            }
        } else {
            inner_at -= 1;
        }
    }

    len
}

fn try_merge(outer: Dim, inner: Dim, ops: usize) -> Option<Dim> {
    let size = outer.size.checked_mul(inner.size)?;
    let n = inner.size as isize;
    let mut stride = [0; 3];

    for (op, slot) in stride.iter_mut().enumerate().take(ops) {
        let so = outer.stride[op];
        let si = inner.stride[op];
        if so != si.wrapping_mul(n) && (so != 0 || si != 0) {
            return None;
        }
        *slot = if si == 0 && so == 0 { 0 } else { si };
    }

    Some(Dim { size, stride })
}

fn decide(dims: &[Dim], len: usize, shape: (usize, isize)) -> SpanClass {
    let (ops, element) = shape;
    let out = ops - 1;

    if len == 0 {
        return SpanClass::PackedContiguous;
    }

    let inner = len - 1;
    if dims[inner].stride[out] != element {
        return SpanClass::GeneralStrided;
    }

    for op in 0..out {
        let stride = dims[inner].stride[op];
        if stride != 0 && stride != element {
            return SpanClass::GeneralStrided;
        }
    }

    if len == 1 {
        return if (0..out).any(|op| dims[0].stride[op] == 0) {
            SpanClass::ScalarSplat
        } else {
            SpanClass::PackedContiguous
        };
    }

    let row = (0..out).any(|op| {
        dims[inner].stride[op] == element && (0..inner).all(|axis| dims[axis].stride[op] == 0)
    });

    if row && len == 2 {
        SpanClass::RowBroadcast
    } else {
        SpanClass::ContiguousInner
    }
}

fn plan_from(built: Built<'_>) -> SpanPlan {
    let Built {
        class,
        dims,
        len,
        ops,
        layouts,
        numel,
    } = built;

    let mut base = [0; 3];
    for (op, layout) in layouts.iter().enumerate() {
        base[op] = layout.byte_offset();
    }

    let mut plan = SpanPlan {
        class,
        numel,
        inner: numel.max(1),
        ops: ops as u8,
        base,
        inner_stride: [0; 3],
        outer_len: 0,
        outer_size: [0; INLINE],
        outer_stride: [[0; 3]; INLINE],
        spill: None,
    };

    debug_assert!(usize::from(plan.ops) >= 2);
    if !class.uses_live_cursor() || len == 0 {
        return plan;
    }

    let inner = len - 1;
    plan.inner = dims[inner].size;
    plan.inner_stride = dims[inner].stride;
    plan.outer_len = inner;

    if inner <= INLINE {
        for (axis, dim) in dims.iter().enumerate().take(inner) {
            plan.outer_size[axis] = dim.size;
            plan.outer_stride[axis] = dim.stride;
        }
    } else {
        let spill: Vec<SpillAxis> = dims
            .iter()
            .take(inner)
            .map(|dim| SpillAxis {
                size: dim.size,
                stride: dim.stride,
            })
            .collect();
        plan.spill = Some(spill.into_boxed_slice());
    }

    plan
}

#[cfg(test)]
pub(super) mod tests;
