//! Pending cotangents: dense tensors, or one buffer that iterator items add into in place.
//!
//! A tensor with `N` iterator items receives `N` cotangents, each non-zero in one element or
//! one slab of the parent. Building and adding one parent-shaped tensor per item costs
//! `O(N * M)` for a parent of `M` elements. [`Scatter`] is one exclusive parent-shaped buffer
//! that each item adds into where it lives. For one item family this costs
//! `O(M + sum of item sizes)`. With `K` switches between overlapping families, the
//! incumbent's outside-region normalization adds up to `O(K * M)` visits.
//!
//! A test-only candidate normalizes just the previous exact region minus the arriving
//! region. It visits at most the previous item's size per switch, with the same one-buffer
//! storage. B1–B5 own completed-work timing and selection; production retains the incumbent.
//!
//! The result must equal the dense chain `slot = slot + onehot(item)` bit for bit. The
//! two places a sum of zeros can differ are signed zero and arrival order:
//!
//! * a lone contribution keeps `-0` (it is stored, not added to `+0`);
//! * a later contribution that does not cover a cell adds `+0` to it, which turns `-0` into
//!   `+0`; a cell covered by every contribution keeps the exact chain `((a + b) + c)`.
//!
//! `exact` bounds the cells that can still need `x + 0.0`; outside it, zero addition
//! is idempotent (including already-quieted NaNs). Repeated positions preserve their exact
//! addition chain. A disjoint same-family position normalizes the old region and clears
//! `exact`. A potentially overlapping family preserves the intersection's next seeded add
//! and moves `exact` to the arriving region.

use std::mem;
use std::rc::Rc;
use std::slice;

mod checks;
mod normalise;
mod scalar;
#[cfg(test)]
mod tests;
use checks::{HOST_MEMORY_REQUIRED, check_item, disjoint};
use scalar::ItemScalar;

use crate::error::TensorError;
use crate::execution::Value;
use crate::layout::{Layout, LogicalCopy, copy_logical, visit_logical_offsets};
use crate::ops::shared::adjoint::schedule::{CheckedDense, checkout_dense, publish_checked};
use crate::runtime::{MemoryDomain, Runtime};
use crate::tensor::Tensor;

use crate::gradtrack::graph::TrackSlot;
use crate::gradtrack::view_save::{ItemPosition, ItemSave};

/// The cotangent a gradient slot holds before its node or leaf consumes it.
#[derive(Default)]
pub(super) enum Pending {
    /// Nothing has arrived.
    #[default]
    Empty,
    /// An evaluated tensor, the sum of the dense contributions so far.
    Dense(Tensor),
    /// A parent-shaped buffer that item contributions add into in place.
    Scatter(Box<Scatter>),
}

const _: () = assert!(
    size_of::<Pending>() == size_of::<Option<Tensor>>(),
    "a pending cotangent must stay the size of the optional tensor it replaces"
);

/// One cotangent arriving at a slot.
pub(super) enum Contribution<'a> {
    /// An evaluated parent-shaped tensor.
    Dense(&'a Tensor),
    /// The cotangent of one iterator item and its position in the parent.
    Item(&'a ItemSave, &'a Tensor),
}

/// Exclusive parent-shaped primal-dtype buffer that accumulates item cotangents.
pub(super) struct Scatter {
    checked: CheckedDense,
    runtime: Runtime,
    exact: Option<ItemPosition>,
    #[cfg(test)]
    narrow: bool,
}

/// The cells an item covers as `outer` blocks of `inner` cells, `size` blocks apart.
///
/// An element is the degenerate case `outer = inner = 1`, `size = numel`.
#[derive(Clone, Copy)]
struct Region {
    outer: usize,
    size: usize,
    inner: usize,
    index: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Write {
    Store,
    Add,
}

impl Region {
    /// The region of a valid position; empty parents need no block geometry.
    fn of(parent: &Layout, position: ItemPosition) -> Result<Self, TensorError> {
        let shape = parent.shape();
        let (index, bound) = match position {
            ItemPosition::Element { index } => (index, parent.numel()),
            ItemPosition::Slab { dim, index } => (index, shape.get(dim).copied().unwrap_or(0)),
        };

        if index >= bound {
            return Err(TensorError::gradient("item position is outside its parent"));
        }
        if parent.numel() == 0 {
            return Ok(Self::NONE);
        }

        Ok(match position {
            ItemPosition::Element { .. } => Self {
                outer: 1,
                size: bound,
                inner: 1,
                index,
            },
            ItemPosition::Slab { dim, .. } => Self {
                outer: shape[..dim].iter().product(),
                size: bound,
                inner: shape[dim + 1..].iter().product(),
                index,
            },
        })
    }

    // Only a validated position in an empty parent can produce this region.
    const NONE: Self = Self {
        outer: 0,
        size: 0,
        inner: 0,
        index: 0,
    };

    /// First cell of block `outer_at`.
    #[inline]
    const fn block(self, outer_at: usize) -> usize {
        (outer_at * self.size + self.index) * self.inner
    }
}

impl Pending {
    /// Adds `contribution` in arrival order, equal to `slot + dense(contribution)`.
    ///
    /// Dense into dense or empty, the path of every operation but an iterator item, is the
    /// two-line tensor sum the slot held before items existed.
    #[inline]
    pub(super) fn add(&mut self, contribution: Contribution<'_>) -> Result<(), TensorError> {
        match (&mut *self, contribution) {
            (Self::Empty, Contribution::Dense(part)) => {
                *self = Self::Dense(part.clone());
                Ok(())
            }
            (Self::Dense(existing), Contribution::Dense(part)) => {
                *existing = deferred_sum(existing, part)?;
                Ok(())
            }
            (_, contribution) => self.add_other(contribution),
        }
    }

    /// The combinations with an item or a scatter buffer.
    #[cold]
    #[inline(never)]
    fn add_other(&mut self, contribution: Contribution<'_>) -> Result<(), TensorError> {
        *self = match (mem::take(self), contribution) {
            (Self::Empty, Contribution::Item(item, gradient)) => {
                if item.parent.numel() == 0 {
                    Self::Dense(super::zeros_like_shape(gradient, item.parent.shape())?)
                } else {
                    Self::Scatter(Box::new(Scatter::first(item, gradient)?))
                }
            }
            (Self::Dense(existing), Contribution::Item(item, gradient)) => {
                if item.parent.numel() == 0 {
                    Self::Dense(existing)
                } else {
                    Self::Scatter(Box::new(Scatter::from_dense(&existing, item, gradient)?))
                }
            }
            (Self::Scatter(scatter), Contribution::Dense(part)) => {
                Self::Dense(eval_sum(&scatter.finish(), part)?)
            }
            (Self::Scatter(mut scatter), Contribution::Item(item, gradient)) => {
                scatter.add(item, gradient)?;
                Self::Scatter(scatter)
            }
            (_, Contribution::Dense(_)) => unreachable!("dense sums are handled inline"),
        };
        Ok(())
    }

    /// The accumulated cotangent in place, finishing a scatter buffer into a dense tensor;
    /// `None` if nothing arrived.
    #[inline]
    pub(super) fn settle(&mut self) -> Option<&Tensor> {
        if matches!(self, Self::Scatter(_))
            && let Self::Scatter(scatter) = mem::take(self)
        {
            *self = Self::Dense(scatter.finish());
        }

        match self {
            Self::Dense(tensor) => Some(tensor),
            _ => None,
        }
    }

    /// The accumulated cotangent, if any contribution arrived.
    #[inline]
    pub(super) fn into_tensor(self) -> Option<Tensor> {
        match self {
            Self::Empty => None,
            Self::Dense(tensor) => Some(tensor),
            Self::Scatter(scatter) => Some(scatter.finish()),
        }
    }
}

impl Scatter {
    /// A buffer holding only this item: its cells stored, the rest `+0`.
    pub(super) fn first(item: &ItemSave, gradient: &Tensor) -> Result<Self, TensorError> {
        let region = check_item(item, gradient)?;
        let mut scatter = Self::zeroed(item, gradient)?;
        scatter.exact = Some(item.position);
        scatter.write(gradient, (region, Write::Store))?;
        Ok(scatter)
    }

    /// `dense + onehot(item)`: cells outside the item are `dense + 0`, cells inside add.
    fn from_dense(dense: &Tensor, item: &ItemSave, gradient: &Tensor) -> Result<Self, TensorError> {
        let region = check_item(item, gradient)?;

        if dense.shape() != item.parent.shape() || dense.dtype() != gradient.dtype() {
            return Err(TensorError::gradient(
                "accumulated cotangent does not match the parent",
            ));
        }

        let mut scatter = Self::zeroed(item, gradient)?;
        let lease = Value::realize(dense.value())?;
        if lease.device().memory_domain() != MemoryDomain::Host {
            return Err(TensorError::device(HOST_MEMORY_REQUIRED));
        }

        // SAFETY: the lease spans the realized layout of `dense`; the checkout is an exclusive
        // packed buffer of the same element count in another allocation.
        unsafe {
            copy_logical(
                LogicalCopy {
                    source: lease.as_ptr(),
                    destination: scatter.checked.allocation.as_mut_ptr(),
                    width: gradient.dtype().width(),
                },
                dense.layout(),
                gradient.dtype().width(),
            );
        }
        drop(lease);

        scatter.normalise_outside(region);
        scatter.exact = Some(item.position);
        scatter.write(gradient, (region, Write::Add))?;
        Ok(scatter)
    }

    /// Checks out a parent-shaped buffer and zeroes it.
    fn zeroed(item: &ItemSave, gradient: &Tensor) -> Result<Self, TensorError> {
        let runtime = gradient.value().runtime();
        let mut checked = checkout_dense(runtime, item.parent.shape(), gradient.value().dtype())?;

        // SAFETY: checkout is exclusive packed storage; supported floating zero encodings are
        // all-zero.
        unsafe {
            checked
                .allocation
                .as_mut_ptr()
                .write_bytes(0, checked.layout.numel() * gradient.dtype().width());
        }

        #[cfg(test)]
        tests::record_buffer(checked.layout.numel() * gradient.dtype().width());

        Ok(Self {
            checked,
            runtime: Runtime::clone(runtime),
            exact: None,
            #[cfg(test)]
            narrow: tests::narrow_selected(),
        })
    }

    /// Adds one item's cotangent into its cells.
    pub(super) fn add(&mut self, item: &ItemSave, gradient: &Tensor) -> Result<(), TensorError> {
        let region = check_item(item, gradient)?;

        if item.parent.shape() != self.checked.layout.shape() {
            return Err(TensorError::gradient(
                "item parent does not match the accumulated one",
            ));
        }

        match self.exact {
            Some(held) if held == item.position => {}
            Some(held) if disjoint(held, item.position) => {
                self.normalise_region(Region::of(&item.parent, held)?);
                self.exact = None;
            }
            Some(held) => {
                #[cfg(test)]
                if self.narrow {
                    self.normalise_difference(Region::of(&item.parent, held)?, region);
                    self.exact = Some(item.position);
                    return self.write(gradient, (region, Write::Add));
                }
                let _ = held;
                self.normalise_outside(region);
                self.exact = Some(item.position);
            }
            None => {}
        }

        self.write(gradient, (region, Write::Add))
    }

    /// Publishes the buffer as an ordinary evaluated tensor.
    pub(super) fn finish(self) -> Tensor {
        publish_checked(&self.runtime, self.checked)
    }

    fn cells<E: crate::dtype::Element>(&mut self) -> &mut [E] {
        let numel = self.checked.layout.numel();
        // SAFETY: the checkout is an exclusive allocation of `numel` initialized, aligned
        // `E` cells (`zeroed`); dtype dispatch matches E, and only `&mut self` reaches them.
        unsafe {
            slice::from_raw_parts_mut(self.checked.allocation.as_mut_ptr().cast::<E>(), numel)
        }
    }

    /// Stores or adds the item's elements, in logical order, into `region`.
    fn write(&mut self, gradient: &Tensor, placement: (Region, Write)) -> Result<(), TensorError> {
        match gradient.dtype().identity() {
            identity if identity == crate::dtype::F16_DTYPE.identity() => {
                self.write_of::<crate::dtype::F16>(gradient, placement)
            }
            identity if identity == crate::dtype::BF16_DTYPE.identity() => {
                self.write_of::<crate::dtype::Bf16>(gradient, placement)
            }
            identity if identity == crate::dtype::F64_DTYPE.identity() => {
                self.write_of::<f64>(gradient, placement)
            }
            identity if identity == crate::dtype::C64_DTYPE.identity() => {
                self.write_of::<crate::dtype::C64>(gradient, placement)
            }
            identity if identity == crate::dtype::C128_DTYPE.identity() => {
                self.write_of::<crate::dtype::C128>(gradient, placement)
            }
            _ => self.write_of::<f32>(gradient, placement),
        }
    }

    fn write_of<E: ItemScalar>(
        &mut self,
        gradient: &Tensor,
        placement: (Region, Write),
    ) -> Result<(), TensorError> {
        let (region, write) = placement;

        if region.outer * region.inner == 0 {
            return Ok(());
        }

        let lease = Value::realize(gradient.value())?;
        if lease.device().memory_domain() != MemoryDomain::Host {
            return Err(TensorError::device(HOST_MEMORY_REQUIRED));
        }

        let layout = gradient.layout();
        let cells = self.cells::<E>();

        if layout.is_contiguous() {
            for outer_at in 0..region.outer {
                let start = region.block(outer_at);
                let target = &mut cells[start..start + region.inner];

                // SAFETY: the live lease covers these initialized encoded cells; the
                // exclusive checkout is a distinct allocation. Input alignment is not required.
                unsafe {
                    copy_or_add(
                        lease
                            .as_ptr()
                            .add(layout.byte_offset() + outer_at * region.inner * size_of::<E>()),
                        target,
                        write,
                    );
                }
            }

            return Ok(());
        }

        let (mut outer_at, mut j) = (0usize, 0usize);
        visit_logical_offsets(layout, |offset| {
            // SAFETY: the lease spans the realized layout; each logical offset covers one
            // initialized E encoding. Byte offsets need not satisfy E alignment.
            let value = unsafe { lease.as_ptr().add(offset).cast::<E>().read_unaligned() };
            let cell = &mut cells[region.block(outer_at) + j];

            match write {
                Write::Store => *cell = value,
                Write::Add => *cell = cell.plus(value),
            }

            j += 1;
            if j == region.inner {
                j = 0;
                outer_at += 1;
            }
        });

        Ok(())
    }
}

/// # Safety
/// Source covers target.len() initialized E encodings and does not overlap the aligned target.
#[inline]
unsafe fn copy_or_add<E: ItemScalar>(source: *const u8, target: &mut [E], write: Write) {
    match write {
        Write::Store => {
            // SAFETY: byte copying supports unaligned input; the caller proved both spans and
            // nonoverlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source,
                    target.as_mut_ptr().cast(),
                    size_of_val(target),
                );
            }
        }
        Write::Add => {
            for (index, cell) in target.iter_mut().enumerate() {
                // SAFETY: each logical encoded value is in the proven source span, possibly
                // unaligned.
                let value = unsafe {
                    source
                        .add(index * size_of::<E>())
                        .cast::<E>()
                        .read_unaligned()
                };
                *cell = cell.plus(value);
            }
        }
    }
}

pub(super) fn sum_existing(
    slot: &TrackSlot,
    incoming: Rc<Value>,
) -> Result<Rc<Value>, TensorError> {
    match slot.grad_value() {
        Some(existing) => sum_values(existing, &incoming),
        None => Ok(incoming),
    }
}

/// `existing + part`, evaluated. Accumulation never promotes: the two cotangents of one
/// parent must share a dtype, so a wrong-dtype VJP fails here rather than widening a gradient.
pub(super) fn eval_sum(existing: &Tensor, part: &Tensor) -> Result<Tensor, TensorError> {
    let sum = deferred_sum(existing, part)?;
    sum.eval()?;
    Ok(sum)
}

pub(crate) fn deferred_sum(existing: &Tensor, part: &Tensor) -> Result<Tensor, TensorError> {
    if existing.value().dtype() != part.value().dtype() {
        return Err(TensorError::gradient(
            "gradient contributions to one tensor have different dtypes",
        ));
    }
    existing.add(part)
}

pub(super) fn sum_values(
    existing: Rc<Value>,
    incoming: &Rc<Value>,
) -> Result<Rc<Value>, TensorError> {
    let left = Tensor::from_value(existing);
    let right = Tensor::from_value(Rc::clone(incoming));
    Ok(Rc::clone(eval_sum(&left, &right)?.value()))
}
