//! Typed storage at the row boundary; half values stay widened until publication.

use std::marker::PhantomData;
use std::ops::{Add, Mul, Sub};

use crate::dtype::{Bf16, Element, F16, Half};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::layout::Layout;
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::{LaneMask, Lanes, WideLanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::math::exp_f64::exp_f64;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::for_output_rows;
use crate::ops::shared::simd::Isa;

pub(in crate::ops::logsumexp) trait Float:
    LaneElement + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    const ZERO: Self;
    const NEG_INFINITY: Self;
    const LANES: usize;
    const BLOCK: usize = Self::LANES * 16;

    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    fn ln(self) -> Self;
}

macro_rules! float {
    ($type:ty, $lanes:expr) => {
        impl Float for $type {
            const ZERO: Self = 0.0;
            const NEG_INFINITY: Self = <$type>::NEG_INFINITY;
            const LANES: usize = $lanes;

            #[inline(always)]
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            #[inline(always)]
            fn ln(self) -> Self {
                self.ln()
            }
        }
    };
}
float!(f32, 64);
float!(f64, 32);

pub(in crate::ops::logsumexp) trait Storage: Element {
    type Acc: Float;

    fn widen(self) -> Self::Acc;
    fn narrow(value: Self::Acc) -> Self;

    /// # Safety
    /// The pointer covers `L::WIDTH` initialized storage values and the host supports `L`.
    unsafe fn load<L: LaneOps<Elem = Self::Acc>>(pointer: *const Self) -> L;

    /// # Safety
    /// `pointer` covers `L::WIDTH` exclusive slots and the host supports `L`.
    /// Half storage narrows once per element.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn store_vec<L: LaneOps<Elem = Self::Acc>>(pointer: *mut Self, values: L) {
        let mut expanded = [Self::Acc::ZERO; 16];
        // SAFETY: the local array covers every supported accumulator width.
        unsafe { values.store(expanded.as_mut_ptr()) };

        for (index, value) in expanded.iter().enumerate().take(L::WIDTH) {
            // SAFETY: the caller proved exclusive slots; this is the only narrowing.
            unsafe { pointer.add(index).write_unaligned(Self::narrow(*value)) };
        }
    }
}

macro_rules! native_storage {
    ($type:ty) => {
        impl Storage for $type {
            type Acc = Self;
            #[inline(always)]
            fn widen(self) -> Self {
                self
            }
            #[inline(always)]
            fn narrow(value: Self) -> Self {
                value
            }
            /// # Safety
            /// The caller proves a complete initialized vector and host eligibility.
            #[inline(always)]
            unsafe fn load<L: LaneOps<Elem = Self>>(pointer: *const Self) -> L {
                // SAFETY: the caller proved the initialized vector and host eligibility.
                unsafe { L::load(pointer) }
            }
            /// # Safety
            /// The caller proves exclusive slots for this vector and host eligibility.
            #[inline(always)]
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            unsafe fn store_vec<L: LaneOps<Elem = Self>>(pointer: *mut Self, values: L) {
                // SAFETY: the caller proved the destination vector and host eligibility.
                unsafe { values.store(pointer) }
            }
        }
    };
}
native_storage!(f32);
native_storage!(f64);

macro_rules! half_storage {
    ($type:ty) => {
        impl Storage for $type {
            type Acc = f32;
            #[inline(always)]
            fn widen(self) -> f32 {
                Half::widen(self)
            }
            #[inline(always)]
            fn narrow(value: f32) -> Self {
                Half::narrow(value)
            }
            /// # Safety
            /// The caller proves a complete initialized vector and host eligibility.
            #[inline(always)]
            unsafe fn load<L: LaneOps<Elem = f32>>(pointer: *const Self) -> L {
                let mut values = [0.0; 16];
                for (index, value) in values.iter_mut().enumerate().take(L::WIDTH) {
                    // SAFETY: only this complete vector's initialized half values are read.
                    *value = Half::widen(unsafe { pointer.add(index).read_unaligned() });
                }

                // SAFETY: the local array covers every supported F32 register width.
                unsafe { L::load(values.as_ptr()) }
            }
        }
    };
}
half_storage!(F16);
half_storage!(Bf16);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::ops::logsumexp) struct Exp;

impl UnaryBody for Exp {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        exp_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        exp_f64(input)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::ops::logsumexp) struct FirstMax;

impl BinaryBody for FirstMax {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        L::select(left.cmpne(left).or(left.cmpge(right)), left, right)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, left: L, right: L) -> L {
        let ordered = WideLanes::select(WideLanes::cmpge(left, right), left, right);
        WideLanes::select(WideLanes::cmpeq(left, left), ordered, left)
    }
}

#[inline]
pub(in crate::ops::logsumexp) fn exponential<A: Float>(value: A) -> A {
    let mut output = [A::ZERO];
    let value = <A::Scalar as LaneOps>::run_unary(Exp, <A::Scalar as LaneOps>::splat(value));
    // SAFETY: the scalar register writes exactly one initialized local slot.
    unsafe { value.store(output.as_mut_ptr()) };
    output[0]
}

pub(in crate::ops::logsumexp) struct Source<'a, S> {
    pointer: *const u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    packed: bool,
    storage: PhantomData<S>,
}

// SAFETY: the immutable input lease lives until all ranked work has joined.
unsafe impl<S: Storage> Send for Source<'_, S> {}
// SAFETY: workers only read initialized input storage.
unsafe impl<S: Storage> Sync for Source<'_, S> {}

impl<'a, S: Storage> Source<'a, S> {
    pub(in crate::ops::logsumexp) fn new(
        pointer: *const u8,
        layout: &'a Layout,
        plan: &'a Reduction,
    ) -> Self {
        Self {
            pointer,
            layout,
            plan,
            packed: plan.packed_suffix(layout),
            storage: PhantomData,
        }
    }

    #[inline]
    pub(in crate::ops::logsumexp) const fn extent(&self) -> usize {
        self.plan.reduced_extent()
    }

    #[inline]
    pub(in crate::ops::logsumexp) const fn is_packed(&self) -> bool {
        self.packed
    }

    /// Start of packed row `row`, including the layout byte offset.
    #[inline]
    pub(in crate::ops::logsumexp) fn packed_row(&self, row: usize) -> *const S {
        let offset = self.layout.byte_offset() + row * self.plan.reduced_extent() * size_of::<S>();

        // SAFETY: the offset is the start of this packed row; callers dereference only in range.
        unsafe { self.pointer.add(offset).cast() }
    }

    #[inline(always)]
    pub(in crate::ops::logsumexp) fn read(&self, row: usize, step: usize) -> S::Acc {
        let offset = if self.packed {
            self.layout.byte_offset() + (row * self.plan.reduced_extent() + step) * size_of::<S>()
        } else {
            self.plan.element_offset(self.layout, (row, step))
        };

        // SAFETY: the row and step are within this realized, dtype-checked input.
        unsafe { self.pointer.add(offset).cast::<S>().read_unaligned() }.widen()
    }

    /// # Safety
    /// This complete vector lies within the row and the host supports `L`.
    #[inline(always)]
    pub(in crate::ops::logsumexp) unsafe fn load<L: LaneOps<Elem = S::Acc>>(
        &self,
        row: usize,
        step: usize,
    ) -> L {
        if self.packed {
            let offset = self.layout.byte_offset()
                + (row * self.plan.reduced_extent() + step) * size_of::<S>();
            // SAFETY: the caller proved this initialized vector in the packed row.
            return unsafe { S::load::<L>(self.pointer.add(offset).cast()) };
        }

        let mut values = [S::Acc::ZERO; 16];
        for (lane, value) in values.iter_mut().enumerate().take(L::WIDTH) {
            *value = self.read(row, step + lane);
        }
        // SAFETY: every gathered register lane is initialized.
        unsafe { L::load(values.as_ptr()) }
    }
}

pub(in crate::ops::logsumexp) struct Output<S> {
    pointer: *mut u8,
    base: usize,
    storage: PhantomData<S>,
}

// SAFETY: output leases live until the row team joins.
unsafe impl<S: Storage> Send for Output<S> {}
// SAFETY: each worker owns disjoint output elements.
unsafe impl<S: Storage> Sync for Output<S> {}

impl<S: Storage> Output<S> {
    #[inline]
    pub(in crate::ops::logsumexp) const fn new(pointer: *mut u8, base: usize) -> Self {
        Self {
            pointer,
            base,
            storage: PhantomData,
        }
    }

    /// Element `index` of this contiguous checkout.
    #[inline]
    pub(in crate::ops::logsumexp) fn element_ptr(&self, index: usize) -> *mut S {
        // SAFETY: `index` names an element of this exclusive checkout.
        unsafe { self.pointer.add(self.base + index * size_of::<S>()).cast() }
    }

    #[inline]
    pub(in crate::ops::logsumexp) fn store(&self, index: usize, value: S::Acc) {
        // SAFETY: inference/checkout allocated this exclusive, contiguous output element.
        unsafe {
            self.pointer
                .add(self.base + index * size_of::<S>())
                .cast::<S>()
                .write_unaligned(S::narrow(value))
        }
    }
}

pub(in crate::ops::logsumexp) fn run<S: Storage>(
    options: &ReduceOptions,
    call: &mut KernelCall<'_>,
    isa: Option<Isa>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let plan = Reduction::prepare(input.spec().shape(), options)?;
    let source = Source::<S>::new(input.as_ptr(), input.spec().layout, &plan);
    let base = call.outputs()[0].spec().layout.byte_offset();
    let output = Output::<S>::new(call.outputs()[0].as_mut_ptr(), base);

    for_output_rows(call, plan.output_count(), |row| {
        let stats = crate::ops::logsumexp::tree::max_sum(&source, row, isa);
        let value = if stats.max.is_finite() {
            stats.max + stats.sum.ln()
        } else {
            stats.max
        };
        output.store(row, value);
    })?;
    Ok(KernelOutcome::Ready)
}
