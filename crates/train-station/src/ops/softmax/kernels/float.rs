//! Accumulation and storage boundaries shared by the F64 and half softmax dtype cells.

use std::ops::{Div, Mul, Sub};

use crate::dtype::{Bf16, Element, F16};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::lanes::{Lanes, WideLanes};

pub(crate) trait RowFloat:
    LaneElement
    + CanonicalFloat
    + PartialOrd
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    const LANES: usize;
    const BLOCK: usize;
    const NEG_INFINITY: Self;
    const NAN: Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn ln(self) -> Self;

    #[inline(always)]
    fn exp(self) -> Self {
        let mut output = Self::ZERO;

        // SAFETY: the scalar register needs no ISA extension and output is one exclusive slot.
        unsafe {
            Self::Scalar::run_unary(Exponential, Self::Scalar::splat(self)).store(&mut output)
        };

        output
    }
}

macro_rules! row_float {
    ($float:ty, $lanes:expr, $block:expr) => {
        impl RowFloat for $float {
            const LANES: usize = $lanes;
            const BLOCK: usize = $block;
            const NEG_INFINITY: Self = Self::NEG_INFINITY;
            const NAN: Self = Self::NAN;
            #[inline(always)]
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            #[inline(always)]
            fn ln(self) -> Self {
                self.ln()
            }
        }
    };
}
row_float!(
    f32,
    crate::ops::shared::canonical::LANES,
    crate::ops::shared::canonical::BLOCK
);
row_float!(
    f64,
    crate::ops::shared::canonical::LANES_F64,
    crate::ops::shared::canonical::BLOCK_F64
);

pub(crate) trait RowStorage: Element {
    type Float: RowFloat;
    /// Whether a slot holds a `Float` exactly, so a row can keep its `exp(x - max)` terms
    /// in the output and divide them in place. Half storage rounds, so it cannot.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    const KEEPS: bool = false;
    fn widen(self) -> Self::Float;
    fn narrow(value: Self::Float) -> Self;

    /// # Safety
    /// The pointer covers `L::WIDTH` initialized storage elements and the host supports `L`.
    #[inline(always)]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn load<L: LaneOps<Elem = Self::Float>>(pointer: *const Self) -> L {
        let mut values = [Self::Float::ZERO; 16];
        for (index, value) in values.iter_mut().enumerate().take(L::WIDTH) {
            // SAFETY: the caller proves the full storage span.
            *value = unsafe { pointer.add(index).read_unaligned() }.widen();
        }

        // SAFETY: the array covers every supported register width.
        unsafe { L::load(values.as_ptr()) }
    }

    /// # Safety
    /// The pointer covers `L::WIDTH` exclusive storage slots and the host supports `L`.
    #[inline(always)]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn store<L: LaneOps<Elem = Self::Float>>(pointer: *mut Self, values: L) {
        let mut expanded = [Self::Float::ZERO; 16];
        // SAFETY: the array covers every supported register width.
        unsafe { values.store(expanded.as_mut_ptr()) };

        for (index, value) in expanded.iter().enumerate().take(L::WIDTH) {
            // SAFETY: the caller proves exclusive storage slots; this is the only half rounding.
            unsafe { pointer.add(index).write_unaligned(Self::narrow(*value)) };
        }
    }
}

impl RowStorage for f32 {
    type Float = f32;
    #[inline(always)]
    fn widen(self) -> f32 {
        self
    }
    #[inline(always)]
    fn narrow(value: f32) -> Self {
        value
    }

    /// # Safety
    /// The pointer covers `L::WIDTH` initialized F32s and the host supports `L`.
    #[inline(always)]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn load<L: LaneOps<Elem = f32>>(pointer: *const Self) -> L {
        // SAFETY: the caller proves the span and ISA.
        unsafe { L::load(pointer) }
    }

    /// # Safety
    /// The pointer covers `L::WIDTH` exclusive F32 slots and the host supports `L`.
    #[inline(always)]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn store<L: LaneOps<Elem = f32>>(pointer: *mut Self, values: L) {
        // SAFETY: the caller proves the span and ISA.
        unsafe { values.store(pointer) }
    }
}

impl RowStorage for f64 {
    type Float = f64;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    const KEEPS: bool = true;
    #[inline(always)]
    fn widen(self) -> f64 {
        self
    }
    #[inline(always)]
    fn narrow(value: f64) -> Self {
        value
    }

    /// # Safety
    /// The pointer covers `L::WIDTH` initialized F64s and the host supports `L`.
    #[inline(always)]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn load<L: LaneOps<Elem = f64>>(pointer: *const Self) -> L {
        // SAFETY: the caller proves the span and ISA.
        unsafe { L::load(pointer) }
    }

    /// # Safety
    /// The pointer covers `L::WIDTH` exclusive F64 slots and the host supports `L`.
    #[inline(always)]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn store<L: LaneOps<Elem = f64>>(pointer: *mut Self, values: L) {
        // SAFETY: the caller proves the span and ISA.
        unsafe { values.store(pointer) }
    }
}

macro_rules! half_storage {
    ($storage:ty) => {
        impl RowStorage for $storage {
            type Float = f32;
            #[inline(always)]
            fn widen(self) -> f32 {
                self.to_f32()
            }
            #[inline(always)]
            fn narrow(value: f32) -> Self {
                Self::from_f32(value)
            }
        }
    };
}
half_storage!(F16);
half_storage!(Bf16);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(in crate::ops::softmax) struct Exponential;

impl UnaryBody for Exponential {
    const F64: bool = true;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::exp::exp_lanes(input)
    }
    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::exp_f64::exp_f64(input)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(in crate::ops::softmax) struct FirstMaximum;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl BinaryBody for FirstMaximum {
    const F64: bool = true;
    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        <L as Lanes>::select(
            <L as Lanes>::cmpne(left, left).or(<L as Lanes>::cmpge(left, right)),
            left,
            right,
        )
    }
    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, left: L, right: L) -> L {
        let ordered = <L as WideLanes>::select(<L as WideLanes>::cmpge(left, right), left, right);
        <L as LaneOps>::select(<L as LaneOps>::cmpne(left, left), left, ordered)
    }
}

#[inline(always)]
pub(in crate::ops::softmax) fn first_maximum<F: RowFloat>(left: F, right: F) -> F {
    if left.is_nan() || (left >= right && !right.is_nan()) {
        left
    } else {
        right
    }
}

#[inline(always)]
pub(in crate::ops::softmax) fn read<S: RowStorage>(pointer: *const u8, offset: usize) -> S::Float {
    // SAFETY: row binding visits only initialized elements in the realized input layout.
    unsafe { pointer.add(offset).cast::<S>().read_unaligned() }.widen()
}

#[inline(always)]
pub(in crate::ops::softmax) fn write<S: RowStorage>(
    pointer: *mut u8,
    offset: usize,
    value: S::Float,
) {
    // SAFETY: row binding visits exclusive slots in the fresh output layout.
    unsafe {
        pointer
            .add(offset)
            .cast::<S>()
            .write_unaligned(S::narrow(value))
    };
}
