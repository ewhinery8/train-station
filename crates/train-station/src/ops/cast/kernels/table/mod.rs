//! Block conversions for every ordered pair of built-in kinds and every [`CastMode`].
//!
//! One generic loop per pair and mode (`block`) converts a run of packed elements and
//! ORs a branch-free "flagged" bit; only a flagged block is rescanned (`locate`) for its first
//! offender. Each body is plain Rust at the crate's baseline target: nothing here names an ISA.
//! Rust's `as` is the machine rule for wrapping, saturating and round-to-nearest-even
//! conversions; the range tests that `as` cannot express use exact powers of two, never
//! `MAX as float` (which rounds up to 2^N and would accept 2^N).

use crate::dtype::{Bf16, C64, C128, F16, NumericKind};
use crate::ops::cast::mode::{CastMode, CastPlan};

/// `block`: converts `count` elements from `source` to `destination`; true if any was flagged.
///
/// # Safety
/// `source` addresses `count` initialized source elements and `destination` `count`
/// exclusive destination slots; neither needs alignment.
pub(in crate::ops::cast) type Block = unsafe fn(*const u8, *mut u8, usize) -> bool;

/// `locate`: the index of the first flagged element of `count`, or `count` if none.
///
/// # Safety
/// `source` addresses `count` initialized source elements.
pub(in crate::ops::cast) type Locate = unsafe fn(*const u8, usize) -> usize;

/// The two bodies of one conversion. `locate` is `None` when the mode cannot flag a value.
#[derive(Clone, Copy)]
pub(in crate::ops::cast) struct Entry {
    pub block: Block,
    pub locate: Option<Locate>,
}

const EXACT: u8 = CastMode::Exact as u8;
const TRUNCATE: u8 = CastMode::Truncate as u8;
const SATURATE: u8 = CastMode::Saturate as u8;

/// The Bool destination: one byte, 0 or 1. Only ever stored through a pointer.
#[derive(Clone, Copy)]
struct Truth(#[allow(dead_code)] u8);

/// One value's conversion to `Target`: the result and whether the mode rejects the value.
/// A rejected value still produces some result; the output of a failing call is never published.
trait Convert<Target>: Copy {
    /// Whether the mode (indexed by `CastMode` ordinal) can reject any value.
    const FALLIBLE: [bool; 3];
    fn convert<const MODE: u8>(self) -> (Target, bool);
}

mod complex;
mod half;

trait Integer: Copy + PartialEq {
    const BITS: u32;
    const SIGNED: bool;
    fn negative(self) -> bool;
}

macro_rules! integers {
    (signed: $($type:ty),*) => {$(
        impl Integer for $type {
            const BITS: u32 = <$type>::BITS;
            const SIGNED: bool = true;
            #[inline(always)]
            fn negative(self) -> bool {
                self < 0
            }
        }
    )*};
    (unsigned: $($type:ty),*) => {$(
        impl Integer for $type {
            const BITS: u32 = <$type>::BITS;
            const SIGNED: bool = false;
            #[inline(always)]
            fn negative(self) -> bool {
                false
            }
        }
    )*};
}

integers!(signed: i8, i16, i32, i64, i128);
integers!(unsigned: u8, u16, u32, u64, u128);

/// Whether every value of the source integer type is representable in the target type.
const fn total(source: (u32, bool), target: (u32, bool)) -> bool {
    let ((source_bits, source_signed), (target_bits, target_signed)) = (source, target);
    if source_signed == target_signed {
        target_bits >= source_bits
    } else {
        !source_signed && target_bits > source_bits
    }
}

macro_rules! integer_to_integer {
    ($($source:ty),*) => {$(
        integer_to_integer!(@from $source => u8, i8, u16, i16, u32, i32, u64, i64, u128, i128);
    )*};
    (@from $source:ty => $($target:ty),*) => {$(
        impl Convert<$target> for $source {
            const FALLIBLE: [bool; 3] = [
                !total(
                    (<$source as Integer>::BITS, <$source as Integer>::SIGNED),
                    (<$target as Integer>::BITS, <$target as Integer>::SIGNED),
                ),
                false,
                false,
            ];
            #[inline(always)]
            #[allow(clippy::unnecessary_cast)]
            fn convert<const MODE: u8>(self) -> ($target, bool) {
                let wrapped = self as $target;
                if !<$source as Convert<$target>>::FALLIBLE[0] || MODE == TRUNCATE {
                    return (wrapped, false);
                }

                let exact = wrapped as $source == self && self.negative() == wrapped.negative();

                if MODE == EXACT {
                    (wrapped, !exact)
                } else if exact {
                    (wrapped, false)
                } else if self.negative() {
                    (<$target>::MIN, false)
                } else {
                    (<$target>::MAX, false)
                }
            }
        }
    )*};
}

integer_to_integer!(u8, i8, u16, i16, u32, i32, u64, i64, u128, i128);

macro_rules! integer_to_float {
    ($($source:ty),*) => {$(
        integer_to_float!(@from $source => f32, f64);
    )*};
    (@from $source:ty => $($target:ty),*) => {$(
        impl Convert<$target> for $source {
            const FALLIBLE: [bool; 3] = [false; 3];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($target, bool) {
                (self as $target, false)
            }
        }
    )*};
}

integer_to_float!(u8, i8, u16, i16, u32, i32, u64, i64, u128, i128);

macro_rules! to_truth {
    (integers: $($source:ty),*) => {$(
        impl Convert<Truth> for $source {
            const FALLIBLE: [bool; 3] = [true, false, false];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> (Truth, bool) {
                let truth = Truth(u8::from(self != 0));
                (truth, MODE == EXACT && !(self == 0 || self == 1))
            }
        }
    )*};
    (floats: $($source:ty),*) => {$(
        impl Convert<Truth> for $source {
            const FALLIBLE: [bool; 3] = [true, false, false];
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> (Truth, bool) {
                let truth = Truth(u8::from(self != 0.0));
                (truth, MODE == EXACT && !(self == 0.0 || self == 1.0))
            }
        }
    )*};
}

to_truth!(integers: u8, i8, u16, i16, u32, i32, u64, i64, u128, i128);
to_truth!(floats: f32, f64);

/// 2^`exponent` in `f32`; infinity from 2^128 (every finite `f32` is below it).
const fn pow2_f32(exponent: u32) -> f32 {
    if exponent > 127 {
        f32::INFINITY
    } else {
        f32::from_bits((127 + exponent) << 23)
    }
}

/// 2^`exponent` in `f64` (`exponent` at most 1023).
const fn pow2_f64(exponent: u32) -> f64 {
    f64::from_bits((1023 + exponent as u64) << 52)
}

macro_rules! float_to_integer {
    ($float:ty, mantissa: $mantissa:literal, $pow2:ident; $($target:ty),*) => {$(
        impl Convert<$target> for $float {
            const FALLIBLE: [bool; 3] = [true, true, false];
            /// `self as $target` truncates toward zero and clamps (NaN is 0), which is the
            /// answer for every in-range value; the bounds below say whether it is in range.
            #[inline(always)]
            fn convert<const MODE: u8>(self) -> ($target, bool) {
                let value = self as $target;
                if MODE == SATURATE {
                    return (value, false);
                }

                const SIGNED: bool = <$target as Integer>::SIGNED;
                const MAGNITUDE_BITS: u32 = <$target as Integer>::BITS - SIGNED as u32;
                // trunc(self) < 2^MAGNITUDE_BITS  <=>  self < 2^MAGNITUDE_BITS.
                const HIGH: $float = $pow2(MAGNITUDE_BITS);
                // trunc(self) >= lowest  <=>  self > lowest - 1 when a fraction exists below
                // lowest (lowest - 1 is then exact), else self >= lowest.
                const OPEN_BELOW: bool = !SIGNED || MAGNITUDE_BITS < $mantissa;
                const LOW: $float = if !SIGNED {
                    -1.0
                } else if OPEN_BELOW {
                    -$pow2(MAGNITUDE_BITS) - 1.0
                } else {
                    -$pow2(MAGNITUDE_BITS)
                };

                let above_low = if OPEN_BELOW { self > LOW } else { self >= LOW };
                let in_range = (self < HIGH) & above_low;

                if MODE == EXACT {
                    // In range, `value` is trunc(self): exact when it converts back unchanged.
                    (value, !(in_range & (value as $float == self)))
                } else {
                    (value, !in_range)
                }
            }
        }
    )*};
}

float_to_integer!(f32, mantissa: 23, pow2_f32; u8, i8, u16, i16, u32, i32, u64, i64, u128, i128);
float_to_integer!(f64, mantissa: 52, pow2_f64; u8, i8, u16, i16, u32, i32, u64, i64, u128, i128);

impl<Source: Convert<Target>, Target: Copy> Pair<Source, Target> {
    /// [`Block`] for mode `MODE`.
    ///
    /// # Safety
    /// As [`Block`].
    unsafe fn block<const MODE: u8>(source: *const u8, destination: *mut u8, count: usize) -> bool {
        let (source, destination) = (source.cast::<Source>(), destination.cast::<Target>());
        let mut flagged = false;
        for index in 0..count {
            // SAFETY: the caller addresses `count` source elements and destination slots.
            let (value, flag) = unsafe { source.add(index).read_unaligned() }.convert::<MODE>();
            // SAFETY: as above.
            unsafe { destination.add(index).write_unaligned(value) };
            flagged |= flag;
        }

        flagged
    }

    /// [`Locate`] for mode `MODE`.
    ///
    /// # Safety
    /// As [`Locate`].
    unsafe fn locate<const MODE: u8>(source: *const u8, count: usize) -> usize {
        let source = source.cast::<Source>();
        for index in 0..count {
            // SAFETY: the caller addresses `count` source elements.
            if unsafe { source.add(index).read_unaligned() }
                .convert::<MODE>()
                .1
            {
                return index;
            }
        }

        count
    }
}

/// The source and target element types of one conversion; carries the generic bodies.
struct Pair<Source, Target>(std::marker::PhantomData<(Source, Target)>);

impl Entry {
    const fn of<Source: Convert<Target>, Target: Copy, const MODE: u8>() -> Self {
        Self {
            block: Pair::<Source, Target>::block::<MODE>,
            locate: if <Source as Convert<Target>>::FALLIBLE[MODE as usize] {
                Some(Pair::<Source, Target>::locate::<MODE>)
            } else {
                None
            },
        }
    }
}

macro_rules! cell {
    ($mode:literal, $source:ty, -) => {
        None
    };
    ($mode:literal, $source:ty, $target:ty) => {
        Some(Entry::of::<$source, $target, $mode>())
    };
}

macro_rules! row {
    ($mode:literal, $source:ty; $($target:tt),*) => {
        [$(cell!($mode, $source, $target)),*]
    };
}

/// Rows by source kind and columns by target kind, both in [`NumericKind`] order
/// (Bool, I8, U8, I16, U16, I32, U32, I64, U64, I128, U128, F32, F64, F16, Bf16, C64, C128). Bool
/// reads as `u8` and writes [`Truth`]. F32 and F64 convert into each other through their own
/// operations.
macro_rules! matrix {
    ($mode:literal) => {[
        row!($mode, u8; -, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, i8; Truth, -, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, u8; Truth, i8, -, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, i16; Truth, i8, u8, -, u16, i32, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, u16; Truth, i8, u8, i16, -, i32, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, i32; Truth, i8, u8, i16, u16, -, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, u32; Truth, i8, u8, i16, u16, i32, -, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, i64; Truth, i8, u8, i16, u16, i32, u32, -, u64, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, u64; Truth, i8, u8, i16, u16, i32, u32, i64, -, i128, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, i128; Truth, i8, u8, i16, u16, i32, u32, i64, u64, -, u128, f32, f64, F16, Bf16, C64, C128),
        row!($mode, u128; Truth, i8, u8, i16, u16, i32, u32, i64, u64, i128, -, f32, f64, F16, Bf16, C64, C128),
        row!($mode, f32; Truth, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, -, -, F16, Bf16, C64, C128),
        row!($mode, f64; Truth, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, -, -, F16, Bf16, C64, C128),
        row!($mode, F16; Truth, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, -, Bf16, C64, C128),
        row!($mode, Bf16; Truth, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, F16, -, C64, C128),
        row!($mode, C64; Truth, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, -, C128),
        row!($mode, C128; Truth, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64, F16, Bf16, C64, -),
    ]};
}

type Matrix = [[Option<Entry>; 17]; 17];

static TABLE: [Matrix; 3] = [matrix!(0), matrix!(1), matrix!(2)];

/// The bodies converting `source` as `plan` says; `None` for equal kinds and the F32/F64 pair.
#[inline]
pub(in crate::ops::cast) fn entry(source: NumericKind, plan: CastPlan) -> Option<&'static Entry> {
    TABLE[plan.mode as usize][source as usize][plan.target as usize].as_ref()
}
