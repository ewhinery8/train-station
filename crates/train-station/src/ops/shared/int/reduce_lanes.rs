//! Widened modular reduction arithmetic, instantiated at the baseline and AVX2 targets.

use super::engine::IntElement;
use super::reduce::{combine, identity};
pub(in crate::ops::shared) trait Source:
    Copy + Send + Sync + 'static
{
    type Acc: Accumulator;
    fn widen(self) -> Self::Acc;
}

pub(in crate::ops::shared) trait Accumulator: IntElement {
    fn to_f64(self) -> f64;
}

macro_rules! accumulator {
    ($($ty:ty),*) => {$(
        impl Accumulator for $ty {
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}
accumulator!(i64, u64, i128, u128);
macro_rules! sources {
    ($($source:ty => $acc:ty),*) => {$(
        impl Source for $source {
            type Acc = $acc;
            #[inline(always)]
            fn widen(self) -> Self::Acc {
                self as $acc
            }
        }
    )*};
}
sources!(
    i8 => i64, i16 => i64, i32 => i64, i64 => i64, i128 => i128,
    u8 => u64, u16 => u64, u32 => u64, u64 => u64, u128 => u128
);

/// # Safety
/// The pointer addresses every initialized source element of range.
#[inline(always)]
pub(in crate::ops::shared) unsafe fn packed_part<S: Source, const MODE: u8>(
    pointer: *const S,
    range: (usize, usize),
) -> S::Acc {
    let (start, end) = range;
    let mut total = identity::<S::Acc, MODE>();
    let mut lanes = [total; 4];
    let mut position = start;

    while position + 4 <= end {
        for (lane, accumulator) in lanes.iter_mut().enumerate() {
            // SAFETY: position + lane is inside the initialized packed range.
            let value = unsafe { pointer.add(position + lane).read_unaligned() }.widen();
            *accumulator = combine::<S::Acc, MODE>(*accumulator, value);
        }
        position += 4;
    }

    total = lanes.into_iter().fold(total, combine::<S::Acc, MODE>);
    for index in position..end {
        // SAFETY: the scalar tail stays inside the same range.
        total = combine::<S::Acc, MODE>(
            total,
            unsafe { pointer.add(index).read_unaligned() }.widen(),
        );
    }
    total
}

/// The whole packed loop compiles with AVX2. Configuration admission supplies the ISA guard.
/// # Safety
/// As packed_part, on a host with AVX2; only widening sums of <=64-bit sources select it.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(in crate::ops::shared) unsafe fn vector_part<S: Source, const MODE: u8>(
    pointer: *const S,
    range: (usize, usize),
) -> S::Acc {
    // SAFETY: forwarded from the caller.
    unsafe { packed_part::<S, MODE>(pointer, range) }
}

/// The named AVX2 kernel is ineligible on other architectures.
/// # Safety
/// As packed_part.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub(in crate::ops::shared) unsafe fn vector_part<S: Source, const MODE: u8>(
    pointer: *const S,
    range: (usize, usize),
) -> S::Acc {
    // SAFETY: forwarded from the caller.
    unsafe { packed_part::<S, MODE>(pointer, range) }
}
