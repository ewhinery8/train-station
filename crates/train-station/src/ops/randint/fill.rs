//! Randint sample bodies: the scalar reference and AVX2 counter-block lanes.
//!
//! A lane draws word 0 of four samples at once. An accepted word becomes `low + word % width`;
//! a rejected word replays the scalar bounded retry for that sample, so every integer dtype
//! keeps the scalar stream. Endpoints are `i64`, and inference already proved each sample fits
//! the output dtype, so the lane stores that `i64` sample in the dtype's encoding.

use super::RandintAttributes;
use crate::TensorError;
use crate::dtype::NumericKind;
use crate::ops::shared::random::{bounded, word};
use crate::ops::uniform::kernels::lanes::{Lane, Partition};

#[cfg(target_arch = "x86_64")]
use crate::ops::shared::arch;
#[cfg(target_arch = "x86_64")]
use crate::ops::uniform::kernels::lanes::Stream;
#[cfg(target_arch = "x86_64")]
use crate::ops::uniform::kernels::{avx2, avx2::LANES};

/// Integer storage for one randint sample. `NATIVE_BLOCK` is the 8-byte encoding whose
/// in-range sample bits are already the lane register.
trait StoredInteger: Copy {
    #[cfg(target_arch = "x86_64")]
    const NATIVE_BLOCK: bool = false;

    /// # Safety
    /// `slot` is aligned for `Self` and exclusively writable. `value` fits `Self`.
    unsafe fn write_sample(slot: *mut Self, value: i64);
}

macro_rules! stored_integer {
    ($native:expr, $($ty:ty),*) => {$(
        impl StoredInteger for $ty {
            #[cfg(target_arch = "x86_64")]
            const NATIVE_BLOCK: bool = $native;

            #[inline]
            unsafe fn write_sample(slot: *mut Self, value: i64) {
                // SAFETY: the caller proved `slot` and that `value` fits this dtype.
                unsafe { slot.write(value as Self) };
            }
        }
    )*};
}

stored_integer!(false, i8, i16, i32, i128, u8, u16, u32, u128);

impl StoredInteger for f32 {
    #[inline]
    unsafe fn write_sample(slot: *mut Self, value: i64) {
        // SAFETY: the caller proved `slot`. The sample is an exact `f32` integer.
        unsafe { slot.write(value as Self) };
    }
}

impl StoredInteger for f64 {
    #[inline]
    unsafe fn write_sample(slot: *mut Self, value: i64) {
        // SAFETY: the caller proved `slot`. The sample is an exact `f64` integer.
        unsafe { slot.write(value as Self) };
    }
}

impl StoredInteger for crate::F16 {
    #[inline]
    unsafe fn write_sample(slot: *mut Self, value: i64) {
        // SAFETY: the caller proved `slot`. The sample is an exact binary16 integer.
        unsafe { slot.write(Self::from_f32(value as f32)) };
    }
}

impl StoredInteger for crate::Bf16 {
    #[inline]
    unsafe fn write_sample(slot: *mut Self, value: i64) {
        // SAFETY: the caller proved `slot`. The sample is an exact bfloat16 integer.
        unsafe { slot.write(Self::from_f32(value as f32)) };
    }
}

impl StoredInteger for i64 {
    #[cfg(target_arch = "x86_64")]
    const NATIVE_BLOCK: bool = true;

    #[inline]
    unsafe fn write_sample(slot: *mut Self, value: i64) {
        // SAFETY: the caller proved `slot`.
        unsafe { slot.write(value) };
    }
}

impl StoredInteger for u64 {
    #[cfg(target_arch = "x86_64")]
    const NATIVE_BLOCK: bool = true;

    #[inline]
    unsafe fn write_sample(slot: *mut Self, value: i64) {
        // SAFETY: the caller proved `slot`. Unsigned bounds make `value` non-negative.
        unsafe { slot.write(value as Self) };
    }
}

/// `low + offset` as the `i64` sample inference already bounded.
#[inline]
fn sample_bits(low: i64, offset: u64) -> i64 {
    (i128::from(low) + i128::from(offset)) as i64
}

/// Fills `partition` with samples in `[low, high)`.
///
/// # Safety
/// `partition` is an exclusive in-bounds packed partition of `attributes.kind`, and `lane`
/// was produced by [`Lane::from_isa`] or the unit tests.
pub(super) unsafe fn fill(
    attributes: &RandintAttributes,
    partition: Partition<u8>,
    lane: Lane,
) -> Result<(), TensorError> {
    // SAFETY: inference fixed the dtype and bounds; the caller owns the partition exclusively.
    unsafe {
        match attributes.kind {
            NumericKind::I8 => fill_typed::<i8>(attributes, partition.cast(), lane),
            NumericKind::I16 => fill_typed::<i16>(attributes, partition.cast(), lane),
            NumericKind::I32 => fill_typed::<i32>(attributes, partition.cast(), lane),
            NumericKind::I64 => fill_typed::<i64>(attributes, partition.cast(), lane),
            NumericKind::I128 => fill_typed::<i128>(attributes, partition.cast(), lane),
            NumericKind::Bool | NumericKind::U8 => {
                fill_typed::<u8>(attributes, partition.cast(), lane)
            }
            NumericKind::U16 => fill_typed::<u16>(attributes, partition.cast(), lane),
            NumericKind::U32 => fill_typed::<u32>(attributes, partition.cast(), lane),
            NumericKind::U64 => fill_typed::<u64>(attributes, partition.cast(), lane),
            NumericKind::U128 => fill_typed::<u128>(attributes, partition.cast(), lane),
            NumericKind::F32 => fill_typed::<f32>(attributes, partition.cast(), lane),
            NumericKind::F64 => fill_typed::<f64>(attributes, partition.cast(), lane),
            NumericKind::F16 => fill_typed::<crate::F16>(attributes, partition.cast(), lane),
            NumericKind::Bf16 => fill_typed::<crate::Bf16>(attributes, partition.cast(), lane),
            _ => unreachable!("validated randint output"),
        }
    }
}

/// # Safety
/// As [`fill`], with `T` storage for `attributes.kind`.
unsafe fn fill_typed<T: StoredInteger>(
    attributes: &RandintAttributes,
    partition: Partition<T>,
    lane: Lane,
) -> Result<(), TensorError> {
    let remaining = match lane {
        Lane::Scalar => partition,
        #[cfg(target_arch = "x86_64")]
        Lane::Avx2 => {
            // SAFETY: `Lane::Avx2` exists only after AVX2 detection; the partition is exclusive.
            let next = unsafe { avx2_blocks(attributes, partition) }?;
            partition.resume(next)
        }
    };

    // SAFETY: the remaining indices lie inside the exclusive partition.
    unsafe { scalar(attributes, remaining) }
}

/// # Safety
/// `partition` is an exclusive in-bounds packed partition of `T`.
unsafe fn scalar<T: StoredInteger>(
    attributes: &RandintAttributes,
    partition: Partition<T>,
) -> Result<(), TensorError> {
    for index in partition.start..partition.end {
        let offset = bounded(attributes.width, |retry| {
            word(attributes.generator, index, retry)
        })?;

        // SAFETY: the partition is exclusive; the bounded offset fits the checked dtype.
        unsafe {
            T::write_sample(
                partition.elements.add(index),
                sample_bits(attributes.range.low, offset),
            );
        }
    }

    Ok(())
}

/// `value % divisor` from a precomputed `reciprocal = u64::MAX / divisor`, for a divisor that
/// is not a power of two.
///
/// `floor(2^64 / divisor) == reciprocal` there, so the high product undershoots the quotient
/// by at most one and one conditional subtraction restores the exact remainder.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
pub(super) fn remainder(value: u64, divisor: u64, reciprocal: u64) -> u64 {
    let quotient = ((u128::from(value) * u128::from(reciprocal)) >> 64) as u64;
    let remainder = value - quotient * divisor;

    if remainder >= divisor {
        remainder - divisor
    } else {
        remainder
    }
}

/// Writes whole blocks of four samples and returns the first index left to the scalar body.
///
/// # Safety
/// AVX2 is present and `partition` is an exclusive in-bounds packed partition of `T`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_blocks<T: StoredInteger>(
    attributes: &RandintAttributes,
    partition: Partition<T>,
) -> Result<usize, TensorError> {
    let mixer = avx2::mixer();
    let mut origins = avx2::origins(Stream::new(attributes.generator), partition.start);
    let low = arch::_mm256_set1_epi64x(attributes.range.low);
    let width = attributes.width;

    // A power-of-two width rejects nothing and reduces to a mask.
    let mask = arch::_mm256_set1_epi64x(width.wrapping_sub(1) as i64);
    let threshold = width.wrapping_neg() % width;
    let reciprocal = u64::MAX / width;

    let mut index = partition.start;
    while index + LANES <= partition.end {
        let block = avx2::finalize(origins, mixer);
        if width.is_power_of_two() {
            let values = arch::_mm256_add_epi64(arch::_mm256_and_si256(block, mask), low);
            // SAFETY: four exclusive slots start at `index`.
            unsafe { store_block(partition.elements, index, values) };
        } else {
            let mut words = [0u64; LANES];
            // SAFETY: `words` holds four u64 values.
            unsafe { arch::_mm256_storeu_si256(words.as_mut_ptr().cast(), block) };

            for (offset, &first) in words.iter().enumerate() {
                let sample = index + offset;
                let draw = if first >= threshold {
                    remainder(first, width, reciprocal)
                } else {
                    bounded(width, |retry| word(attributes.generator, sample, retry))?
                };

                // SAFETY: `sample` lies in the exclusive partition; the draw fits `T`.
                unsafe {
                    T::write_sample(
                        partition.elements.add(sample),
                        sample_bits(attributes.range.low, draw),
                    );
                }
            }
        }

        origins = avx2::next_block(origins);
        index += LANES;
    }

    Ok(index)
}

/// Stores four `i64` samples. Eight-byte dtypes take the register bits; every other width
/// extracts them and narrows.
///
/// # Safety
/// AVX2 is present. `elements.add(index)` begins four exclusive in-bounds slots of `T`, and
/// each lane of `values` is a sample that fits `T`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store_block<T: StoredInteger>(elements: *mut T, index: usize, values: arch::__m256i) {
    if T::NATIVE_BLOCK {
        // Eight-byte storage uses the same bits as the `i64` sample. Unsigned values are
        // non-negative, so that bit pattern is the `u64` encoding.
        // SAFETY: four exclusive 8-byte slots start at `index`.
        unsafe { arch::_mm256_storeu_si256(elements.add(index).cast(), values) };
        return;
    }

    let mut words = [0i64; LANES];
    // SAFETY: `words` holds four i64 samples.
    unsafe { arch::_mm256_storeu_si256(words.as_mut_ptr().cast(), values) };

    for (offset, &value) in words.iter().enumerate() {
        // SAFETY: the slot is inside the four-element block the caller proved.
        unsafe { T::write_sample(elements.add(index + offset), value) };
    }
}
