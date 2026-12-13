//! The typed F32 normalizer with its exponentials evaluated in vector lanes.

use super::typed::Normalizer;
use super::typed_float::Storage;
use super::typed_row::Row;
use crate::ops::shared::simd::Isa;

/// The normalizer of one packed F32 row whose maximum is finite, or `None` for any other row.
/// Each block's exponentials run in vector lanes of the shared exponential, which gives the
/// scalar bits; the maxima, the sums and the block combination are the scalar ones.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn vector_normalizer<S: Storage>(
    isa: Option<Isa>,
    row: Row<S>,
    count: usize,
) -> Option<Normalizer<S::Float>> {
    use std::mem::MaybeUninit;

    use super::typed::maximum;
    use super::typed_float::{Float, sum};
    use crate::ops::cross_entropy::backward::direct_rows::exponentials;
    use crate::ops::shared::canonical::reduce_blocks;

    let (isa, source) = isa.zip(row.packed().filter(|_| size_of::<S>() == 4))?;
    let source = source.cast::<f32>();
    let total = reduce_blocks((0, count.div_ceil(f32::BLOCK)), |block| {
        let start = block * f32::BLOCK;
        let length = (count - start).min(f32::BLOCK);
        // SAFETY: the packed row holds `count` initialized F32 logits.
        let load = |index: usize| unsafe { source.add(start + index).read_unaligned() };
        let maximum = maximum(length, load);
        if !maximum.is_finite() {
            return Normalizer {
                maximum,
                denominator: 0.0,
            };
        }

        let mut staged = [MaybeUninit::<f32>::uninit(); f32::BLOCK];
        let pointers = (source.wrapping_add(start), staged.as_mut_ptr().cast());
        // SAFETY: the block lies in the packed row, the staging block holds its `length`
        // slots, and the runtime's features include `isa`.
        unsafe { exponentials(isa, (pointers, length, (maximum, 0.0))) };
        Normalizer {
            maximum,
            // SAFETY: the exponential pass initialized the first `length` staged values.
            denominator: sum(length, |index| unsafe { staged[index].assume_init() }),
        }
    });

    // A NaN or infinite logit keeps the scalar row, which carries its payload.
    total.maximum.is_finite().then(|| Normalizer {
        maximum: S::Float::from_f64(f64::from(total.maximum)),
        denominator: S::Float::from_f64(f64::from(total.denominator)),
    })
}

/// No vector exponential on this architecture: every row keeps the scalar normalizer.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub(super) fn vector_normalizer<S: Storage>(
    _: Option<Isa>,
    _: Row<S>,
    _: usize,
) -> Option<Normalizer<S::Float>> {
    None
}
