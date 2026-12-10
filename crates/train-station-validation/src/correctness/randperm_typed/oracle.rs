//! Exact `randperm` oracle written from the documented stream definition, not from the library.
//! Refusal order: a count above `i64::MAX` is Shape (first), then an output the layout cannot
//! address is Layout (an I64 element is eight bytes, so counts from `2^61`), then a counter range
//! that does not leave the next coordinate representable is Shape: the shuffle reserves
//! `n - 1` samples, so `counter + (n - 1) > u64::MAX` is refused and `n = 0` and `n = 1` reserve
//! none. The output starts as `0..n`; decision `d` of `0..n - 1` has `last = n - 1 - d`, draws
//! `other` in `[0, last + 1)` from the words `mix(mix(seed) + (counter + d) * GOLDEN +
//! retry * SUBSTREAM)` for `retry = 0, 1, ...` (the first word at or above
//! `threshold = 2^64 mod bound` is reduced by `%`, at most 128 retries) and swaps positions
//! `last` and `other`. A decision that rejects all 128 words is an `Execution` failure with
//! nothing published. The words are integers, so exact bytes do not depend on the target or the
//! math library. I32 output also checks `count - 1 <= i32::MAX` before layout and encodes
//! the same permutation in four-byte elements.
use train_station::ErrorKind;

use crate::contract::RangeKind;
use crate::correctness::arange_typed::Expected;
use crate::{ValidationError, ValidationErrorKind};

/// Largest element count the oracle materializes; larger counts are judged only when they are
/// refused before any value exists.
pub(super) const MAXIMUM_COUNT: u64 = 1 << 20;

/// Counts from here up cannot be addressed: `count * 8` bytes overflow the 64-bit byte span.
pub(super) const LAYOUT_LIMIT: u64 = 1 << 61;

/// Retries allowed per decision.
pub(super) const RETRIES: u64 = 128;

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const SUBSTREAM: u64 = 0xd134_2543_de82_ef95;

/// SplitMix64's finalizer.
fn mix(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

/// The stream word of substream `retry` of coordinate `draw` of `seed`.
pub(super) fn stream_word(seed: u64, draw: u64, retry: u64) -> u64 {
    mix(mix(seed)
        .wrapping_add(draw.wrapping_mul(GOLDEN))
        .wrapping_add(retry.wrapping_mul(SUBSTREAM)))
}

/// The first word at or above the rejection threshold, reduced to `[0, bound)`; `None` when all
/// 128 retries are rejected. `bound` is at least one.
pub(super) fn bounded(bound: u64, word: impl Fn(u64) -> u64) -> Option<u64> {
    let threshold = bound.wrapping_neg() % bound;

    (0..RETRIES)
        .map(word)
        .find(|&candidate| candidate >= threshold)
        .map(|candidate| candidate % bound)
}

/// The permutation of `0..count` for the key; `None` when a decision exhausts its retry budget.
pub(super) fn permutation((seed, counter): (u64, u64), count: u64) -> Option<Vec<i64>> {
    let mut output: Vec<i64> = (0..count as i64).collect();

    for decision in 0..count.saturating_sub(1) {
        let last = count - 1 - decision;
        let other = bounded(last + 1, |retry| {
            stream_word(seed, counter + decision, retry)
        })?;
        output.swap(last as usize, other as usize);
    }

    Some(output)
}

fn index_limit(kind: RangeKind) -> u64 {
    match kind {
        RangeKind::I8 => i8::MAX as u64,
        RangeKind::U8 => u8::MAX as u64,
        RangeKind::I16 => i16::MAX as u64,
        RangeKind::I32 => i32::MAX as u64,
        RangeKind::F16 => 1 << 11,
        RangeKind::Bf16 => 1 << 8,
        RangeKind::F32 => 1 << 24,
        RangeKind::F64 => 1 << 53,
        RangeKind::I64 => i64::MAX as u64,
        _ => 0,
    }
}

/// What `randperm(count, (seed, counter))` must produce.
pub(super) fn expected_with(
    (seed, counter): (u64, u64),
    count: u64,
    kind: RangeKind,
) -> Result<Expected, ValidationError> {
    if count > i64::MAX as u64 {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    if count.saturating_sub(1) > index_limit(kind) {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    let width = kind.dtype().element_stride();
    if count.checked_mul(width as u64).is_none() {
        return Ok(Expected::Error(ErrorKind::Layout));
    }

    if counter.checked_add(count.saturating_sub(1)).is_none() {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    if count > MAXIMUM_COUNT {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "randperm count is above the oracle's materialization bound",
        ));
    }

    let Some(values) = permutation((seed, counter), count) else {
        return Ok(Expected::Error(ErrorKind::Execution));
    };

    Ok(Expected::Values {
        count: count as usize,
        bytes: values
            .iter()
            .flat_map(|value| {
                crate::correctness::randint_typed::dtypes::encode_sample(*value, kind)
            })
            .collect(),
    })
}
