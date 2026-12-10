//! Exact `randint` oracle written from the documented stream definition, not from the library.
//! Refusal order: `low >= high` is Shape (first, even for an empty output), then an output the
//! layout cannot address is Layout (an I64 element is eight bytes, so counts from `2^61`), then a
//! counter range that does not leave the next coordinate representable
//! (`counter + count > u64::MAX`) is Shape. Sample `i` of key `(seed, counter)` of the range
//! `[low, high)` draws the words `mix(mix(seed) + (counter + i) * GOLDEN + retry * SUBSTREAM)` for
//! `retry = 0, 1, ...`, accepts the first word at or above `threshold = 2^64 mod width` (the
//! incomplete residue block is rejected, so every offset has the same number of representatives)
//! and publishes `low + word % width` computed in `i128`, where `width = high - low` is at most
//! `2^64 - 1`. Typed output checks both inclusive endpoints before layout, uses the requested
//! element width for its byte limit and encodes the exact sample in that width.
//! At most 128 retries are made per sample; a sample that rejects all of them is an
//! `Execution` failure with nothing published. The words are integers, so exact bytes do not
//! depend on the target or the math library.
use train_station::ErrorKind;

use crate::correctness::arange_typed::Expected;
use crate::correctness::randint_typed::dtypes::{SampleDtype, encode_sample};
use crate::{ValidationError, ValidationErrorKind};

/// Largest element count the oracle materializes; larger counts are judged only when they are
/// refused before any value exists.
pub(super) const MAXIMUM_COUNT: u64 = 1 << 20;

/// Counts from here up cannot be addressed: `count * 8` bytes overflow the 64-bit byte span.
pub(super) const LAYOUT_LIMIT: u64 = 1 << 61;

/// Retries allowed per sample.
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

/// The first word at or above the rejection threshold, reduced to `[0, width)`; `None` when all
/// 128 retries are rejected. `width` is at least one.
pub(super) fn bounded(width: u64, word: impl Fn(u64) -> u64) -> Option<u64> {
    let threshold = ((1u128 << 64) % u128::from(width)) as u64;

    (0..RETRIES)
        .map(word)
        .find(|&candidate| candidate >= threshold)
        .map(|candidate| candidate % width)
}

/// The published I64 of one sample of the range; `None` when the retry budget is exhausted.
pub(super) fn sample((low, high): (i64, i64), seed: u64, draw: u64) -> Option<i64> {
    let width = (i128::from(high) - i128::from(low)) as u64;
    let offset = bounded(width, |retry| stream_word(seed, draw, retry))?;

    Some((i128::from(low) + i128::from(offset)) as i64)
}

/// What `randint(&[count], (seed, counter), [low, high))` must produce for the given range.
pub(super) fn expected_with(
    (seed, counter): (u64, u64),
    range: (i64, i64),
    (count, kind): (u64, SampleDtype),
) -> Result<Expected, ValidationError> {
    if range.0 >= range.1 {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    if !kind.admits(range.0) || !kind.admits(range.1 - 1) {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    let width = kind.dtype().element_stride();
    if count.checked_mul(width as u64).is_none() {
        return Ok(Expected::Error(ErrorKind::Layout));
    }

    if counter.checked_add(count).is_none() {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    if count > MAXIMUM_COUNT {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "randint count is above the oracle's materialization bound",
        ));
    }

    let mut bytes = Vec::with_capacity(count as usize * width);
    for index in 0..count {
        let Some(value) = sample(range, seed, counter + index) else {
            return Ok(Expected::Error(ErrorKind::Execution));
        };

        match kind {
            SampleDtype::Numeric(kind) => bytes.extend(encode_sample(value, kind)),
            SampleDtype::Bool => bytes.push(value as u8),
        }
    }

    Ok(Expected::Values {
        count: count as usize,
        bytes,
    })
}
