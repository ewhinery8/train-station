//! Exact `uniform` oracle written from the documented stream definition, not from the library.
//! Refusal order: the distribution (nonfinite `loc` or `scale`, negative `scale`, an F32 sum
//! `loc + scale` that overflows) is Shape, then an output the layout cannot address is Layout,
//! then a counter range that does not leave the next coordinate representable
//! (`counter + count > u64::MAX`) is Shape. Draw `i` of key `(seed, counter)` is the SplitMix64
//! word `mix(mix(seed) + (counter + i) * GOLDEN)`, `unit = (word >> 40) / 2^24`, and the sample
//! is one round-to-nearest-even rounding into F32 of the F64 value `loc + scale * unit`. A
//! sample whose distance from `loc` reaches `scale` is the excluded upper endpoint and becomes
//! its next lower F32 value, never below `loc`; zero `scale` publishes `loc` bit for bit. The
//! decode, the F32 rounding and the overflow test use this crate's own binary formats.
use train_station::ErrorKind;

use crate::contract::RangeKind;
use crate::correctness::arange_typed::Expected;
use crate::correctness::arange_typed::format::Format;
use crate::correctness::linspace_typed::{narrowed, widened};
use crate::{ValidationError, ValidationErrorKind};

/// Largest element count the oracle materializes; larger counts are judged only when they are
/// refused before any value exists.
pub(super) const MAXIMUM_COUNT: u64 = 1 << 20;

/// Counts from here up cannot be addressed: `count * 4` bytes overflow the 64-bit byte span.
pub(super) const LAYOUT_LIMIT: u64 = 1 << 62;

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const EXPONENT_FIELD: u32 = 0x7f80_0000;

/// SplitMix64's finalizer.
fn mix(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

/// The stream word of draw `draw` of `seed`.
pub(super) fn stream_word(seed: u64, draw: u64) -> u64 {
    mix(mix(seed).wrapping_add(draw.wrapping_mul(GOLDEN)))
}

/// The F32 pattern `value` rounds to, then repaired when it reaches the excluded endpoint.
pub(super) fn sample(interval: (u32, u32), word: u64) -> Option<u32> {
    let (loc_bits, scale_bits) = interval;
    let (loc, scale) = (widened(loc_bits)?, widened(scale_bits)?);
    if scale == 0.0 {
        return Some(loc_bits);
    }

    let unit = (word >> 40) as f64 / 16_777_216.0;
    let value = narrowed(loc + scale * unit);
    if widened(value)? - loc >= scale {
        let lower = next_down(value);
        return Some(if widened(lower)? > loc {
            lower
        } else {
            loc_bits
        });
    }

    Some(value)
}

/// The next lower finite F32 pattern; zero steps to the smallest negative subnormal.
fn next_down(bits: u32) -> u32 {
    match (bits & 0x7fff_ffff, bits >> 31) {
        (0, _) => 0x8000_0001,
        (_, 0) => bits - 1,
        _ => bits + 1,
    }
}

/// True when the F32 sum of two positive finite values rounds past the largest finite F32.
/// Past a 100-bit exponent gap the smaller addend is below half an ulp of the larger, so the
/// sum is the larger value and cannot overflow.
pub(super) fn sum_overflows((loc_bits, scale_bits): (u32, u32)) -> bool {
    let format = Format::of(RangeKind::F32).expect("F32 format");
    let (Some((false, loc, loc_exponent)), Some((false, scale, scale_exponent))) = (
        format.decode(u64::from(loc_bits)),
        format.decode(u64::from(scale_bits)),
    ) else {
        return false;
    };
    if loc == 0 || scale == 0 || loc_exponent.abs_diff(scale_exponent) > 100 {
        return false;
    }

    let lowest = loc_exponent.min(scale_exponent);
    let sum = (loc << (loc_exponent - lowest)) + (scale << (scale_exponent - lowest));
    let rounded = format.round((false, sum, lowest)) as u32;

    rounded & EXPONENT_FIELD == EXPONENT_FIELD
}

/// Whether the distribution is refused: a nonfinite parameter, a negative `scale` (`-0.0` is
/// accepted) or an overflowing F32 endpoint sum.
fn refused_distribution(interval: (u32, u32)) -> bool {
    let (loc, scale) = interval;
    let format = Format::of(RangeKind::F32).expect("F32 format");

    match (
        format.decode(u64::from(loc)),
        format.decode(u64::from(scale)),
    ) {
        (Some(_), Some((negative, magnitude, _))) => {
            (negative && magnitude != 0) || sum_overflows(interval)
        }
        _ => true,
    }
}

/// What `uniform(&[count], (seed, counter), (loc, scale))` must produce for the given patterns.
pub(super) fn expected(
    (seed, counter): (u64, u64),
    interval: (u32, u32),
    count: u64,
) -> Result<Expected, ValidationError> {
    if refused_distribution(interval) {
        return Ok(Expected::Error(ErrorKind::Shape));
    }
    if count >= LAYOUT_LIMIT {
        return Ok(Expected::Error(ErrorKind::Layout));
    }
    if counter.checked_add(count).is_none() {
        return Ok(Expected::Error(ErrorKind::Shape));
    }
    if count > MAXIMUM_COUNT {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "uniform count is above the oracle's materialization bound",
        ));
    }

    let bytes = (0..count)
        .flat_map(|index| {
            let word = stream_word(seed, counter + index);

            sample(interval, word)
                .expect("an accepted distribution has finite parameters")
                .to_le_bytes()
        })
        .collect();

    Ok(Expected::Values {
        count: count as usize,
        bytes,
    })
}
