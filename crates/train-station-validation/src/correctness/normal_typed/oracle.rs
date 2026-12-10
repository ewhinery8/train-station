//! Exact `normal` oracle written from the documented stream definition, not from the library.
//! Refusal order: the distribution (a nonfinite `loc` or `scale`, a negative `scale`) is Shape,
//! then an output the layout cannot address is Layout, then a counter range that does not leave
//! the next coordinate representable (`counter + count > u64::MAX`) is Shape. There is no
//! endpoint-sum guard: an overflowing sample rounds to an F32 infinity. Sample `i` of key
//! `(seed, counter)` uses two SplitMix64 words of the coordinate `counter + i`,
//! `mix(mix(seed) + (counter + i) * GOLDEN + retry * SUBSTREAM)` for retry 0 and 1, forms
//! `first = ((word0 >> 11) + 1) / 2^53` (in `(0, 1]`) and `angle = (word1 >> 11) * TAU / 2^53`,
//! takes the one Box-Muller output `sqrt(-2 ln first) * cos(angle)` and publishes one rounding
//! into F32 of the F64 value `loc + scale * standard`; zero `scale` publishes `loc` bit for bit.
//! The decode and the F32 rounding use this crate's own binary formats; `ln`, `sqrt` and `cos`
//! are the standard library's, so exact bytes are expected on one target/libm build only.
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
const SUBSTREAM: u64 = 0xd134_2543_de82_ef95;
const TWO_53: f64 = 9_007_199_254_740_992.0;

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

/// The standard normal value of coordinate `draw`: one Box-Muller output.
pub(in crate::correctness) fn standard(seed: u64, draw: u64) -> f64 {
    let first = ((stream_word(seed, draw, 0) >> 11) + 1) as f64 / TWO_53;
    let angle = (stream_word(seed, draw, 1) >> 11) as f64 * (std::f64::consts::TAU / TWO_53);

    (-2.0 * first.ln()).sqrt() * angle.cos()
}

/// The F32 pattern of one sample; `None` for a nonfinite parameter pattern.
pub(super) fn sample(parameters: (u32, u32), seed: u64, draw: u64) -> Option<u32> {
    let (loc_bits, scale_bits) = parameters;
    let (loc, scale) = (widened(loc_bits)?, widened(scale_bits)?);

    if scale == 0.0 {
        return Some(loc_bits);
    }

    Some(narrowed(loc + scale * standard(seed, draw)))
}

/// Whether the distribution is refused: a nonfinite parameter or a negative `scale` (`-0.0` is
/// accepted).
fn refused_distribution((loc, scale): (u32, u32)) -> bool {
    let format = Format::of(RangeKind::F32).expect("F32 format");

    match (
        format.decode(u64::from(loc)),
        format.decode(u64::from(scale)),
    ) {
        (Some(_), Some((negative, magnitude, _))) => negative && magnitude != 0,
        _ => true,
    }
}

/// What `normal(&[count], (seed, counter), (loc, scale))` must produce for the given patterns.
pub(super) fn expected(
    (seed, counter): (u64, u64),
    parameters: (u32, u32),
    count: u64,
) -> Result<Expected, ValidationError> {
    if refused_distribution(parameters) {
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
            "normal count is above the oracle's materialization bound",
        ));
    }

    let bytes = (0..count)
        .flat_map(|index| {
            sample(parameters, seed, counter + index)
                .expect("an accepted distribution has finite parameters")
                .to_le_bytes()
        })
        .collect();

    Ok(Expected::Values {
        count: count as usize,
        bytes,
    })
}
