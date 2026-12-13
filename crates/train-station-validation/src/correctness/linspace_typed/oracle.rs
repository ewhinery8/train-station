//! Exact `linspace` oracle written from the documented definition, not from the library: the
//! finite-endpoint check precedes the count, a count the layout cannot address is refused, the
//! first lane is `start` and the last lane is `end` bit for bit (one lane is `start`), and every
//! interior lane `i` of `n` is one round-to-nearest-even rounding into F32 of the F64 value
//! `start + (end - start) * (i / (n - 1))`. The F64 arithmetic is the definition itself; the
//! decode of the endpoints and the rounding to F32 use this crate's own binary formats, so no
//! lane passes through the library's `as f32` conversion.
use train_station::ErrorKind;

use crate::contract::RangeKind;
use crate::correctness::arange_typed::Expected;
use crate::correctness::arange_typed::format::Format;
use crate::{ValidationError, ValidationErrorKind};

/// Largest element count the oracle materializes. Counts between this and [`LAYOUT_LIMIT`]
/// would need a very large allocation and are not judged.
pub(super) const MAXIMUM_COUNT: u64 = 1 << 20;

/// Counts from here up cannot be addressed: `count * 4` bytes overflow the 64-bit byte span, so
/// the layout refuses them (the core `tests/linspace` pins `usize::MAX / 4 + 1 = 2^62` and above).
pub(super) const LAYOUT_LIMIT: u64 = 1 << 62;

/// The F32 pattern's exact value widened to an F64 value; `None` for infinity and NaN.
pub(in crate::correctness) fn widened(bits: u32) -> Option<f64> {
    let exact = Format::of(RangeKind::F32)?.decode(u64::from(bits))?;

    Some(f64::from_bits(Format::of(RangeKind::F64)?.round(exact)))
}

/// One rounding of a finite F64 value into the F32 pattern.
pub(in crate::correctness) fn narrowed(value: f64) -> u32 {
    let exact = Format::of(RangeKind::F64)
        .and_then(|format| format.decode(value.to_bits()))
        .expect("the interpolation of two finite F32 endpoints is finite");

    Format::of(RangeKind::F32).expect("F32 format").round(exact) as u32
}

/// What `linspace(start, end, count)` must produce for the given endpoint patterns.
pub(super) fn expected(
    (start_bits, end_bits): (u32, u32),
    count: u64,
) -> Result<Expected, ValidationError> {
    let (Some(start), Some(end)) = (widened(start_bits), widened(end_bits)) else {
        // The endpoint check comes first, so it wins over an empty or unaddressable count.
        return Ok(Expected::Error(ErrorKind::Shape));
    };
    if count >= LAYOUT_LIMIT {
        return Ok(Expected::Error(ErrorKind::Layout));
    }
    if count > MAXIMUM_COUNT {
        return Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "linspace count is above the oracle's materialization bound",
        ));
    }

    let count = count as usize;
    let denominator = count.saturating_sub(1).max(1) as f64;
    let bytes = (0..count)
        .flat_map(|index| {
            let lane = if index == 0 {
                start_bits
            } else if index == count - 1 {
                end_bits
            } else {
                narrowed(start + (end - start) * (index as f64 / denominator))
            };
            lane.to_le_bytes()
        })
        .collect();

    Ok(Expected::Values { count, bytes })
}
