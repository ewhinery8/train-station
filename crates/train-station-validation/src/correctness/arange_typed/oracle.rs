//! Exact `arange` oracle written from the documented definition, not from the library: integer
//! arithmetic exact through 128 bits, the F64 rule for real sources, one rounding into a floating
//! output, whole-integral real-to-integer conversion, empty ranges bypassing value validation
//! and the error order (value, then placement).
use train_station::ErrorKind;

use crate::contract::{RangeKind, RangePlacement, TypedArange};
use crate::correctness::arange_typed::format::Format;
use crate::{ValidationError, ValidationErrorKind};

/// Largest element count the oracle materializes. Counts between this and the 64-bit count
/// limit would need a very large allocation (or a layout refusal) and are not judged.
pub(super) const MAXIMUM_COUNT: u64 = 1 << 20;

/// What the typed call must produce.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Expected {
    /// A rank-1 tensor of `count` elements whose bytes are the output dtype's encoding.
    Values { count: usize, bytes: Vec<u8> },
    /// The call fails with this typed kind.
    Error(ErrorKind),
}

/// An exact integer: sign and magnitude, so `i128::MIN` and `u128::MAX` share one type.
#[derive(Clone, Copy, Eq, PartialEq)]
struct Wide {
    negative: bool,
    magnitude: u128,
}

impl Wide {
    fn new(negative: bool, magnitude: u128) -> Self {
        Self {
            negative: negative && magnitude != 0,
            magnitude,
        }
    }

    fn signed(value: i128) -> Self {
        Self::new(value < 0, value.unsigned_abs())
    }

    fn is_below(self, other: Self) -> bool {
        match (self.negative, other.negative) {
            (true, false) => true,
            (false, true) => false,
            (false, false) => self.magnitude < other.magnitude,
            (true, true) => self.magnitude > other.magnitude,
        }
    }

    /// Distance to a value on the other side or the same side; fits 128 bits for any two
    /// values of one source type.
    fn distance(self, other: Self) -> u128 {
        if self.negative == other.negative {
            self.magnitude.abs_diff(other.magnitude)
        } else {
            self.magnitude + other.magnitude
        }
    }

    /// `self + offset` when the sum is known to stay inside the source type.
    fn offset(self, direction_negative: bool, offset: u128) -> Self {
        if self.negative == direction_negative {
            return Self::new(self.negative, self.magnitude + offset);
        }
        if self.magnitude >= offset {
            Self::new(self.negative, self.magnitude - offset)
        } else {
            Self::new(direction_negative, offset - self.magnitude)
        }
    }

    /// Low `bits` of the two's complement pattern.
    fn pattern(self) -> u128 {
        if self.negative {
            self.magnitude.wrapping_neg()
        } else {
            self.magnitude
        }
    }
}

/// Integer width and signedness of an integer kind.
fn integer(kind: RangeKind) -> Option<(u32, bool)> {
    match kind {
        RangeKind::I8 => Some((8, true)),
        RangeKind::I16 => Some((16, true)),
        RangeKind::I32 => Some((32, true)),
        RangeKind::I64 => Some((64, true)),
        RangeKind::I128 => Some((128, true)),
        RangeKind::U8 => Some((8, false)),
        RangeKind::U16 => Some((16, false)),
        RangeKind::U32 => Some((32, false)),
        RangeKind::U64 => Some((64, false)),
        RangeKind::U128 => Some((128, false)),
        _ => None,
    }
}

fn fits(value: Wide, (width, signed): (u32, bool)) -> bool {
    match (signed, value.negative) {
        (true, true) => value.magnitude <= 1u128 << (width - 1),
        (true, false) => value.magnitude < 1u128 << (width - 1),
        (false, true) => false,
        (false, false) => width == 128 || value.magnitude < 1u128 << width,
    }
}

fn integer_bytes(value: Wide, width: u32) -> Vec<u8> {
    value.pattern().to_le_bytes()[..(width / 8) as usize].to_vec()
}

/// The finite value a real source pattern stores; `None` for infinity and NaN.
fn real_value(kind: RangeKind, bits: u128) -> Option<f64> {
    let exact = Format::of(kind)?.decode(bits as u64)?;
    let wide = Format::of(RangeKind::F64)?;

    Some(f64::from_bits(wide.round(exact)))
}

/// `start + index * step` in F64, with an explicit fused step when the product alone overflows;
/// index zero is the start itself.
fn element(start: f64, step: f64, index: u64) -> f64 {
    if index == 0 {
        return start;
    }

    let product = step * index as f64;
    if product.is_finite() {
        start + product
    } else {
        step.mul_add(index as f64, start)
    }
}

/// Elements and their bytes, or the typed error; an outer error means the case is not judged.
type Produced = Result<(usize, Vec<u8>), ErrorKind>;

/// The outcome the documented definition prescribes for `request`.
pub(crate) fn expected(request: &TypedArange) -> Result<Expected, ValidationError> {
    let produced = if integer(request.source()).is_some() {
        integer_range(request)?
    } else {
        real_range(request)?
    };

    Ok(match produced {
        Err(kind) => Expected::Error(kind),
        Ok(_) if request.placement() == RangePlacement::UnregisteredDevice => {
            Expected::Error(ErrorKind::Device)
        }
        Ok((count, bytes)) => Expected::Values { count, bytes },
    })
}

fn not_judged() -> ValidationError {
    ValidationError::new(
        ValidationErrorKind::Setup,
        "typed arange count is beyond the oracle's materialization limit",
    )
}

fn integer_range(request: &TypedArange) -> Result<Produced, ValidationError> {
    let source = request.source();
    let [start, end, step] = request.bounds().map(|bits| match integer(source) {
        Some((_, true)) => Wide::signed(bits as i128),
        _ => Wide::new(false, bits),
    });

    if step.magnitude == 0 {
        return Ok(Err(ErrorKind::Shape));
    }

    let descending = step.negative;
    let is_empty = if descending {
        !end.is_below(start)
    } else {
        !start.is_below(end)
    };
    let count = if is_empty {
        0
    } else {
        start.distance(end).div_ceil(step.magnitude)
    };
    if count > u128::from(MAXIMUM_COUNT) {
        return if count > u128::from(u64::MAX) {
            Ok(Err(ErrorKind::Shape))
        } else {
            Err(not_judged())
        };
    }

    let values: Vec<Wide> = (0..count)
        .map(|index| start.offset(descending, step.magnitude * index))
        .collect();

    Ok(encode_wide(request.output(), &values))
}

fn encode_wide(output: RangeKind, values: &[Wide]) -> Produced {
    let width = output.dtype().width();
    let mut bytes = Vec::with_capacity(values.len() * width);

    if let Some(target) = integer(output) {
        for &value in values {
            if !fits(value, target) {
                return Err(ErrorKind::Shape);
            }

            bytes.extend(integer_bytes(value, target.0));
        }
    } else {
        let format = Format::of(output).expect("floating output kind");

        for value in values {
            let bits = format.round((value.negative, value.magnitude, 0));
            bytes.extend(&bits.to_le_bytes()[..width]);
        }
    }

    Ok((values.len(), bytes))
}

fn real_range(request: &TypedArange) -> Result<Produced, ValidationError> {
    let source = request.source();
    let values = request.bounds().map(|bits| real_value(source, bits));
    let [Some(start), Some(end), Some(step)] = values else {
        return Ok(Err(ErrorKind::Shape));
    };
    if step == 0.0 {
        return Ok(Err(ErrorKind::Shape));
    }

    let is_empty = if step > 0.0 {
        start >= end
    } else {
        start <= end
    };
    let count = if is_empty {
        0.0
    } else {
        let difference = end - start;
        let quotient = if difference.is_finite() {
            difference / step
        } else {
            end / step - start / step
        };
        // A nonempty interval holds at least one element even when the quotient underflows.
        quotient.ceil().max(1.0)
    };
    if !count.is_finite() || count >= 2f64.powi(64) {
        return Ok(Err(ErrorKind::Shape));
    }
    if count > MAXIMUM_COUNT as f64 {
        return Err(not_judged());
    }

    let elements: Vec<f64> = (0..count as u64)
        .map(|index| element(start, step, index))
        .collect();

    Ok(encode_real(request.output(), step, &elements))
}

fn encode_real(output: RangeKind, step: f64, elements: &[f64]) -> Produced {
    let width = output.dtype().width();
    let mut bytes = Vec::with_capacity(elements.len() * width);

    if let Some(target) = integer(output) {
        // Real-to-integer conversion is defined for integral values only, step included.
        if !elements.is_empty() && step.fract() != 0.0 {
            return Err(ErrorKind::Shape);
        }

        for &value in elements {
            if value.fract() != 0.0 || value.abs() >= 2f64.powi(128) {
                return Err(ErrorKind::Shape);
            }

            let exact = Wide::new(value < 0.0, value.abs() as u128);
            if !fits(exact, target) {
                return Err(ErrorKind::Shape);
            }
            bytes.extend(integer_bytes(exact, target.0));
        }
    } else {
        let format = Format::of(output).expect("floating output kind");
        let wide = Format::of(RangeKind::F64).expect("F64 format");

        for &value in elements {
            let bits = match wide.decode(value.to_bits()) {
                Some(exact) => format.round(exact),
                // Infinity rounds to infinity in every format.
                None => format.round((value < 0.0, 1, 4096)),
            };
            bytes.extend(&bits.to_le_bytes()[..width]);
        }
    }

    Ok((elements.len(), bytes))
}
