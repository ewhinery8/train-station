//! Exact wide integer range inference and direct encoded output.

use super::{NumericKind, TensorError, invalid};
use crate::dtype::{Bf16, F16};

#[derive(Clone, Copy, Debug)]
pub(super) enum Values {
    Signed { start: i128, end: i128, step: i128 },
    Unsigned { start: u128, end: u128, step: u128 },
    Real { start: f64, end: f64, step: f64 },
}

impl Values {
    pub fn count(self) -> Result<usize, TensorError> {
        let count = match self {
            Self::Signed { start, end, step } => {
                if step == 0 {
                    return Err(invalid("arange requires a nonzero step"));
                }

                if (step > 0 && start >= end) || (step < 0 && start <= end) {
                    return Ok(0);
                }

                // Signed order embeds monotonically in U128, including MIN..MAX.
                let low = (start as u128) ^ (1 << 127);
                let high = (end as u128) ^ (1 << 127);
                let distance = low.abs_diff(high);

                ceil_div(distance, step.unsigned_abs())
            }
            Self::Unsigned { start, end, step } => {
                if step == 0 {
                    return Err(invalid("arange requires a nonzero step"));
                }

                if start >= end {
                    return Ok(0);
                }

                ceil_div(end - start, step)
            }
            Self::Real { start, end, step } => {
                if !start.is_finite() || !end.is_finite() || !step.is_finite() || step == 0.0 {
                    return Err(invalid(
                        "arange requires finite endpoints and nonzero finite step",
                    ));
                }

                if (step > 0.0 && start >= end) || (step < 0.0 && start <= end) {
                    return Ok(0);
                }

                let difference = end - start;
                let quotient = if difference.is_finite() {
                    difference / step
                } else {
                    end / step - start / step
                };

                // Direction already proved a nonempty mathematical interval. A positive
                // quotient may underflow to zero for a subnormal distance and huge step.
                let count = quotient.ceil().max(1.0);

                if !count.is_finite() || count >= usize::MAX as f64 {
                    return Err(invalid("arange count overflow"));
                }
                return Ok(count as usize);
            }
        };
        usize::try_from(count).map_err(|_| invalid("arange count overflow"))
    }

    pub fn key(self, bytes: &mut Vec<u8>) {
        match self {
            Self::Signed { start, end, step } => {
                bytes.push(0);
                for value in [start, end, step] {
                    bytes.extend(value.to_le_bytes());
                }
            }
            Self::Unsigned { start, end, step } => {
                bytes.push(1);
                for value in [start, end, step] {
                    bytes.extend(value.to_le_bytes());
                }
            }
            Self::Real { start, end, step } => {
                bytes.push(2);
                for value in [start, end, step] {
                    bytes.extend(value.to_bits().to_le_bytes());
                }
            }
        }
    }

    pub fn validate_target(self, kind: NumericKind, count: usize) -> Result<(), TensorError> {
        if count == 0 {
            return Ok(());
        }

        let last = count - 1;

        macro_rules! bounds {
            ($ty:ty) => {{
                match self {
                    Self::Signed { start, step, .. } => {
                        [start, start.wrapping_add(step.wrapping_mul(last as i128))]
                            .into_iter()
                            .all(|value| <$ty>::try_from(value).is_ok())
                    }
                    Self::Unsigned { start, step, .. } => [start, start + step * last as u128]
                        .into_iter()
                        .all(|value| <$ty>::try_from(value).is_ok()),
                    Self::Real { start, step, .. } => [start, real_value(start, step, last)]
                        .into_iter()
                        .all(|value| {
                            value >= <$ty>::MIN as f64
                                && value < (<$ty>::MAX as f64 + 1.0)
                                && value.trunc() == value
                        }),
                }
            }};
        }

        let valid = match kind {
            NumericKind::I8 => bounds!(i8),
            NumericKind::I16 => bounds!(i16),
            NumericKind::I32 => bounds!(i32),
            NumericKind::I64 => bounds!(i64),
            NumericKind::I128 => bounds!(i128),
            NumericKind::U8 => bounds!(u8),
            NumericKind::U16 => bounds!(u16),
            NumericKind::U32 => bounds!(u32),
            NumericKind::U64 => bounds!(u64),
            NumericKind::U128 => bounds!(u128),
            _ => true,
        };

        // Real-to-integer conversion would need a rounding mode contract; require integral
        // endpoints and integral step so all interior points also remain integral.
        let integral_step = !kind.dtype().caps().integer
            || !matches!(self, Self::Real { step, .. } if step.fract() != 0.0);

        if !valid || !integral_step {
            return Err(invalid(
                "arange values are not representable in integer output",
            ));
        }

        Ok(())
    }

    /// # Safety
    /// Exclusive packed output of `T` in the checked range.
    unsafe fn write_half<T: crate::dtype::Half>(self, output: *mut u8, range: (usize, usize)) {
        for index in range.0..range.1 {
            let value = match self {
                Self::Signed { start, step, .. } => {
                    T::signed(start.wrapping_add(step.wrapping_mul(index as i128)))
                }
                Self::Unsigned { start, step, .. } => T::unsigned(start + step * index as u128),
                Self::Real { start, step, .. } => T::narrow_f64(real_value(start, step, index)),
            };
            // SAFETY: one correctly encoded half element in the caller's exclusive range.
            unsafe {
                output.cast::<T>().add(index).write(value);
            }
        }
    }

    /// # Safety
    /// Target and all values validated; output range is exclusive and packed in this kind.
    pub unsafe fn write(self, destination: (NumericKind, *mut u8), range: (usize, usize)) {
        let (kind, output) = destination;
        macro_rules! write_range {
            ($ty:ty, $convert:expr) => {{
                let convert = $convert;
                for index in range.0..range.1 {
                    let value: $ty = match self {
                        Self::Signed { start, step, .. } => {
                            convert(start.wrapping_add(step.wrapping_mul(index as i128)) as $ty)
                        }
                        Self::Unsigned { start, step, .. } => {
                            convert((start + step * index as u128) as $ty)
                        }
                        Self::Real { start, step, .. } => {
                            convert((real_value(start, step, index)) as $ty)
                        }
                    };
                    // SAFETY: all indices belong to the caller's exclusive packed output.
                    unsafe {
                        output.cast::<$ty>().add(index).write(value);
                    }
                }
            }};
        }

        macro_rules! native_range {
            ($ty:ty) => {
                write_range!($ty, |value| value)
            };
        }
        match kind {
            NumericKind::I8 => native_range!(i8),
            NumericKind::I16 => native_range!(i16),
            NumericKind::I32 => native_range!(i32),
            NumericKind::I64 => native_range!(i64),
            NumericKind::I128 => native_range!(i128),
            NumericKind::U8 => native_range!(u8),
            NumericKind::U16 => native_range!(u16),
            NumericKind::U32 => native_range!(u32),
            NumericKind::U64 => native_range!(u64),
            NumericKind::U128 => native_range!(u128),
            NumericKind::F32 => native_range!(f32),
            NumericKind::F64 => native_range!(f64),
            NumericKind::F16 => {
                // SAFETY: the caller proved exclusive F16 output bounds.
                unsafe {
                    self.write_half::<F16>(output, range);
                }
            }
            NumericKind::Bf16 => {
                // SAFETY: the caller proved exclusive BF16 output bounds.
                unsafe {
                    self.write_half::<Bf16>(output, range);
                }
            }
            _ => unreachable!("validated real/integer target"),
        }
    }
}

fn ceil_div(distance: u128, step: u128) -> u128 {
    distance / step + u128::from(!distance.is_multiple_of(step))
}

fn real_value(start: f64, step: f64, index: usize) -> f64 {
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
