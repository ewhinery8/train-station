//! Integer and complex output beside the frozen real floating interpolation path.

use crate::TensorError;
use crate::dtype::{C64, C128, Dtype, NumericKind};
use crate::ops::linspace::LinspaceAttributes;
use crate::ops::shared::construction::invalid;
use crate::ops::uniform::kernels::typed::{Sample, real_dtype};

pub(in crate::ops::linspace) fn validate(
    endpoints: (f64, f64),
    count: usize,
    dtype: &'static Dtype,
) -> Result<(), TensorError> {
    let kind = NumericKind::from_identity(dtype.identity()).filter(|kind| kind.dtype() == dtype);
    let bounds = match kind {
        Some(NumericKind::I8) => (-128.0, 128.0),
        Some(NumericKind::U8) => (0.0, 256.0),
        Some(NumericKind::I16) => (-32768.0, 32768.0),
        Some(NumericKind::I32) => (-2147483648.0, 2147483648.0),
        Some(NumericKind::I64) => (-9223372036854775808.0, 9223372036854775808.0),
        Some(NumericKind::C64 | NumericKind::C128) => return Ok(()),
        _ => return real_dtype(dtype),
    };

    // ATen skips conversion for empty output and converts only the start for one element.
    for endpoint in [endpoints.0, endpoints.1].into_iter().take(count.min(2)) {
        if endpoint < bounds.0 || endpoint >= bounds.1 {
            return Err(invalid("linspace endpoint exceeds the output dtype"));
        }
    }

    Ok(())
}

trait Integral: Copy {
    fn endpoint(value: f64) -> f64;
    fn rounded(value: f64) -> Self;
}

macro_rules! integral {
    ($($element:ty),+ $(,)?) => {$(
        impl Integral for $element {
            #[inline]
            fn endpoint(value: f64) -> f64 { (value as Self) as f64 }
            #[inline]
            fn rounded(value: f64) -> Self { value as Self }
        }
    )+};
}

integral!(i8, u8, i16, i32, i64);

/// Returns whether the output is one of this module's admitted dtypes.
///
/// # Safety
/// The attributes passed validation; output is packed, exclusive and covers `range`.
pub(in crate::ops::linspace) unsafe fn write(
    attributes: &LinspaceAttributes,
    output: *mut u8,
    range: (usize, usize),
) -> bool {
    // SAFETY: the match fixes the storage type of the caller's exclusive output range.
    unsafe {
        match NumericKind::from_identity(attributes.dtype.identity()) {
            Some(NumericKind::I8) => write_integral::<i8>(attributes, output, range),
            Some(NumericKind::U8) => write_integral::<u8>(attributes, output, range),
            Some(NumericKind::I16) => write_integral::<i16>(attributes, output, range),
            Some(NumericKind::I32) => write_integral::<i32>(attributes, output, range),
            Some(NumericKind::I64) => write_integral::<i64>(attributes, output, range),
            Some(NumericKind::C64) => write_c64(attributes, output.cast(), range),
            Some(NumericKind::C128) => write_c128(attributes, output.cast(), range),
            _ => return false,
        }
    }

    true
}

/// # Safety
/// `T` matches the validated output dtype and `range` is exclusive, packed and in bounds.
unsafe fn write_integral<T: Integral>(
    attributes: &LinspaceAttributes,
    output: *mut u8,
    range: (usize, usize),
) {
    let count = attributes.shape[0];
    let start = T::endpoint(attributes.start);
    let end = if count > 1 {
        T::endpoint(attributes.end)
    } else {
        start
    };
    let step = (end - start) / count.saturating_sub(1).max(1) as f64;

    for index in range.0..range.1 {
        let value = if index < count / 2 {
            start + step * index as f64
        } else {
            end - step * (count - index - 1) as f64
        };

        // SAFETY: every in-bounds element of this exclusive partition is written once.
        unsafe {
            output.cast::<T>().add(index).write(T::rounded(value));
        }
    }
}

macro_rules! complex_writer {
    ($name:ident, $element:ty, $component:ty) => {
        /// # Safety
        /// Output has the matching validated complex dtype and `range` is exclusive/in bounds.
        unsafe fn $name(
            attributes: &LinspaceAttributes,
            output: *mut $element,
            range: (usize, usize),
        ) {
            let count = attributes.shape[0];
            let start = <$component>::rounded(attributes.start);
            let end = if count > 1 {
                <$component>::rounded(attributes.end)
            } else {
                start
            };
            let step = (end - start) / count.saturating_sub(1).max(1) as $component;

            for index in range.0..range.1 {
                let value = if count == 1 {
                    start
                } else if index < count / 2 {
                    start + step * index as $component
                } else {
                    end - step * (count - index - 1) as $component
                };

                // SAFETY: every in-bounds element of this exclusive partition is written once.
                unsafe {
                    output.add(index).write(<$element>::new(value, 0.0));
                }
            }
        }
    };
}

complex_writer!(write_c64, C64, f32);
complex_writer!(write_c128, C128, f64);
