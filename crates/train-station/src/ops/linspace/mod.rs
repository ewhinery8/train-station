//! Inclusive interpolation from F64 endpoints with one output-storage rounding.

use crate::dtype::Dtype;
use crate::layout::Layout;
use crate::operation::OperationIdentity;
use crate::ops::shared::construction::{Construct, construction_operation, invalid};
use crate::ops::uniform::kernels::typed::{Sample, place};
use crate::runtime::RuntimeBuilder;
use crate::{
    BF16_DTYPE, Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, OperationKey, Tensor, TensorError,
    TensorOptions,
};
mod kernels;
#[cfg(test)]
mod tests;
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinspaceAttributes {
    start: f64,
    end: f64,
    shape: [usize; 1],
    dtype: &'static Dtype,
}

pub(crate) struct Linspace(LinspaceAttributes);
construction_operation!(Linspace, LinspaceAttributes, ContentTotal);
impl Construct for Linspace {
    const ID: OperationIdentity = OperationIdentity {
        name: "linspace",
        version: "1.0.0",
    };
    const KERNEL: &'static str = "linspace_cpu";
    fn flops(_attributes: &Self::Attributes) -> u64 {
        4
    }

    #[inline]
    fn layout(attributes: &LinspaceAttributes) -> (&[usize], &'static Dtype) {
        (&attributes.shape, attributes.dtype)
    }

    fn key(attributes: &LinspaceAttributes) -> OperationKey {
        let dtype_bytes = if attributes.dtype == &F32_DTYPE {
            ""
        } else {
            attributes.dtype.name()
        };
        let mut bytes = Vec::with_capacity(24 + dtype_bytes.len());
        bytes.extend(attributes.start.to_bits().to_le_bytes());
        bytes.extend(attributes.end.to_bits().to_le_bytes());
        bytes.extend((attributes.shape[0] as u64).to_le_bytes());
        bytes.extend(dtype_bytes.as_bytes());
        OperationKey::new(bytes)
    }

    /// # Safety
    /// The `Construction::write` contract: `output` is exclusive packed output, `range` is in
    /// bounds and the attributes passed inference.
    unsafe fn write(
        attributes: &LinspaceAttributes,
        output: *mut u8,
        range: (usize, usize),
    ) -> Result<(), TensorError> {
        // SAFETY: inference fixed the admitted dtype and exclusive packed output range.
        if unsafe { kernels::typed::write(attributes, output, range) } {
            return Ok(());
        }

        // SAFETY: inference fixed the matching dtype and exclusive output partition.
        unsafe {
            if attributes.dtype == &F64_DTYPE {
                write_typed::<f64>(attributes, output, range);
                return Ok(());
            }
            if attributes.dtype == &F16_DTYPE {
                write_typed::<F16>(attributes, output, range);
                return Ok(());
            }
            if attributes.dtype == &BF16_DTYPE {
                write_typed::<Bf16>(attributes, output, range);
                return Ok(());
            }
        }

        // SAFETY: inference fixed F32 storage and the exclusive output partition.
        unsafe { write_typed::<f32>(attributes, output, range) }
        Ok(())
    }
}

/// # Safety
/// `T` matches the admitted dtype and `range` is an exclusive in-bounds packed partition.
unsafe fn write_typed<T: Sample>(
    attributes: &LinspaceAttributes,
    output: *mut u8,
    range: (usize, usize),
) {
    let count = attributes.shape[0];
    let start = attributes.start;
    let end = attributes.end;
    let denominator = count.saturating_sub(1).max(1) as f64;
    let difference = end - start;

    for index in range.0..range.1 {
        let value = if index == 0 {
            start
        } else if index == count - 1 {
            end
        } else {
            let ratio = index as f64 / denominator;
            if difference.is_finite() {
                start + difference * ratio
            } else {
                // Opposite finite F64 extremes can overflow their difference.
                start * (1.0 - ratio) + end * ratio
            }
        };

        // SAFETY: T matches this exclusive initialized-in-full output partition.
        unsafe {
            output.cast::<T>().add(index).write(T::rounded(value));
        }
    }
}

impl Tensor {
    /// `steps` evenly spaced F32 values from `start` to `end`, both included (`torch.linspace`).
    ///
    /// Zero steps gives an empty tensor; one step gives exactly `start` (including signed zero).
    /// Interior values are interpolated in F64 and rounded once.
    ///
    /// # Errors
    ///
    /// As [`Self::linspace_with`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use train_station::{Tensor, TensorError};
    /// let ramp = Tensor::linspace(0.0, 1.0, 5)?;
    /// assert_eq!(ramp.to_vec::<f32>()?, [0.0, 0.25, 0.5, 0.75, 1.0]);
    /// # Ok::<(), TensorError>(())
    /// ```
    pub fn linspace(start: f32, end: f32, steps: usize) -> Result<Self, TensorError> {
        Self::linspace_with(
            f64::from(start),
            f64::from(end),
            steps,
            TensorOptions::new(&F32_DTYPE),
        )
    }

    /// `steps` evenly spaced values from `start` to `end`, both included, in the dtype and on the
    /// device of `options` (`torch.linspace`).
    ///
    /// Real floating interiors are interpolated in F64 and rounded once. Integer endpoints
    /// convert before interpolation; complex outputs have zero imaginary components and
    /// interpolate in their component precision. Zero steps gives an empty tensor; one step
    /// gives `start`. `options.device`, when set, places the result like [`Self::zeros_with`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for a nonfinite endpoint or an endpoint an
    /// integer dtype cannot represent. [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if
    /// `options.dtype` is not a built-in real, integer or complex dtype.
    /// [`ErrorKind::Device`](crate::ErrorKind::Device) for an unregistered device.
    #[allow(
        clippy::too_many_arguments,
        reason = "the public constructor retains both endpoints, count and output options"
    )]
    pub fn linspace_with(
        start: f64,
        end: f64,
        steps: usize,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        if !start.is_finite() || !end.is_finite() {
            return Err(invalid("linspace requires finite endpoints"));
        }
        kernels::typed::validate((start, end), steps, options.dtype)?;
        Layout::from_shape(&[steps], options.dtype.element_stride())?;

        let tensor = crate::ops::shared::construction::apply(Linspace(LinspaceAttributes {
            start,
            end,
            shape: [steps],
            dtype: options.dtype,
        }))?;

        place(tensor, options)
    }
}

pub(crate) fn install_linspace(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::construction::install::<Linspace>(builder)
}
