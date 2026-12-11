//! Typed half-open ranges. Integer bounds and count arithmetic never pass through a float.

use std::any::Any;

use crate::dtype::{Bf16, Dtype, F16, NumericKind};
use crate::error::ErrorKind;
use crate::layout::Layout;
use crate::operation::OperationIdentity;
use crate::ops::shared::construction::{Construct, construction_operation, invalid, target};
use crate::runtime::RuntimeBuilder;
use crate::{Element, OperationKey, Tensor, TensorError, TensorOptions};
mod values;
use values::Values;

/// Typed half-open range `[start, end)` with a step (`torch.arange`).
///
/// A step pointing away from the end gives an empty tensor; a zero or nonfinite step or
/// endpoint is an error. Integer arithmetic is exact through 128 bits. Floating values are
/// `start + index * step`, computed in F64 and rounded once to the output dtype; the first
/// element keeps the bits of `start`. Explicit floating output may round adjacent integers to
/// the same value. Bool and complex ranges are not defined.
///
/// Build a tensor with [`Tensor::arange`] or [`Tensor::arange_with`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Arange<T: Element> {
    pub(crate) start: T,
    pub(crate) end: T,
    pub(crate) step: T,
}

impl<T: Element> Arange<T> {
    #[inline]
    /// Describes a half-open sequence; tensor construction validates the bounds and step.
    pub const fn new(start: T, end: T, step: T) -> Self {
        Self { start, end, step }
    }

    #[inline]
    /// Inclusive first value.
    pub const fn start(self) -> T {
        self.start
    }

    #[inline]
    /// Replaces the inclusive first value.
    pub const fn with_start(mut self, start: T) -> Self {
        self.start = start;
        self
    }

    #[inline]
    /// Exclusive endpoint.
    pub const fn end(self) -> T {
        self.end
    }

    #[inline]
    /// Replaces the exclusive endpoint.
    pub const fn with_end(mut self, end: T) -> Self {
        self.end = end;
        self
    }

    #[inline]
    /// Increment between consecutive values.
    pub const fn step(self) -> T {
        self.step
    }

    #[inline]
    /// Replaces the increment; zero is rejected when constructing the tensor.
    pub const fn with_step(mut self, step: T) -> Self {
        self.step = step;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ArangeAttributes {
    values: Values,
    shape: [usize; 1],
    kind: NumericKind,
}

pub(crate) struct ArangeOperation(ArangeAttributes);
construction_operation!(ArangeOperation, ArangeAttributes, ContentTotal);
impl Construct for ArangeOperation {
    const ID: OperationIdentity = OperationIdentity {
        name: "arange",
        version: "1.0.0",
    };
    const KERNEL: &'static str = "arange_cpu";

    fn flops(attributes: &Self::Attributes) -> u64 {
        u64::from(matches!(attributes.values, Values::Real { .. })) * 2
    }

    #[inline]
    fn layout(attributes: &ArangeAttributes) -> (&[usize], &'static Dtype) {
        (&attributes.shape, attributes.kind.dtype())
    }

    fn key(attributes: &ArangeAttributes) -> OperationKey {
        let mut bytes = vec![attributes.kind as u8];
        attributes.values.key(&mut bytes);
        bytes.extend((attributes.shape[0] as u64).to_le_bytes());
        OperationKey::new(bytes)
    }

    /// # Safety
    /// The `Construction::write` contract: `output` is exclusive packed output, `range` is in
    /// bounds and the attributes passed inference.
    unsafe fn write(
        attributes: &ArangeAttributes,
        output: *mut u8,
        range: (usize, usize),
    ) -> Result<(), TensorError> {
        // SAFETY: validated target and exclusive in-bounds output partition.
        unsafe {
            attributes.values.write((attributes.kind, output), range);
        }

        Ok(())
    }
}

impl Tensor {
    /// Range of the native dtype `T` (`torch.arange`); use [`Self::arange_with`] to choose the
    /// output dtype or device.
    ///
    /// # Errors
    ///
    /// As [`Self::arange_with`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use train_station::{Arange, Tensor, TensorError};
    /// let range = Tensor::arange(Arange::new(0i64, 10, 3))?;
    /// assert_eq!(range.to_vec::<i64>()?, [0, 3, 6, 9]);
    /// # Ok::<(), TensorError>(())
    /// ```
    pub fn arange<T: Element>(spec: Arange<T>) -> Result<Self, TensorError> {
        Self::arange_with(spec, TensorOptions::new(T::descriptor()))
    }

    /// Typed range in an explicit built-in real or integer dtype (`torch.arange`).
    ///
    /// Floating output rounds once from the typed value. `options.device`, when set, places the
    /// result like [`Self::zeros_with`]: the registered CPU is the identity, another registered
    /// device receives a copy. Value and dtype errors are reported before placement.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for a zero or nonfinite step or endpoint, a count that overflows, or a
    /// value an integer output dtype cannot represent. [`ErrorKind::Dtype`] if `options.dtype` is
    /// not a built-in real or integer dtype. [`ErrorKind::Device`] for an unregistered device.
    pub fn arange_with<T: Element>(
        spec: Arange<T>,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        let values = typed_values(spec)?;
        let count = values.count()?;
        let kind = target(options.dtype)?;
        values.validate_target(kind, count)?;
        Layout::from_shape(&[count], options.dtype.element_stride())?;

        let range = crate::ops::shared::construction::apply(ArangeOperation(ArangeAttributes {
            values,
            shape: [count],
            kind,
        }))?;

        // The explicit device takes the ready constructors' placement (`Tensor::to_device`):
        // the registered CPU is identity and an unregistered device is refused at the call.
        // Without one the range stays where the CPU construction produced it.
        match options.device {
            Some(device) => range.to_device(&device),
            None => Ok(range),
        }
    }
}

fn typed_values<T: Element>(spec: Arange<T>) -> Result<Values, TensorError> {
    // Type identity, rather than a dtype name or pointer reinterpretation, establishes the
    // native encoding. An external Element implementation cannot forge one of these types.
    macro_rules! typed {
        ($ty:ty, $variant:ident, $wide:ty) => {
            if let Some(spec) = (&spec as &dyn Any).downcast_ref::<Arange<$ty>>() {
                return Ok(Values::$variant {
                    start: spec.start as $wide,
                    end: spec.end as $wide,
                    step: spec.step as $wide,
                });
            }
        };
    }

    typed!(i8, Signed, i128);
    typed!(i16, Signed, i128);
    typed!(i32, Signed, i128);
    typed!(i64, Signed, i128);
    typed!(i128, Signed, i128);
    typed!(u8, Unsigned, u128);
    typed!(u16, Unsigned, u128);
    typed!(u32, Unsigned, u128);
    typed!(u64, Unsigned, u128);
    typed!(u128, Unsigned, u128);
    typed!(f32, Real, f64);
    typed!(f64, Real, f64);

    if let Some(spec) = (&spec as &dyn Any).downcast_ref::<Arange<F16>>() {
        return Ok(Values::Real {
            start: f64::from(spec.start.to_f32()),
            end: f64::from(spec.end.to_f32()),
            step: f64::from(spec.step.to_f32()),
        });
    }
    if let Some(spec) = (&spec as &dyn Any).downcast_ref::<Arange<Bf16>>() {
        return Ok(Values::Real {
            start: f64::from(spec.start.to_f32()),
            end: f64::from(spec.end.to_f32()),
            step: f64::from(spec.step.to_f32()),
        });
    }

    Err(TensorError::new(
        ErrorKind::Dtype,
        "arange requires a built-in real or integer Element",
    ))
}

pub(crate) fn install_arange(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::construction::install::<ArangeOperation>(builder)
}
