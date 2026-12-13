//! `torch.arange`: typed half-open ranges. Integer bounds and count arithmetic never pass
//! through a float.

use std::any::Any;

use crate::dtype::{Bf16, Dtype, F16, NumericKind};
use crate::error::ErrorKind;
use crate::layout::Layout;
use crate::operation::{OperationIdentity, OperationKey};
use crate::ops::shared::construction::{Construct, construction_operation, invalid, target};
use crate::runtime::RuntimeBuilder;
use crate::{Element, Tensor, TensorError, TensorOptions};
mod values;
use values::Values;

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
    /// Values from `start` up to, but excluding, `end`, spaced by `step` (`torch.arange`).
    ///
    /// The output dtype is `T`'s native dtype. Rust types unsuffixed literals as `i32` and `f64`,
    /// so write `0i64` or `0.0f32` for PyTorch's default integer and floating dtypes. Use
    /// [`Self::arange_with`] to choose the output dtype or device.
    ///
    /// A step pointing away from `end` gives an empty tensor. Integer arithmetic is exact through
    /// 128 bits. Floating values are `start + index * step`, computed in F64 and rounded once to
    /// the output dtype; the first element keeps the bits of `start`. Bool and complex ranges are
    /// not defined.
    ///
    /// # Errors
    ///
    /// As [`Self::arange_with`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use train_station::{Tensor, TensorError};
    /// let range = Tensor::arange(0i64, 10, 3)?;
    /// assert_eq!(range.to_vec::<i64>()?, [0, 3, 6, 9]);
    /// # Ok::<(), TensorError>(())
    /// ```
    pub fn arange<T: Element>(start: T, end: T, step: T) -> Result<Self, TensorError> {
        Self::arange_with(start, end, step, TensorOptions::new(T::descriptor()))
    }

    /// [`Self::arange`] in the dtype and on the device of `options` (`torch.arange` with `dtype`
    /// and `device`).
    ///
    /// The values are computed from the typed `start`, `end` and `step`, then rounded once to a
    /// floating output dtype; a floating output may round adjacent integers to the same value.
    /// `options.device`, when set, places the result like [`Self::zeros_with`]: the registered
    /// CPU is the identity, another registered device receives a copy. Value and dtype errors are
    /// reported before placement.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for a zero or nonfinite step or endpoint, a count that overflows, or a
    /// value an integer output dtype cannot represent. [`ErrorKind::Dtype`] if `T` or
    /// `options.dtype` is not a built-in real or integer dtype. [`ErrorKind::Device`] for an
    /// unregistered device.
    ///
    /// # Examples
    ///
    /// ```
    /// # use train_station::{F32_DTYPE, Tensor, TensorError, TensorOptions};
    /// let range = Tensor::arange_with(0i64, 4, 1, TensorOptions::new(&F32_DTYPE))?;
    /// assert_eq!(range.to_vec::<f32>()?, [0.0, 1.0, 2.0, 3.0]);
    /// # Ok::<(), TensorError>(())
    /// ```
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors torch.arange: start, end and step, then output options"
    )]
    pub fn arange_with<T: Element>(
        start: T,
        end: T,
        step: T,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        let values = typed_values([start, end, step])?;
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

/// Widens `[start, end, step]` from the native type `T` to the range arithmetic's type.
fn typed_values<T: Element>(bounds: [T; 3]) -> Result<Values, TensorError> {
    // Type identity, rather than a dtype name or pointer reinterpretation, establishes the
    // native encoding. An external Element implementation cannot forge one of these types.
    macro_rules! typed {
        ($ty:ty, $variant:ident, $wide:ty) => {
            if let Some([start, end, step]) = (&bounds as &dyn Any).downcast_ref::<[$ty; 3]>() {
                return Ok(Values::$variant {
                    start: *start as $wide,
                    end: *end as $wide,
                    step: *step as $wide,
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

    if let Some([start, end, step]) = (&bounds as &dyn Any).downcast_ref::<[F16; 3]>() {
        return Ok(Values::Real {
            start: f64::from(start.to_f32()),
            end: f64::from(end.to_f32()),
            step: f64::from(step.to_f32()),
        });
    }
    if let Some([start, end, step]) = (&bounds as &dyn Any).downcast_ref::<[Bf16; 3]>() {
        return Ok(Values::Real {
            start: f64::from(start.to_f32()),
            end: f64::from(end.to_f32()),
            step: f64::from(step.to_f32()),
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
