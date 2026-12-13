//! Deterministic serial Fisher–Yates over the output lease; O(1) scratch.

#[cfg(test)]
mod tests;

use crate::dtype::{Dtype, NumericKind};
use crate::layout::Layout;
use crate::operation::{OperationIdentity, OperationKey};
use crate::ops::GeneratorState;
use crate::ops::shared::construction::{Construct, construction_operation, invalid};
use crate::ops::shared::random::{bounded, word};
use crate::runtime::RuntimeBuilder;
use crate::{ErrorKind, I64_DTYPE, Tensor, TensorError, TensorOptions};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct RandpermAttributes {
    shape: [usize; 1],
    generator: GeneratorState,
    kind: NumericKind,
}

pub(crate) struct Randperm(RandpermAttributes);
construction_operation!(Randperm, RandpermAttributes, ContentFallible);
impl Construct for Randperm {
    const ID: OperationIdentity = OperationIdentity {
        name: "randperm",
        version: "splitmix-substreams-v1",
    };
    const KERNEL: &'static str = "randperm_cpu";
    const SERIAL: bool = true;
    #[inline]
    fn layout(attributes: &RandpermAttributes) -> (&[usize], &'static Dtype) {
        (&attributes.shape, attributes.kind.dtype())
    }

    fn key(attributes: &RandpermAttributes) -> OperationKey {
        let mut bytes = vec![1];
        bytes.extend(attributes.generator.seed.to_le_bytes());
        bytes.extend(attributes.generator.counter.to_le_bytes());
        bytes.extend((attributes.shape[0] as u64).to_le_bytes());

        if attributes.kind != NumericKind::I64 {
            bytes.push(attributes.kind as u8);
        }

        OperationKey::new(bytes)
    }

    /// # Safety
    /// The `Construction::write` contract: `output` is exclusive packed output, `range` is in
    /// bounds and the attributes passed inference.
    unsafe fn write(
        attributes: &RandpermAttributes,
        output: *mut u8,
        range: (usize, usize),
    ) -> Result<(), TensorError> {
        // SAFETY: inference fixed the matching storage dtype and complete serial partition.
        unsafe { write_kind(attributes, output, range)? };
        Ok(())
    }
}

impl Tensor {
    /// I64 permutation of `0..length` (`torch.randperm`) from an explicit random stream.
    ///
    /// The shuffle is serial and deterministic for a given `generator`, which is not
    /// advanced: the next call starts at `generator.advance(length - 1)`; see [`GeneratorState`].
    /// Each of the `length - 1` shuffle decisions makes at
    /// most 128 unbiased rejection attempts. An empty or single-element permutation consumes
    /// no samples.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if `length` exceeds `i64::MAX` or the sample count overflows the
    /// generator counter. [`ErrorKind::Execution`] if a decision exhausts its retries.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::{GeneratorState, Tensor};
    ///
    /// let order = Tensor::randperm(4, GeneratorState::new(11))?;
    /// let mut values = order.to_vec::<i64>()?;
    /// values.sort_unstable();
    /// assert_eq!(values, [0, 1, 2, 3]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn randperm(length: usize, generator: GeneratorState) -> Result<Self, TensorError> {
        Self::randperm_with(length, generator, TensorOptions::new(&I64_DTYPE))
    }

    /// Permutation with an explicit dtype and optional device placement
    /// (see [`Tensor::randperm`]).
    ///
    /// The dtype is an integer index dtype (`I8`, `U8`, `I16`, `I32` or `I64`) or F16, BF16,
    /// F32 or F64. Every index must fit the dtype as an exact integer. Every dtype shares the
    /// same shuffle decisions.
    ///
    /// # Errors
    ///
    /// As for [`Tensor::randperm`], and [`ErrorKind::Shape`] if the indices do not fit the
    /// dtype. [`ErrorKind::Dtype`] for another dtype. [`ErrorKind::Device`] if the result
    /// cannot be placed on `options.device`.
    pub fn randperm_with(
        length: usize,
        generator: GeneratorState,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        if length > i64::MAX as usize {
            return Err(invalid("randperm indices exceed I64"));
        }

        let kind = perm_target(options.dtype)?;
        if length.saturating_sub(1) > index_limit(kind) {
            return Err(invalid("randperm indices exceed the output dtype"));
        }

        Layout::from_shape(&[length], options.dtype.element_stride())?;
        generator.validate(length.saturating_sub(1))?;
        let tensor = crate::ops::shared::construction::apply(Randperm(RandpermAttributes {
            shape: [length],
            generator,
            kind,
        }))?;

        match options.device {
            Some(device) => tensor.to_device(&device),
            None => Ok(tensor),
        }
    }
}

fn perm_target(dtype: &'static Dtype) -> Result<NumericKind, TensorError> {
    NumericKind::from_identity(dtype.identity())
        .filter(|kind| kind.dtype() == dtype && index_kind(*kind))
        .ok_or_else(|| {
            TensorError::new(
                ErrorKind::Dtype,
                "randperm requires an ATen index dtype or a real float",
            )
        })
}

fn index_kind(kind: NumericKind) -> bool {
    matches!(
        kind,
        NumericKind::I8
            | NumericKind::U8
            | NumericKind::I16
            | NumericKind::I32
            | NumericKind::I64
            | NumericKind::F16
            | NumericKind::Bf16
            | NumericKind::F32
            | NumericKind::F64
    )
}

fn index_limit(kind: NumericKind) -> usize {
    match kind {
        NumericKind::I8 => i8::MAX as usize,
        NumericKind::U8 => u8::MAX as usize,
        NumericKind::I16 => i16::MAX as usize,
        NumericKind::I32 => i32::MAX as usize,
        NumericKind::F16 => 1 << 11,
        NumericKind::Bf16 => 1 << 8,
        NumericKind::F32 => 1 << 24,
        NumericKind::F64 => usize::try_from(1u64 << 53).unwrap_or(usize::MAX),
        _ => i64::MAX as usize,
    }
}

/// # Safety
/// `output` is exclusive packed storage of `attributes.kind` and every index fits that dtype.
unsafe fn write_kind(
    attributes: &RandpermAttributes,
    output: *mut u8,
    range: (usize, usize),
) -> Result<(), TensorError> {
    // SAFETY: the caller owns the complete serial partition of the validated dtype.
    unsafe {
        match attributes.kind {
            NumericKind::I8 => shuffle(
                attributes.generator,
                (output.cast::<i8>(), range),
                |index| index as i8,
            ),
            NumericKind::U8 => shuffle(
                attributes.generator,
                (output.cast::<u8>(), range),
                |index| index as u8,
            ),
            NumericKind::I16 => shuffle(
                attributes.generator,
                (output.cast::<i16>(), range),
                |index| index as i16,
            ),
            NumericKind::I32 => shuffle(
                attributes.generator,
                (output.cast::<i32>(), range),
                |index| index as i32,
            ),
            NumericKind::I64 => shuffle(
                attributes.generator,
                (output.cast::<i64>(), range),
                |index| index as i64,
            ),
            NumericKind::F32 => shuffle(
                attributes.generator,
                (output.cast::<f32>(), range),
                |index| index as f32,
            ),
            NumericKind::F64 => shuffle(
                attributes.generator,
                (output.cast::<f64>(), range),
                |index| index as f64,
            ),
            NumericKind::F16 => shuffle(
                attributes.generator,
                (output.cast::<crate::F16>(), range),
                |index| crate::F16::from_f32(index as f32),
            ),
            NumericKind::Bf16 => shuffle(
                attributes.generator,
                (output.cast::<crate::Bf16>(), range),
                |index| crate::Bf16::from_f32(index as f32),
            ),
            _ => unreachable!("validated randperm output"),
        }
    }
}

/// # Safety
/// `output` is an exclusive packed allocation for the complete serial range; `T` is the
/// validated output dtype and every index is representable in it.
unsafe fn shuffle<T>(
    generator: GeneratorState,
    (output, range): (*mut T, (usize, usize)),
    value: impl Fn(usize) -> T,
) -> Result<(), TensorError> {
    for index in range.0..range.1 {
        // SAFETY: exclusive packed output, serial complete partition. The caller chooses
        // the index conversion for the validated storage type.
        unsafe { output.add(index).write(value(index)) };
    }

    for decision in 0..range.1.saturating_sub(1) {
        let last = range.1 - 1 - decision;
        let other = bounded((last + 1) as u64, |retry| word(generator, decision, retry))? as usize;

        // SAFETY: both indices lie in the initialized output; swap handles equal pointers.
        unsafe { std::ptr::swap(output.add(last), output.add(other)) };
    }

    Ok(())
}

pub(crate) fn install_randperm(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::construction::install::<Randperm>(builder)
}
