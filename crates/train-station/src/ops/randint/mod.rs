//! Unbiased integer sampling using deterministic bounded per-sample rejection.

mod fill;
#[cfg(test)]
mod tests;

use crate::dtype::{Dtype, INTEGER_DTYPES, NumericKind};
use crate::layout::Layout;
use crate::operation::{OperationIdentity, OperationKey};
use crate::ops::GeneratorState;
use crate::ops::shared::construction::{Construct, construction_operation, invalid};
use crate::ops::uniform::kernels::lanes::{Lane, Partition};
use crate::ops::uniform::schedule::{SampleBody, SampleFill};
use crate::runtime::RuntimeBuilder;
use crate::{ErrorKind, I64_DTYPE, Tensor, TensorError, TensorOptions};

/// Exclusive upper integer bound. Both endpoints retain their full I64 precision.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct IntegerRange {
    pub(crate) low: i64,
    pub(crate) high: i64,
}

impl IntegerRange {
    #[inline]
    /// Describes `[low, high)`; sampling validates its width and destination dtype.
    pub const fn new(low: i64, high: i64) -> Self {
        Self { low, high }
    }

    #[inline]
    /// Inclusive lower integer bound.
    pub const fn low(self) -> i64 {
        self.low
    }

    #[inline]
    /// Replaces the inclusive lower integer bound.
    pub const fn with_low(mut self, low: i64) -> Self {
        self.low = low;
        self
    }

    #[inline]
    /// Exclusive upper integer bound.
    pub const fn high(self) -> i64 {
        self.high
    }

    #[inline]
    /// Replaces the exclusive upper integer bound.
    pub const fn with_high(mut self, high: i64) -> Self {
        self.high = high;
        self
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RandintAttributes {
    shape: crate::consist::Consist<usize>,
    generator: GeneratorState,
    range: IntegerRange,
    width: u64,
    kind: NumericKind,
}

pub(crate) struct Randint(RandintAttributes);
construction_operation!(Randint, RandintAttributes, ContentFallible);
impl Construct for Randint {
    const ID: OperationIdentity = OperationIdentity {
        name: "randint",
        version: "splitmix-substreams-v1",
    };
    const KERNEL: &'static str = "randint_cpu";

    #[inline]
    fn layout(attributes: &RandintAttributes) -> (&[usize], &'static Dtype) {
        (attributes.shape.as_ref(), attributes.kind.dtype())
    }

    fn key(attributes: &RandintAttributes) -> OperationKey {
        let mut bytes = vec![1];
        bytes.extend(attributes.generator.seed.to_le_bytes());
        bytes.extend(attributes.generator.counter.to_le_bytes());
        bytes.extend(attributes.range.low.to_le_bytes());
        bytes.extend(attributes.range.high.to_le_bytes());

        for &dim in attributes.shape.as_ref() {
            bytes.extend((dim as u64).to_le_bytes());
        }

        if attributes.kind != NumericKind::I64 {
            bytes.push(attributes.kind as u8);
        }

        OperationKey::new(bytes)
    }

    /// # Safety
    /// The `Construct::write` contract, selecting the scalar body.
    unsafe fn write(
        attributes: &RandintAttributes,
        output: *mut u8,
        range: (usize, usize),
    ) -> Result<(), TensorError> {
        // SAFETY: the scalar kernel admits only scalar schedules for this exclusive partition.
        unsafe {
            Self::fill_body(
                attributes,
                SampleFill {
                    output,
                    range,
                    lane: Lane::Scalar,
                },
            )
        }
    }
}

impl SampleBody for Randint {
    /// # Safety
    /// The [`SampleBody::fill_body`] contract.
    unsafe fn fill_body(
        attributes: &RandintAttributes,
        fill: SampleFill,
    ) -> Result<(), TensorError> {
        // SAFETY: the partition is exclusive packed storage of the validated integer dtype.
        unsafe {
            fill::fill(
                attributes,
                Partition::new(fill.output, fill.range),
                fill.lane,
            )
        }
    }
}

impl Tensor {
    /// I64 samples uniformly in `[low, high)`; retries are bounded to 128 per sample.
    /// Exhaustion returns an execution error and publishes no partial output.
    /// See [`GeneratorState`] for the counter allocation recipe.
    pub fn randint(
        shape: &[usize],
        generator: GeneratorState,
        range: IntegerRange,
    ) -> Result<Self, TensorError> {
        Self::randint_with(shape, generator, range, TensorOptions::new(&I64_DTYPE))
    }

    /// Uniform samples in Bool, any built-in integer dtype, or F16, BF16, F32 or F64.
    /// Bounds retain I64 precision; `low` and `high - 1` must fit the output dtype
    /// (a float must hold both endpoints as exact integers), including for empty outputs.
    /// Dtypes share the same sample coordinates and values.
    /// Retries and counter reservation follow [`Self::randint`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the constructor retains shape, key, range and output options"
    )]
    pub fn randint_with(
        shape: &[usize],
        generator: GeneratorState,
        range: IntegerRange,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        if range.low >= range.high {
            return Err(invalid("randint requires low < high"));
        }

        let kind = sample_target(options.dtype)?;
        let (minimum, maximum) = sample_bounds(kind);
        if i128::from(range.low) < minimum || i128::from(range.high) - 1 > maximum {
            return Err(invalid("randint bounds exceed output dtype"));
        }

        let layout = Layout::from_shape(shape, options.dtype.element_stride())?;
        generator.validate(layout.numel())?;
        let width = (i128::from(range.high) - i128::from(range.low)) as u64;

        let tensor = crate::ops::shared::construction::apply(Randint(RandintAttributes {
            shape: shape.iter().copied().collect(),
            generator,
            range,
            width,
            kind,
        }))?;

        match options.device {
            Some(device) => tensor.to_device(&device),
            None => Ok(tensor),
        }
    }
}

fn sample_target(dtype: &'static Dtype) -> Result<NumericKind, TensorError> {
    NumericKind::from_identity(dtype.identity())
        .filter(|kind| kind.dtype() == dtype && is_sample(*kind))
        .ok_or_else(|| {
            TensorError::new(
                ErrorKind::Dtype,
                "randint requires a bool, integer or real floating dtype",
            )
        })
}

/// Bool, integers and real floats that encode integer samples.
fn is_sample(kind: NumericKind) -> bool {
    is_integer(kind)
        || matches!(
            kind,
            NumericKind::Bool
                | NumericKind::F16
                | NumericKind::Bf16
                | NumericKind::F32
                | NumericKind::F64
        )
}

/// The ten built-in integers, which exclude Bool, floating and complex kinds.
fn is_integer(kind: NumericKind) -> bool {
    INTEGER_DTYPES.contains(&kind.dtype().identity())
}

fn sample_bounds(kind: NumericKind) -> (i128, i128) {
    let exact = match kind {
        NumericKind::Bool => return (0, 1),
        NumericKind::F16 => 1i128 << 11,
        NumericKind::Bf16 => 1i128 << 8,
        NumericKind::F32 => 1i128 << 24,
        NumericKind::F64 => 1i128 << 53,
        _ => return integer_bounds(kind),
    };
    (-exact, exact)
}

fn integer_bounds(kind: NumericKind) -> (i128, i128) {
    match kind {
        NumericKind::I128 => (i128::MIN, i128::MAX),
        NumericKind::U128 => (0, i128::MAX),
        _ if kind.signed() => (
            -(1i128 << (kind.bits() - 1)),
            (1i128 << (kind.bits() - 1)) - 1,
        ),
        _ => (0, (1i128 << kind.bits()) - 1),
    }
}

pub(crate) fn install_randint(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::construction::install::<Randint>(builder)?;
    crate::ops::uniform::schedule::register::<Randint>(builder, "randint_cpu_avx2")
}
