//! Explicitly keyed real uniform initialization; no gradient edges or ambient RNG.

pub(crate) mod fill;
pub(crate) mod kernels;
pub(crate) mod schedule;
#[cfg(test)]
mod tests;

use crate::dtype::Dtype;
use crate::operation::{OperationIdentity, OperationKey};
use crate::ops::shared::construction::{Construct, construction_operation};
use crate::ops::uniform::kernels::lanes::{Lane, Partition};
use crate::ops::uniform::kernels::typed::{SamplingAttributes, place};
use crate::ops::uniform::schedule::{SampleBody, SampleFill};
use crate::ops::{Distribution, GeneratorState};
use crate::runtime::RuntimeBuilder;
use crate::{F32_DTYPE, Tensor, TensorError, TensorOptions};

pub(crate) struct Uniform(SamplingAttributes);
construction_operation!(Uniform, SamplingAttributes, ContentTotal);
impl Construct for Uniform {
    const ID: OperationIdentity = OperationIdentity {
        name: "uniform",
        version: "splitmix-substreams-v1",
    };
    const KERNEL: &'static str = "uniform_cpu";

    fn flops(_attributes: &Self::Attributes) -> u64 {
        4
    }

    #[inline]
    fn layout(attributes: &SamplingAttributes) -> (&[usize], &'static Dtype) {
        (attributes.random.shape.as_ref(), attributes.dtype)
    }

    fn key(attributes: &SamplingAttributes) -> OperationKey {
        attributes.key()
    }

    /// # Safety
    /// The `Construct::write` contract, selecting the scalar body.
    unsafe fn write(
        attributes: &SamplingAttributes,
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

impl SampleBody for Uniform {
    /// # Safety
    /// The [`SampleBody::fill_body`] contract.
    unsafe fn fill_body(
        attributes: &SamplingAttributes,
        fill: SampleFill,
    ) -> Result<(), TensorError> {
        // SAFETY: inference fixed the storage dtype and the caller owns the partition.
        unsafe {
            fill::fill(
                attributes,
                Partition::new(fill.output, fill.range),
                fill.lane,
            );
        }

        Ok(())
    }
}

impl Tensor {
    /// F32 uniform samples from an immutable, explicit key. Zero scale rounds `loc` to F32.
    ///
    /// See [`GeneratorState`] for stream advancement and replay. Shape and distribution
    /// errors occur before creating an output. Positive width excludes the upper endpoint after F32 rounding.
    pub fn uniform(
        shape: &[usize],
        generator: GeneratorState,
        distribution: Distribution,
    ) -> Result<Self, TensorError> {
        Self::uniform_with(
            shape,
            generator,
            distribution,
            TensorOptions::new(&F32_DTYPE),
        )
    }

    /// Floating or complex output with explicit dtype and optional device placement. Parameters
    /// use [`Distribution`]'s F64 precision. Half stores round directly from F64.
    /// F64 uses word 0's high 53 bits divided by 2^53; half uses its high 24 bits divided
    /// by 2^24. Every dtype reserves one counter per element; shapes and teams do not affect
    /// coordinates. Bounds round to the output dtype; positive widths exclude the rounded
    /// upper endpoint. An interval whose rounded bounds coincide produces that bound.
    /// Complex components independently sample that interval using words 0 and 1 of each
    /// logical element's counter, with component precision matching the complex dtype.
    #[allow(
        clippy::too_many_arguments,
        reason = "the public constructor retains shape, key, distribution and output options"
    )]
    pub fn uniform_with(
        shape: &[usize],
        generator: GeneratorState,
        distribution: Distribution,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        let tensor = crate::ops::shared::construction::apply(Uniform(SamplingAttributes::new(
            shape,
            generator,
            (distribution, true, options.dtype),
        )?))?;

        place(tensor, options)
    }
}

pub(crate) fn install_uniform(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::construction::install::<Uniform>(builder)?;
    schedule::register::<Uniform>(builder, "uniform_cpu_avx2")
}
