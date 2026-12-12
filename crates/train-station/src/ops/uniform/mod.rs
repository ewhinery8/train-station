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
    /// F32 uniform samples on `[low, high)` of a [`Distribution::uniform`] from an explicit random
    /// stream (`torch.Tensor.uniform_`).
    ///
    /// Sampling does not advance `generator`; [`GeneratorState::take`] returns a key and moves
    /// past the counters the call reserves. See [`GeneratorState`] for counter allocation and
    /// replay. A positive width excludes the upper endpoint after F32 rounding, and a zero
    /// scale rounds `loc` to F32. Errors occur before any output is created.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for a non-finite `loc`, a negative or
    /// non-finite `scale`, an endpoint that overflows F32, an invalid shape, or a sample count that
    /// overflows the generator counter.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::{Distribution, GeneratorState, Tensor};
    ///
    /// let key = GeneratorState::new(7);
    /// let unit = Distribution::uniform(0.0, 1.0);
    /// let first = Tensor::uniform(&[4], key, unit)?;
    /// let replay = Tensor::uniform(&[4], key, unit)?;
    /// assert_eq!(first.to_vec::<f32>()?, replay.to_vec::<f32>()?);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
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

    /// Uniform samples with an explicit dtype and optional device placement
    /// (see [`Tensor::uniform`]).
    ///
    /// The output is floating or complex. The distribution parameters keep F64 precision, and
    /// half results are rounded directly from F64. Every dtype reserves one counter per
    /// element, and neither the shape nor the worker team changes which counter an element
    /// uses. The bounds round to the output dtype, and a positive width excludes the rounded
    /// upper endpoint; an interval whose rounded bounds coincide produces that bound. For a
    /// complex dtype, the real and imaginary parts sample the interval independently.
    ///
    /// # Errors
    ///
    /// As for [`Tensor::uniform`]. [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if `options.dtype`
    /// is not floating or complex. [`ErrorKind::Device`](crate::ErrorKind::Device) if the result
    /// cannot be placed on `options.device`.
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
