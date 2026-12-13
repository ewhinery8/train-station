//! Explicitly keyed real normal initialization; no gradient edges or ambient RNG.

pub(crate) mod fill;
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

pub(crate) struct Normal(SamplingAttributes);
construction_operation!(Normal, SamplingAttributes, ContentTotal);
impl Construct for Normal {
    const ID: OperationIdentity = OperationIdentity {
        name: "normal",
        version: "splitmix-substreams-v1",
    };
    const KERNEL: &'static str = "normal_cpu";

    fn flops(_attributes: &Self::Attributes) -> u64 {
        6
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

impl SampleBody for Normal {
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
    /// F32 normal samples with mean `loc` and standard deviation `scale` from an explicit
    /// random stream (`torch.normal`).
    ///
    /// Sampling does not advance `generator`; [`GeneratorState::take`] returns a key and moves
    /// past the counters the call reserves. See [`GeneratorState`] for counter allocation and
    /// replay. A zero scale rounds `loc` to F32, and overflow rounds to infinity. Replay is
    /// bitwise across shapes and worker teams within one target and libm build; it is not
    /// guaranteed across platforms. Errors occur before any output is created.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for a non-finite `loc`, a negative or
    /// non-finite `scale`, an invalid shape, or a sample count that overflows the generator
    /// counter.
    ///
    /// # Examples
    ///
    /// ```
    /// use train_station::{Distribution, GeneratorState, Tensor};
    ///
    /// let mut generator = GeneratorState::new(7);
    /// let standard = Distribution::normal(0.0, 1.0);
    /// let noise = Tensor::normal(&[2, 3], generator.take(&[2, 3])?, standard)?;
    /// assert_eq!(noise.shape(), &[2, 3]);
    /// # Ok::<(), train_station::TensorError>(())
    /// ```
    pub fn normal(
        shape: &[usize],
        generator: GeneratorState,
        distribution: Distribution,
    ) -> Result<Self, TensorError> {
        Self::normal_with(
            shape,
            generator,
            distribution,
            TensorOptions::new(&F32_DTYPE),
        )
    }

    /// Normal samples with an explicit dtype and optional device placement
    /// (see [`Tensor::normal`]).
    ///
    /// The output is floating or complex. The distribution parameters keep F64 precision, and
    /// samples are computed in F64 and rounded once to the output dtype, so F64 and half
    /// outputs consume no more counters than F32. Overflow becomes infinity. For a complex
    /// dtype, both components have mean `loc` and standard deviation `scale / sqrt(2)`, and
    /// both are drawn from the element's one counter.
    ///
    /// # Errors
    ///
    /// As for [`Tensor::normal`]. [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if `options.dtype`
    /// is not floating or complex. [`ErrorKind::Device`](crate::ErrorKind::Device) if the result
    /// cannot be placed on `options.device`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the public constructor retains shape, key, distribution and output options"
    )]
    pub fn normal_with(
        shape: &[usize],
        generator: GeneratorState,
        distribution: Distribution,
        options: TensorOptions,
    ) -> Result<Self, TensorError> {
        let tensor = crate::ops::shared::construction::apply(Normal(SamplingAttributes::new(
            shape,
            generator,
            (distribution, false, options.dtype),
        )?))?;
        place(tensor, options)
    }
}

pub(crate) fn install_normal(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    crate::ops::shared::construction::install::<Normal>(builder)?;
    crate::ops::uniform::schedule::register::<Normal>(builder, "normal_cpu_avx2")
}
