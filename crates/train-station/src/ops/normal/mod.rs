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
    /// F32 normal samples from an immutable, explicit key. Zero scale rounds `loc` to F32.
    ///
    /// See [`GeneratorState`] for stream advancement and replay. Shape and distribution
    /// errors occur before creating an output. Normal overflow rounds to F32 infinity.
    /// Replay is bitwise within the same target/libm build across shapes and worker teams;
    /// transcendental functions do not promise bitwise identity across platforms.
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

    /// Floating or complex output with explicit dtype and optional device placement. Parameters
    /// use [`Distribution`]'s F64 precision. Each coordinate uses words 0 and 1 of
    /// [`GeneratorState`], the same F64 Box–Muller arithmetic as F32, then one storage
    /// rounding. No extra counters are consumed for F64 or half. Overflow becomes infinity;
    /// replay is bitwise across teams within one target/libm build. For complex output, both
    /// components have mean `loc` and standard deviation `scale / sqrt(2)`, matching the
    /// scalar-mean native overload. The real and imaginary draws use words 0/1 and 2/3 of
    /// each logical element's counter.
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
