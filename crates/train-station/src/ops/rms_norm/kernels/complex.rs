//! Two live-input passes: canonical complex square sum, then weighted publication.

use crate::dtype::{C64, C128, Complex, DtypeIdentity};
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    Kernel, KernelCall, KernelConfiguration, KernelOutcome, KernelSignature, PackingChoice,
    PartitionMode, ResourceRequirements, TailStrategy, Traversal, WorkFacts, cap_workers,
    signature_access,
};
use crate::operation::{
    InferredOutputs, OperationIdentity, TensorSpec, shape::normalization_shape,
};
use crate::ops::{
    shared::drivers::register::{PrioritySlot, register_cpu_kernel},
    shared::normalization::Normalization,
    shared::simd::Isa,
    shared::span::ReadSpan,
};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{ErrorKind, RuntimeBuilder, TensorError};

#[inline]
pub(in crate::ops::rms_norm) fn is_complex(dtype: DtypeIdentity) -> bool {
    dtype == crate::C64_DTYPE.identity() || dtype == crate::C128_DTYPE.identity()
}

pub(in crate::ops::rms_norm) fn infer(
    attributes: &Normalization,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    if inputs.len() != 1 + usize::from(attributes.weight) {
        return Err(TensorError::shape("RMS normalization operand arity"));
    }

    let input = inputs[0];
    let bytes = if input.dtype == crate::C64_DTYPE.identity() {
        8
    } else {
        16
    };

    if !is_complex(input.dtype)
        || inputs
            .iter()
            .any(|operand| operand.dtype != input.dtype || operand.layout.element_stride() != bytes)
    {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            "complex RMS normalization requires matching complex operands",
        ));
    }

    if inputs.iter().any(|operand| operand.device != CPU_DEVICE) {
        return Err(TensorError::new(
            ErrorKind::Device,
            "RMS normalization requires CPU operands",
        ));
    }

    normalization_shape(
        input.shape(),
        attributes.shape.as_slice(),
        inputs[1..].iter().map(|input| input.shape()),
    )?;

    let rows = if input.layout.numel() == 0 {
        0
    } else {
        input.layout.numel() / attributes.extent
    };

    Ok(InferredOutputs::two(
        TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), bytes)?,
            CPU_DEVICE,
        ),
        TensorSpec::new(input.dtype, Layout::from_shape(&[rows], bytes)?, CPU_DEVICE),
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ComplexKernel(Option<Isa>);

// SAFETY: supports proves native complex spans and exclusive dense outputs. Rows join before publication.
unsafe impl Kernel for ComplexKernel {
    type Attributes = Normalization;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(&self, attributes: &Normalization, signature: KernelSignature<'_>) -> bool {
        let Some(input) = signature.inputs.first() else {
            return false;
        };

        let bytes = if input.dtype == crate::C64_DTYPE.identity() {
            8
        } else {
            16
        };

        let rows = if input.layout.numel() == 0 {
            0
        } else {
            input.layout.numel() / attributes.extent.max(1)
        };

        Isa::optional_available(self.0)
            && is_complex(input.dtype)
            && signature.inputs.len() == 1 + usize::from(attributes.weight)
            && signature.inputs.iter().all(|operand| {
                operand.dtype == input.dtype
                    && operand.device == CPU_DEVICE
                    && operand.layout.element_stride() == bytes
            })
            && normalization_shape(
                input.shape(),
                attributes.shape.as_slice(),
                signature.inputs[1..].iter().map(|input| input.shape()),
            )
            .is_ok()
            && signature.outputs.len() == 2
            && signature.outputs[0].shape() == input.shape()
            && signature.outputs[1].shape() == [rows]
            && signature.outputs.iter().all(|output| {
                output.dtype == input.dtype
                    && output.device == CPU_DEVICE
                    && output.layout.element_stride() == bytes
                    && output.layout.is_contiguous()
                    && output.layout.byte_offset() == 0
            })
    }

    fn configurations(
        &self,
        attributes: &Normalization,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let signature = query.signature();
        let (logical, cache, _) = signature_access(signature);
        let rows = signature.outputs[1].layout.numel();
        let count = signature.inputs[0].layout.numel();
        let bytes = signature.inputs[0].layout.element_stride() as u64;
        let arithmetic_bytes = if self.0.is_some() { bytes / 2 } else { bytes };
        let lane = self.0.map_or(IsaLane::Scalar, Isa::lane);
        let width = lane.lanes(arithmetic_bytes as usize) as u16;
        let issued = (count as u64)
            .saturating_mul(bytes * (3 + u64::from(attributes.weight)))
            .saturating_add(rows as u64 * bytes);
        let limit = cap_workers(query)
            .min(rows.min(u32::MAX as usize) as u32)
            .max(1);

        let mut result = ConfigurationSet::EMPTY;
        for workers in [1, 2, 4].into_iter().filter(|workers| *workers <= limit) {
            let name = match workers {
                1 => "rms-complex-serial",
                2 => "rms-complex-team2",
                _ => "rms-complex-team4",
            };
            let configuration = KernelConfiguration::try_new(ConfigurationParts {
                identity: ConfigurationIdentity::new(name, "1.0.0"),
                resources: ResourceRequirements::new(workers),
                isa: lane,
                tail: TailStrategy::ScalarCleanup,
                packing: PackingChoice::Direct,
                traversal: Traversal::StridedDirect,
                replay: true,
                tiles: (0, 1, 0),
                mr: 0,
                nr: 0,
                partition: PartitionMode::Static,
                work: WorkFacts::analytical(
                    (
                        (count as u64).saturating_mul(16 + 6 * u64::from(attributes.weight)),
                        logical,
                        issued,
                        cache,
                    ),
                    (arithmetic_bytes as u16, width, width),
                    false,
                ),
            })
            .expect("fixed complex RMS schedule");

            let configuration =
                if self.0.is_some() || (workers > 1 && issued < 64 * 1024 * u64::from(workers)) {
                    configuration.for_force()
                } else {
                    configuration
                };
            let _ = result.push(configuration);
        }

        result
    }

    fn run(
        &self,
        attributes: &Normalization,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype == crate::C64_DTYPE.identity() {
            run::<C64>(attributes, self.0, &mut call)?;
        } else {
            run::<C128>(attributes, self.0, &mut call)?;
        }
        Ok(KernelOutcome::Ready)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::rms_norm) struct Output(pub *mut u8);
// SAFETY: sharing the pointer does not dereference it; each row/weight coordinate has one writer.
unsafe impl Sync for Output {}
impl Output {
    #[inline]
    pub(in crate::ops::rms_norm) fn store<C: Complex>(self, index: usize, value: C) {
        // SAFETY: the driver proves this native output index is in its exclusive checked span.
        unsafe { self.0.cast::<C>().add(index).write(value) };
    }
}

trait ForwardComplex: Complex {
    fn sum(isa: Option<Isa>, count: usize, load: impl FnMut(usize) -> Self) -> Self;
}

macro_rules! forward_complex {
    ($complex:ty) => {
        impl ForwardComplex for $complex {
            fn sum(isa: Option<Isa>, count: usize, mut load: impl FnMut(usize) -> Self) -> Self {
                if isa.is_none() {
                    return Self::reduce(count, load);
                }

                let (real, imaginary) =
                    crate::ops::layer_norm::vector::pair_isa(isa, count, |index| {
                        let value = load(index);
                        (value.re, value.im)
                    });
                Self::new(real, imaginary)
            }
        }
    };
}
forward_complex!(C64);
forward_complex!(C128);

fn run<C: ForwardComplex>(
    attributes: &Normalization,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    let input = ReadSpan::<C>::new(call.inputs()[0].as_ptr(), call.inputs()[0].spec().layout);
    let weight = attributes
        .weight
        .then(|| ReadSpan::<C>::new(call.inputs()[1].as_ptr(), call.inputs()[1].spec().layout));
    let output = Output(call.outputs()[0].as_mut_ptr());
    let statistics = Output(call.outputs()[1].as_mut_ptr());
    let rows = call.outputs()[1].spec().layout.numel();
    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        for row in (rank..rows).step_by(workers) {
            let sum = C::sum(isa, attributes.extent, |index| {
                let value = input.get(row * attributes.extent + index);
                value * value
            });
            let mean = sum
                .div_real(attributes.extent as f64)
                .add_real(attributes.epsilon());
            let inverse = C::from_parts(1.0, 0.0).quotient(mean.sqrt_native());
            statistics.store(row, inverse);

            for index in 0..attributes.extent {
                let mut value = input.get(row * attributes.extent + index) * inverse;
                if let Some(weight) = weight {
                    value = value * weight.get(index);
                }
                output.store(row * attributes.extent + index, value);
            }
        }
    })
}

pub(in crate::ops::rms_norm) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    for (name, isa) in [
        ("rms_norm_complex_cpu_scalar", None),
        ("rms_norm_complex_cpu_sse", Some(Isa::Sse)),
        ("rms_norm_complex_cpu_avx2", Some(Isa::Avx2)),
        ("rms_norm_complex_cpu_avx512", Some(Isa::Avx512)),
    ] {
        register_cpu_kernel(
            builder,
            OperationIdentity {
                name: "rms_norm",
                version: "1.0.0",
            },
            (name, "1.0.0"),
            (isa, PrioritySlot::Integral),
            ComplexKernel(isa),
        )?;
    }
    Ok(())
}
