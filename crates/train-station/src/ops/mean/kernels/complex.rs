//! Complex means: canonical component sums, with division fused into the output store.

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::execution::Value;
use crate::gradtrack::SavedValue;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, LiveSpan, cap_workers,
    elementwise_candidates, signature_access,
};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::{
    shared::adjoint::schedule::{checkout_for, publish_checked},
    shared::canonical::logical_offset,
    shared::reduction::{ReduceOptions, Reduction, broadcast_cotangent},
};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

pub(crate) fn infer(
    input: &TensorSpec<&Layout>,
    options: &ReduceOptions,
) -> Result<InferredOutputs, TensorError> {
    crate::ops::shared::reduction::family::require_cpu(input, "complex reduction")?;
    let plan = Reduction::prepare(input.shape(), options)?;
    crate::ops::shared::reduction::family::reduced_output(
        &plan,
        crate::ops::shared::complex::dtype(input.dtype).expect("complex input"),
    )
}

pub(crate) fn supports(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    crate::ops::shared::complex::supports(signature, 1)
        && Reduction::prepare(signature.inputs[0].shape(), options)
            .is_ok_and(|plan| plan.output_shape() == signature.outputs[0].shape())
}

pub(crate) fn configurations(query: ConfigurationQuery<'_>, product: bool) -> ConfigurationSet {
    let signature = query.signature();
    let output = signature.outputs[0].layout;
    let (logical, cache, issued) = signature_access(signature);

    elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: if signature.inputs[0].layout.is_contiguous() {
            LiveSpan::Packed
        } else {
            LiveSpan::General
        },
        numel: output.numel(),
        worker_limit: cap_workers(query).min(output.numel().clamp(1, u32::MAX as usize) as u32),
        flops_per_element: (if product { 6u64 } else { 2u64 }).saturating_mul(
            signature.inputs[0]
                .layout
                .numel()
                .div_ceil(output.numel().max(1)) as u64,
        ),
        logical_bytes: logical,
        issued_bytes: issued,
        cache_bytes: cache,
        dtype_bytes: output.element_stride() as u16,
        proposal: query.proposal(),
    })
}

/// Portable canonical component-sum kernel for complex means.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MeanComplexCpuKernel;

// SAFETY: supports proves native complex input, normalized axes, and fresh packed output.
unsafe impl Kernel for MeanComplexCpuKernel {
    type Attributes = ReduceOptions;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
        supports(options, signature)
    }

    fn configurations(&self, _: &ReduceOptions, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, false)
    }

    fn run(
        &self,
        options: &ReduceOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let plan = Reduction::prepare(call.inputs()[0].spec().shape(), options)?;

        if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
            run::<C64>(&mut call, &plan)?;
        } else {
            run::<C128>(&mut call, &plan)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

fn run<C: Complex>(call: &mut KernelCall<'_>, plan: &Reduction) -> Result<(), TensorError> {
    map_rows(call, plan, |row| {
        divide_by_extent(
            C::reduce(row.extent(), |step| row.load::<C>(step)),
            row.extent(),
        )
    })
}

#[inline]
fn divide_by_extent<C: Complex>(value: C, extent: usize) -> C {
    let divisor = extent as f64;
    let (real, imaginary) = value.parts();

    if real.is_finite() && imaginary.is_finite() {
        value.div_real(divisor)
    } else {
        // LibTorch's complex division makes the zero cross terms observable here.
        value.quotient(C::from_parts(divisor, 0.0))
    }
}

struct Job<'a> {
    source: *const u8,
    output: *mut u8,
    layout: &'a Layout,
    plan: &'a Reduction,
}

// SAFETY: the call retains both leases until all ranks join.
unsafe impl Send for Job<'_> {}
// SAFETY: ranks read immutable input and write disjoint packed output rows.
unsafe impl Sync for Job<'_> {}

pub(crate) struct Row<'a> {
    job: &'a Job<'a>,
    index: usize,
}

impl Row<'_> {
    #[inline]
    pub(crate) fn extent(&self) -> usize {
        self.job.plan.reduced_extent()
    }

    #[inline]
    pub(crate) fn load<C: Complex>(&self, step: usize) -> C {
        let offset = self
            .job
            .plan
            .element_offset(self.job.layout, (self.index, step));
        // SAFETY: supports establishes native complex storage and step is in the reduced row.
        unsafe { self.job.source.add(offset).cast::<C>().read_unaligned() }
    }
}

pub(crate) fn map_rows<C: Complex>(
    call: &mut KernelCall<'_>,
    plan: &Reduction,
    reduce: impl Fn(&Row<'_>) -> C + Sync,
) -> Result<(), TensorError> {
    let input = call.inputs()[0];
    let job = Job {
        source: input.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        layout: input.spec().layout,
        plan,
    };

    // Rows stay whole, so worker count cannot change their arithmetic tree.
    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        let job = &job;
        for index in
            rank * plan.output_count() / workers..(rank + 1) * plan.output_count() / workers
        {
            let value = reduce(&Row { job, index });
            // SAFETY: this rank owns this packed output row, and supports proved the width.
            unsafe { job.output.cast::<C>().add(index).write(value) };
        }
    })
}

pub(in crate::ops::mean) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: crate::ops::mean::MEAN,
            identity: KernelIdentity {
                name: "mean_complex_cpu",
                version: "1.0.0",
            },
            priority: 901,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        MeanComplexCpuKernel,
    )
}

pub(in crate::ops::mean) fn vjp(
    cotangent: &Tensor,
    saved: &SavedValue,
    options: &ReduceOptions,
) -> Result<Tensor, TensorError> {
    let plan = Reduction::prepare(saved.layout().shape(), options)?;
    let scaled = if saved.dtype() == C64_DTYPE.identity() {
        scale::<C64>(cotangent, plan.reduced_extent())?
    } else {
        scale::<C128>(cotangent, plan.reduced_extent())?
    };

    broadcast_cotangent(&scaled, &plan, saved.layout().shape())
}

fn scale<C: Complex>(cotangent: &Tensor, extent: usize) -> Result<Tensor, TensorError> {
    let runtime = cotangent.value().runtime();
    let mut checked = checkout_for::<C>(runtime, cotangent.shape(), cotangent.value().dtype())?;
    let lease = Value::realize(cotangent.value())?;

    for index in 0..checked.layout.numel() {
        let offset = logical_offset(cotangent.layout(), index);
        // SAFETY: checked owns a packed native-complex output; offset addresses a live seed.
        unsafe {
            let value = lease.as_ptr().add(offset).cast::<C>().read_unaligned();
            checked
                .allocation
                .as_mut_ptr()
                .cast::<C>()
                .add(index)
                .write(divide_by_extent(value, extent));
        }
    }

    Ok(publish_checked(runtime, checked))
}
