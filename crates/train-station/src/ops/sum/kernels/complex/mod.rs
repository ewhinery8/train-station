//! Canonical component-tree complex sums over live layouts.

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, LiveSpan, cap_workers,
    elementwise_candidates, signature_access,
};
use crate::operation::{InferredOutputs, OperationIdentity, TensorSpec};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

pub(in crate::ops::sum) fn infer(
    input: &TensorSpec<&crate::tensor::Layout>,
    options: &ReduceOptions,
) -> Result<InferredOutputs, TensorError> {
    let dtype = crate::ops::shared::complex::dtype(input.dtype).expect("complex inference");

    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            crate::ErrorKind::Device,
            "complex sum requires cpu",
        ));
    }

    let plan = Reduction::prepare(input.shape(), options)?;
    Ok(InferredOutputs::one(TensorSpec::new(
        input.dtype,
        crate::tensor::Layout::from_shape(plan.output_shape(), dtype.width())?,
        CPU_DEVICE,
    )))
}

fn supports(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    crate::ops::shared::complex::supports(signature, 1)
        && Reduction::prepare(signature.inputs[0].shape(), options)
            .is_ok_and(|plan| plan.output_shape() == signature.outputs[0].shape())
}

fn configurations(query: ConfigurationQuery<'_>, vector: bool) -> ConfigurationSet {
    let signature = query.signature();
    let output = signature.outputs[0].layout;
    let (logical, cache, issued) = signature_access(signature);

    // Whole output rows are independent. One full reduction stays on one rank, so
    // no worker-dependent partial tree or falsely reported block team is possible.
    elementwise_candidates(ElementwiseSpec {
        isa: if vector {
            IsaLane::Avx2
        } else {
            IsaLane::Scalar
        },
        span: if vector {
            LiveSpan::Packed
        } else {
            LiveSpan::General
        },
        numel: output.numel(),
        worker_limit: cap_workers(query).min(output.numel().clamp(1, u32::MAX as usize) as u32),
        flops_per_element: 2u64.saturating_mul(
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

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct Full<const VECTOR: bool = false>;
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct Dims<const VECTOR: bool = false>;
// SAFETY: supports proves complex native input and fresh packed scalar output.
unsafe impl<const VECTOR: bool> Kernel for Full<VECTOR> {
    type Attributes = ();
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;
    fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
        supports(&ReduceOptions::all(), signature)
            && (!VECTOR || packed(&ReduceOptions::all(), signature))
    }

    fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, VECTOR)
    }

    fn run(&self, _: &(), mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        run::<VECTOR>(&mut call, &ReduceOptions::all())?;
        Ok(KernelOutcome::Ready)
    }
}
// SAFETY: supports proves normalized axes/output, native input, and fresh packed output.
unsafe impl<const VECTOR: bool> Kernel for Dims<VECTOR> {
    type Attributes = ReduceOptions;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;
    fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
        supports(options, signature) && (!VECTOR || packed(options, signature))
    }

    fn configurations(&self, _: &ReduceOptions, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, VECTOR)
    }

    fn run(
        &self,
        options: &ReduceOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run::<VECTOR>(&mut call, options)?;
        Ok(KernelOutcome::Ready)
    }
}

fn run<const VECTOR: bool>(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
) -> Result<(), TensorError> {
    let plan = Reduction::prepare(call.inputs()[0].spec().shape(), options)?;
    if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
        run_of::<C64, VECTOR>(call, &plan)
    } else {
        run_of::<C128, VECTOR>(call, &plan)
    }
}

struct Job<'a> {
    source: *const u8,
    output: *mut u8,
    layout: &'a crate::tensor::Layout,
    plan: &'a Reduction,
}
// SAFETY: joined jobs borrow immutable source leases and disjoint output rows.
unsafe impl Send for Job<'_> {}
// SAFETY: each rank uniquely owns its output rows until the join.
unsafe impl Sync for Job<'_> {}
fn run_of<C: Complex, const VECTOR: bool>(
    call: &mut KernelCall<'_>,
    plan: &Reduction,
) -> Result<(), TensorError> {
    let input = call.inputs()[0];
    let job = Job {
        source: input.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        layout: input.spec().layout,
        plan,
    };

    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        let job = &job;
        for row in rank * plan.output_count() / workers..(rank + 1) * plan.output_count() / workers
        {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if VECTOR && job.plan.reduced_extent() != 0 {
                let offset = job.plan.element_offset(job.layout, (row, 0));
                // SAFETY: vector eligibility proves a live packed reduced suffix and AVX2.
                unsafe {
                    vector::row(
                        (
                            job.source.add(offset),
                            job.output.cast::<C>().add(row).cast(),
                        ),
                        job.plan.reduced_extent(),
                        size_of::<C>(),
                    );
                }
                continue;
            }

            let value = C::reduce(job.plan.reduced_extent(), |step| {
                let offset = job.plan.element_offset(job.layout, (row, step));
                // SAFETY: normalized reduction coordinates map into initialized input starts.
                unsafe { job.source.add(offset).cast::<C>().read_unaligned() }
            });

            // SAFETY: this rank owns exactly this packed output row.
            unsafe {
                job.output.cast::<C>().add(row).write_unaligned(value);
            }
        }
    })
}

fn spec(operation: OperationIdentity, name: &'static str) -> KernelSpec {
    KernelSpec {
        operation,
        identity: KernelIdentity {
            name,
            version: "1.0.0",
        },
        priority: 901,
        provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
    }
}

pub(in crate::ops::sum) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(spec(crate::ops::sum::SUM, "sum_complex_cpu"), Full::<false>)?;
    builder.register_kernel(
        spec(crate::ops::sum::dims::SUM_DIMS, "sum_dims_complex_cpu"),
        Dims::<false>,
    )?;
    install_vector(builder)
}

fn packed(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    crate::ops::shared::simd::Isa::Avx2.host_available()
        && Reduction::prepare(signature.inputs[0].shape(), options)
            .is_ok_and(|plan| plan.packed_suffix(signature.inputs[0].layout))
}

fn install_vector(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    use crate::ops::shared::simd::{Isa, SpecialistReg, register_specialist};
    let mut full = spec(crate::ops::sum::SUM, "sum_complex_avx2");
    full.priority = 905;
    register_specialist(
        builder,
        SpecialistReg {
            spec: full,
            kernel: Full::<true>,
            feature: Isa::Avx2.feature(),
        },
    )?;

    let mut dims = spec(crate::ops::sum::dims::SUM_DIMS, "sum_dims_complex_avx2");
    dims.priority = 905;
    register_specialist(
        builder,
        SpecialistReg {
            spec: dims,
            kernel: Dims::<true>,
            feature: Isa::Avx2.feature(),
        },
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod vector;
