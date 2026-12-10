//! AVX2 kernels for the counter-keyed samplers.
//!
//! The scalar kernel remains the one constructor installation registers under
//! `*_cpu`. `uniform_cpu_sse`, `normal_cpu_sse` and `randint_cpu_sse` are not
//! registered at `splitmix-substreams-v1`: those identities ran the scalar generator.
//! The scalar and AVX2 identities and sample bits are unchanged.
//! AVX2 writes four counter-keyed samples per register
//! and finishes a partial block in the same scalar generator. AVX-512 is not
//! registered.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, Kernel, KernelCall,
    KernelOutcome, KernelSignature, LiveSpan, cap_workers, elementwise_candidates,
    partition_contiguous,
};
use crate::ops::shared::construction::Construct;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::simd::Isa;
use crate::ops::uniform::kernels::lanes::Lane;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};

/// Exclusive packed output and the lane the admitted schedule selected.
#[derive(Clone, Copy)]
pub(crate) struct SampleFill {
    pub output: *mut u8,
    pub range: (usize, usize),
    pub lane: Lane,
}

/// Body selected by the schedule a sampler kernel admits.
pub(crate) trait SampleBody: Construct {
    /// # Safety
    /// `fill.output` is the exclusive packed output [`Construct::write`] admits,
    /// and `[fill.range.0, fill.range.1)` is in bounds. `fill.lane` is
    /// [`Lane::Scalar`] or [`Lane::from_isa`] of the schedule this kernel admitted.
    unsafe fn fill_body(attributes: &Self::Attributes, fill: SampleFill)
    -> Result<(), TensorError>;
}

/// Register only the AVX2 kernel of `O`, versioned with `O::ID`.
pub(crate) fn register<O: SampleBody>(
    builder: &mut RuntimeBuilder,
    name: &'static str,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        O::ID,
        (name, O::ID.version),
        (Some(Isa::Avx2), PrioritySlot::F32),
        Specialist::<O>(PhantomData),
    )
}

struct Specialist<O>(PhantomData<O>);

#[derive(Clone, Copy)]
struct Destination(*mut u8);

// SAFETY: disjoint partitions are exclusively written; the admitted team joins before return.
unsafe impl Sync for Destination {}

impl Destination {
    #[inline]
    fn ptr(self) -> *mut u8 {
        self.0
    }
}

// SAFETY: `supports` checks the packed output signature and the host feature. Each partition
// initializes every element before Ready; any error prevents publication. The admitted ISA
// selects the sample body, and an AVX2 tail stays on the scalar generator.
unsafe impl<O: SampleBody> Kernel for Specialist<O> {
    type Attributes = O::Attributes;

    fn supports(&self, attributes: &Self::Attributes, signature: KernelSignature<'_>) -> bool {
        let [output] = signature.outputs else {
            return false;
        };

        let (shape, dtype) = O::layout(attributes);

        Isa::Avx2.host_available()
            && signature.inputs.is_empty()
            && output.device == CPU_DEVICE
            && output.dtype == dtype.identity()
            && output.shape() == shape
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.layout.element_stride() == dtype.element_stride()
    }

    fn configurations(
        &self,
        attributes: &Self::Attributes,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let output = query.signature().outputs[0];
        let count = output.layout.numel();
        let width = output.layout.element_stride();
        let bytes = (count as u64).saturating_mul(width as u64);

        let set = elementwise_candidates(ElementwiseSpec {
            isa: IsaLane::Avx2,
            span: LiveSpan::Packed,
            numel: count,
            worker_limit: if O::SERIAL { 1 } else { cap_workers(query) },
            flops_per_element: O::flops(attributes),
            logical_bytes: bytes,
            issued_bytes: bytes,
            cache_bytes: bytes,
            dtype_bytes: width as u16,
            proposal: query.proposal(),
        });

        // The sample body finishes a partial block itself. A masked tail is not implemented.
        set.scalar_cleanup_only()
    }

    fn run(
        &self,
        attributes: &Self::Attributes,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();

        let count = call.outputs()[0].spec().layout.numel();
        let output = Destination(call.outputs()[0].as_mut_ptr());
        let workers = call.configuration().map_or(1, |config| config.workers()) as usize;
        let failed = AtomicBool::new(false);
        let isa = call
            .configuration()
            .map_or(IsaLane::Scalar, |configuration| configuration.isa());

        call.run_ranked(workers, |rank| {
            let range = partition_contiguous(count, rank, workers);
            // SAFETY: the bound team owns disjoint packed output ranges and joins here.
            // `isa` is the schedule this kernel enumerated.
            let written = unsafe {
                O::fill_body(
                    attributes,
                    SampleFill {
                        output: output.ptr(),
                        range,
                        lane: Lane::from_isa(isa),
                    },
                )
            };

            if written.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        })?;

        if failed.load(Ordering::Relaxed) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "random sampling retry budget exhausted",
            ));
        }

        Ok(KernelOutcome::Ready)
    }
}
