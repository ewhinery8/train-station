//! CPU kernels for packed contiguous materialization: the F32 and F64 kernels
//! ([`CopyKernel`]) and the Bool, integer, software-half and complex kernel
//! ([`HostCopyKernel`]) share one width-generic configuration set and run body.

use crate::dtype::{DtypeIdentity, F32_DTYPE, F64_DTYPE};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet,
    ElementwiseSpec, IsaLane, Kernel, KernelCall, KernelConfiguration, KernelOutcome,
    KernelSignature, LiveSpan, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts, cap_workers, elementwise_candidates, partition_contiguous,
    signature_access,
};
use crate::ops::copy::{host_width, tile_configurations, tile_isa};
use crate::ops::shared::copy_tiles::{CopyPointers, copy_range, has_register_tiles};
use crate::ops::shared::simd::PackedF32Unary;
use crate::runtime::CPU_DEVICE;

/// Copy kernel for the float element of `WIDTH` bytes (4 is F32, 8 is F64).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct CopyKernel<const WIDTH: usize, const ISA: u8 = 0>;

impl<const WIDTH: usize, const ISA: u8> CopyKernel<WIDTH, ISA> {
    const DTYPE: DtypeIdentity = {
        assert!(WIDTH == 4 || WIDTH == 8);
        if WIDTH == 4 {
            F32_DTYPE.identity()
        } else {
            F64_DTYPE.identity()
        }
    };
}

/// Source bytes that keep the serial schedule: 64 KiB.
const SERIAL_BYTES: usize = 65_536;
/// Source bytes that admit the large teams: 4 MiB.
const TEAM_BYTES: usize = 4 << 20;

/// Copy kernel for Bool, the integer, software-half and complex dtypes: the element width (1, 2,
/// 4, 8 or 16) is read from the layout at run time.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct HostCopyKernel<const ISA: u8 = 0>;

/// Bounded complete schedules of a packed or strided copy of `width`-byte elements.
#[inline(always)]
fn copy_configurations(query: ConfigurationQuery<'_>, width: usize) -> ConfigurationSet {
    let serial_elements = SERIAL_BYTES / width;
    let team_elements = TEAM_BYTES / width;
    let signature = query.signature();
    let input = signature.inputs[0].layout;
    let output = signature.outputs[0].layout;
    let packed = input.is_contiguous()
        && input.element_stride() == width
        && output.element_stride() == width;
    let logical_bytes = (output.numel() as u64).saturating_mul(2 * width as u64);
    let (_, cache_bytes, issued_bytes) = if packed {
        (logical_bytes, logical_bytes, logical_bytes)
    } else {
        signature_access(signature)
    };

    if packed && output.numel() < serial_elements {
        let work = WorkFacts::analytical(
            (0, logical_bytes, issued_bytes, cache_bytes),
            (width as u16, 1, 1),
            false,
        );
        let mut set = ConfigurationSet::EMPTY;
        set.push(KernelConfiguration::OPAQUE.with_work(work));
        return set;
    }

    let base = elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: if packed {
            LiveSpan::Packed
        } else {
            LiveSpan::General
        },
        numel: output.numel(),
        worker_limit: cap_workers(query),
        flops_per_element: 0,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        dtype_bytes: width as u16,
        proposal: query.proposal(),
    });

    if !packed {
        let mut tiled = tile_configurations(query, IsaLane::Scalar);
        for configuration in base.as_slice() {
            tiled.push(*configuration);
        }
        return tiled;
    }

    let limit = query.hardware().map_or(query.worker_limit(), |hardware| {
        query.worker_limit().min(
            hardware
                .physical_core_count()
                .unwrap_or(hardware.logical_processor_count()),
        )
    });

    if limit < 8 && output.numel() >= team_elements {
        return base;
    }

    let mut set = ConfigurationSet::EMPTY;
    for configuration in base.as_slice() {
        set.push(if configuration.workers() == 1 {
            *configuration
        } else {
            configuration.for_force()
        });
    }

    let automatic_team = if limit < 16 { 8 } else { 16 };
    for (workers, name) in [(8, "copy-team8"), (16, "copy-team16"), (24, "copy-team24")] {
        if workers > limit || output.numel() < team_elements {
            continue;
        }

        let work = WorkFacts::analytical(
            (
                0,
                logical_bytes,
                issued_bytes,
                cache_bytes / u64::from(workers) + 64,
            ),
            (width as u16, 1, 1),
            false,
        );

        let configuration = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(name, "1.0.0"),
            resources: ResourceRequirements::new(workers),
            isa: IsaLane::Scalar,
            tail: TailStrategy::ScalarCleanup,
            packing: PackingChoice::Direct,
            traversal: Traversal::PackedElementwise,
            replay: true,
            tiles: (0, 1, 0),
            mr: 0,
            nr: 0,
            partition: PartitionMode::Static,
            work,
        })
        .expect("complete packed copy schedule");

        set.push(if workers == automatic_team {
            configuration
        } else {
            configuration.for_force()
        });
    }

    set
}

// SAFETY: exclusive packed output; logical source starts are initialized view
// encodings; empty layouts write nothing; source and dest storage do not alias.
unsafe impl<const WIDTH: usize, const ISA: u8> Kernel for CopyKernel<WIDTH, ISA> {
    type Attributes = ();

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        if ISA == 0 {
            copy_configurations(query, WIDTH)
        } else {
            tile_configurations(query, tile_isa::<ISA>())
        }
    }

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        inputs.len() == 1
            && outputs.len() == 1
            && (ISA == 0 || has_register_tiles(inputs[0].layout))
            && inputs
                .iter()
                .chain(outputs)
                .all(|spec| spec.dtype == Self::DTYPE && spec.device == CPU_DEVICE)
            && inputs[0].layout.numel() == outputs[0].layout.numel()
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
    }

    fn run(&self, _attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        run_copy(WIDTH, tile_isa::<ISA>(), call)
    }
}

// SAFETY: as for `CopyKernel`; `supports` admits one Bool, integer, half or complex dtype in and
// out, so the element width is the layout's stride.
unsafe impl<const ISA: u8> Kernel for HostCopyKernel<ISA> {
    type Attributes = ();

    fn configurations(&self, _attributes: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
        if ISA == 0 {
            copy_configurations(query, query.signature().inputs[0].layout.element_stride())
        } else {
            tile_configurations(query, tile_isa::<ISA>())
        }
    }

    fn supports(&self, _attributes: &(), signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        inputs.len() == 1
            && outputs.len() == 1
            && (ISA == 0 || has_register_tiles(inputs[0].layout))
            && inputs[0].dtype == outputs[0].dtype
            && host_width(inputs[0].dtype) == Some(inputs[0].layout.element_stride())
            && inputs[0].layout.element_stride() == outputs[0].layout.element_stride()
            && inputs[0].device == CPU_DEVICE
            && outputs[0].device == CPU_DEVICE
            && inputs[0].layout.numel() == outputs[0].layout.numel()
            && outputs[0].layout.is_contiguous()
            && outputs[0].layout.byte_offset() == 0
    }

    fn run(&self, _attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let width = call.inputs()[0].spec().layout_ref().element_stride();
        run_copy(width, tile_isa::<ISA>(), call)
    }
}

/// Copies the source into the packed output: a byte copy for a packed source, the tiled
/// logical walk for any other layout.
#[inline(always)]
pub(in crate::ops) fn run_copy(
    width: usize,
    isa: IsaLane,
    mut call: KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let source = call.inputs()[0];
    let source_spec = source.spec();
    let source_layout = source_spec.layout_ref();

    if source_layout.is_contiguous()
        && source_layout.element_stride() == width
        && call.outputs()[0].spec().layout.element_stride() == width
    {
        return copy_packed(source_layout.numel(), width, &mut call);
    }

    let pointers = CopyPointers {
        source: source.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        width,
    };
    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers()) as usize;

    let copy = |rank| {
        #[allow(clippy::redundant_locals)]
        let pointers = pointers;
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();
        let range = partition_contiguous(source_layout.numel(), rank, workers);
        // SAFETY: realized source and exclusive packed output; the joined ranks
        // own disjoint logical ranges, including partial tile rows.
        unsafe { copy_range(source_layout, pointers, range, isa) };
    };

    if workers == 1 {
        copy(0);
    } else {
        call.run_ranked(workers, copy)?;
    }

    Ok(KernelOutcome::Ready)
}

fn copy_packed(
    numel: usize,
    width: usize,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers()) as usize;
    let source = call.inputs()[0];
    let span = PackedF32Unary::from_input(source, &mut call.outputs()[0]);

    if workers == 1 {
        // Dispatch already binds the exact one-worker placement before invoking
        // the kernel, so a second ranked invocation would repeat that work.
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();
        // SAFETY: initialized packed input and exclusive output cover all bytes;
        // byte copies also admit source offsets that do not align to the element.
        unsafe {
            span.out
                .cast::<u8>()
                .copy_from_nonoverlapping(span.input.cast::<u8>(), numel * width);
        }

        return Ok(KernelOutcome::Ready);
    }

    call.run_ranked(workers, |rank| {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();
        // Capture the Send/Sync span as a unit rather than its raw pointer fields.
        #[allow(clippy::redundant_locals)]
        let span = span;

        let (start, end) = partition_contiguous(numel, rank, workers);
        if start < end {
            // SAFETY: initialized packed source and exclusive packed output;
            // cache-line partitions are disjoint and never touch a padded tail.
            unsafe {
                span.out
                    .cast::<u8>()
                    .add(start * width)
                    .copy_from_nonoverlapping(
                        span.input.cast::<u8>().add(start * width),
                        (end - start) * width,
                    );
            }
        }
    })?;

    Ok(KernelOutcome::Ready)
}
