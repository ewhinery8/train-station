//! CPU kernel of the numeric cast: block conversions from [`super::table`] over a packed
//! destination.
//!
//! A packed source is split across a team in element ranges; any other source layout is
//! gathered, in logical order, into a stack block and converted serially. A flagged block is
//! rescanned for its first offender and the lowest index over all workers is reported, so the
//! error does not depend on the worker count; a failing call publishes nothing.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::numeric_simd;
use super::table::{Entry, entry};
use crate::dtype::NumericKind;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, Kernel, KernelCall, KernelConfiguration,
    KernelOutcome, KernelSignature, LiveSpan, cap_workers, elementwise_candidates,
    partition_contiguous, signature_access,
};
use crate::layout::{Layout, visit_logical_offsets};
use crate::ops::cast::mode::{CastMode, CastPlan};
use crate::ops::shared::drivers::launch::{indexed_failure, note_fail};
use crate::ops::shared::drivers::run::isa_lane;
use crate::ops::shared::simd::Isa;
use crate::runtime::CPU_DEVICE;

/// Elements converted per block: 1024 sixteen-byte elements are a 16 KiB stack gather buffer.
const BLOCK: usize = 1024;

/// Numeric cast kernel: portable table (0), SSE2 (1), or AVX2 with optional F16C (2).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct NumericCastKernel<const ISA: u8 = 0>;

impl<const ISA: u8> NumericCastKernel<ISA> {
    const ISA_TAG: Option<Isa> = match ISA {
        0 => None,
        1 => Some(Isa::Sse),
        2 => Some(Isa::Avx2),
        _ => panic!("numeric cast ISA tag is 0..=2"),
    };

    fn conversion(source: NumericKind, plan: CastPlan) -> Option<Entry> {
        if ISA == 0 {
            entry(source, plan).copied()
        } else {
            numeric_simd::entry(source, plan, ISA)
        }
    }
}

/// The conversion of one call and the lowest failing index recorded so far.
#[derive(Clone, Copy)]
struct Job<'a> {
    conversion: &'a Entry,
    first: &'a AtomicUsize,
}

/// Source and destination bases for the ranked workers.
#[derive(Clone, Copy)]
struct Ends {
    source: *const u8,
    destination: *mut u8,
}

// SAFETY: workers join before the leases drop and write disjoint destination ranges.
unsafe impl Send for Ends {}
// SAFETY: workers only read the source and write disjoint destination ranges.
unsafe impl Sync for Ends {}

const fn failure_label(mode: CastMode) -> &'static str {
    match mode {
        CastMode::Exact => "exact cast: value is not representable in the target dtype",
        CastMode::Truncate => "truncating cast: value is out of the target dtype's range",
        CastMode::Saturate => "saturating cast failed",
    }
}

// SAFETY: `supports` admits one input and one packed fresh output of a pair the table
// converts, with equal element counts; the output is exclusively written; a content failure
// leaves the output unpublished. Specialist bodies require a host-gated ISA, including F16C.
unsafe impl<const ISA: u8> Kernel for NumericCastKernel<ISA> {
    type Attributes = usize;

    fn supports(&self, attributes: &usize, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let plan = CastPlan::unpack(*attributes);
        let [input] = inputs else {
            return false;
        };
        let [output] = outputs else {
            return false;
        };
        let Some(source) = NumericKind::from_identity(input.dtype) else {
            return false;
        };

        Isa::optional_available(Self::ISA_TAG)
            && Self::conversion(source, plan).is_some()
            && output.dtype == plan.target.dtype().identity()
            && input.device == CPU_DEVICE
            && output.device == CPU_DEVICE
            && input.layout.element_stride() == source.dtype().element_stride()
            && output.layout.element_stride() == plan.target.dtype().element_stride()
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && input.shape() == output.shape()
    }

    fn configurations(
        &self,
        _attributes: &usize,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let signature = query.signature();
        let input = signature.inputs[0].layout;
        let output = signature.outputs[0].layout;
        let (_, cache_bytes, issued_bytes) = signature_access(signature);
        let widths = (input.element_stride(), output.element_stride());
        // The wider side sets the lane count the work model charges.
        let dtype_bytes = widths.0.max(widths.1) as u16;

        elementwise_candidates(ElementwiseSpec {
            isa: isa_lane(Self::ISA_TAG),
            span: if input.is_contiguous() {
                LiveSpan::Packed
            } else {
                LiveSpan::General
            },
            numel: input.numel(),
            worker_limit: cap_workers(query),
            flops_per_element: 1,
            logical_bytes: (input.numel() as u64).saturating_mul((widths.0 + widths.1) as u64),
            issued_bytes,
            cache_bytes,
            dtype_bytes,
            proposal: query.proposal(),
        })
        .scalar_cleanup_only()
    }

    fn run(
        &self,
        attributes: &usize,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        #[cfg(test)]
        crate::runtime::note_numeric_affinity();

        let plan = CastPlan::unpack(*attributes);
        let source = call.inputs()[0];
        let layout = source.spec().layout;
        let numel = layout.numel();

        if numel == 0 {
            return Ok(KernelOutcome::Ready);
        }

        let kind = NumericKind::from_identity(source.spec().dtype)
            .expect("supports admitted a built-in source");
        let conversion = Self::conversion(kind, plan).expect("supports admitted a conversion");
        let widths = (
            layout.element_stride(),
            plan.target.dtype().element_stride(),
        );

        let destination = call.outputs()[0].as_mut_ptr();
        let first = AtomicUsize::new(usize::MAX);
        let job = Job {
            conversion: &conversion,
            first: &first,
        };

        if layout.is_contiguous() {
            let workers = call
                .configuration()
                .unwrap_or(KernelConfiguration::OPAQUE)
                .workers()
                .max(1) as usize;

            let ends = Ends {
                source: source.as_ptr().wrapping_add(layout.byte_offset()),
                destination,
            };

            call.run_ranked(workers, |rank| {
                // Capture the whole Sync pair (disjoint field capture would not be Sync).
                #[allow(clippy::redundant_locals)]
                let ends = ends;
                let (start, end) = partition_contiguous(numel, rank, workers);
                // SAFETY: ranks own disjoint `[start, end)` ranges of the initialized source
                // and the exclusive destination.
                unsafe { convert_range(job, (ends, widths), (start, end)) };
            })?;
        } else {
            // SAFETY: every logical offset is a layout-proven initialized source element; the
            // destination is an exclusive packed buffer of `numel` elements.
            unsafe {
                convert_walk(job, (source.as_ptr(), layout), (destination, widths.1));
            }
        }

        match first.load(Ordering::Relaxed) {
            usize::MAX => Ok(KernelOutcome::Ready),
            index => Err(indexed_failure(failure_label(plan.mode), index)),
        }
    }
}

/// Converts elements `start..end` block by block; stops at the first flagged block after
/// recording its first offender, or when a lower index already failed.
///
/// # Safety
/// `ends` address initialized source elements and exclusive destination slots for `start..end`
/// at `widths` bytes per element.
unsafe fn convert_range(job: Job<'_>, bases: (Ends, (usize, usize)), range: (usize, usize)) {
    let Job { conversion, first } = job;
    let (ends, (source_width, destination_width)) = bases;
    let (mut at, end) = range;
    while at < end {
        if first.load(Ordering::Relaxed) < at {
            return;
        }

        let count = BLOCK.min(end - at);
        let source = ends.source.wrapping_add(at * source_width);

        // SAFETY: forwarded from the caller; the block lies inside `start..end`.
        let flagged = unsafe {
            (conversion.block)(source, ends.destination.add(at * destination_width), count)
        };

        if flagged {
            let locate = conversion.locate.expect("only a fallible conversion flags");
            // SAFETY: `source` addresses `count` initialized elements.
            note_fail(first, at + unsafe { locate(source, count) });
            return;
        }

        at += count;
    }
}

/// Serial conversion of a strided or offset source: gathers up to [`BLOCK`] logical elements
/// into a stack block, then converts the block.
///
/// # Safety
/// Every offset of `layout` addresses an initialized source element behind `source`;
/// `destination` holds `layout.numel()` exclusive slots of `destination_width` bytes.
unsafe fn convert_walk(job: Job<'_>, input: (*const u8, &Layout), output: (*mut u8, usize)) {
    // SAFETY: forwarded from the caller for the matching element type.
    unsafe {
        match input.1.element_stride() {
            1 => walk_typed::<u8>(job, input, output),
            2 => walk_typed::<u16>(job, input, output),
            4 => walk_typed::<u32>(job, input, output),
            8 => walk_typed::<u64>(job, input, output),
            16 => walk_typed::<u128>(job, input, output),
            _ => unreachable!("built-in element widths are 1, 2, 4, 8 and 16"),
        }
    }
}

/// # Safety
/// As [`convert_walk`] for `size_of::<Item>()` equal to the source element width.
unsafe fn walk_typed<Item: Copy>(
    job: Job<'_>,
    input: (*const u8, &Layout),
    output: (*mut u8, usize),
) {
    let Job { conversion, first } = job;
    let (source, layout) = input;
    let (destination, destination_width) = output;
    let numel = layout.numel();
    let mut gathered = MaybeUninit::<[Item; BLOCK]>::uninit();
    let block = gathered.as_mut_ptr().cast::<Item>();
    let (mut filled, mut done, mut failed) = (0usize, 0usize, false);

    visit_logical_offsets(layout, |offset| {
        if failed {
            return;
        }

        // SAFETY: `offset` starts an initialized element; `filled < BLOCK` leaves a free slot.
        unsafe {
            block
                .add(filled)
                .write(source.add(offset).cast::<Item>().read_unaligned())
        };
        filled += 1;

        if filled == BLOCK || done + filled == numel {
            // SAFETY: the block holds `filled` initialized elements and the destination slots
            // `done..done + filled` are inside the packed output.
            let flagged = unsafe {
                (conversion.block)(
                    block.cast(),
                    destination.add(done * destination_width),
                    filled,
                )
            };
            if flagged {
                let locate = conversion.locate.expect("only a fallible conversion flags");
                // SAFETY: the block holds `filled` initialized elements.
                note_fail(first, done + unsafe { locate(block.cast(), filled) });
                failed = true;
            }

            done += filled;
            filled = 0;
        }
    });
}
