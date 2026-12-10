//! Packed and strided `pow` tangent walks. Lane bodies, no libm.

use crate::dtype::F32_DTYPE;
use crate::error::TensorError;
use crate::kernel::{
    KernelCall, KernelConfiguration, KernelInput, KernelOutput, partition_contiguous,
};
use crate::ops::pow::body::{pow_base_tangent, pow_exponent_tangent};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::drivers::run::mask_tail;
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{F32x4, F32x8, F32x16};
use crate::ops::shared::simd::Isa;

pub(super) fn execute(isa: Option<Isa>, call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();

    let inputs = [
        call.inputs()[0],
        call.inputs()[1],
        call.inputs()[2],
        call.inputs()[3],
    ];
    let packed = inputs.iter().all(|input| {
        let layout = input.spec().layout;
        layout.is_contiguous()
            && layout.shape() == call.outputs()[0].spec().layout.shape()
            && layout.element_stride() == F32_DTYPE.element_stride()
    });

    let configuration = call.configuration().unwrap_or(KernelConfiguration::OPAQUE);
    let workers = configuration.workers().max(1) as usize;
    let numel = call.outputs()[0].spec().layout.numel();
    let masked = mask_tail(isa, configuration.tail());

    if packed && numel == 0 {
        return Ok(());
    }
    if packed && workers > 1 {
        let span = {
            let outputs = call.outputs();
            TangentSpan::from_inputs(inputs, [outputs[0].as_mut_ptr(), outputs[1].as_mut_ptr()])
        };

        call.run_ranked(workers, |rank| {
            if rank >= workers {
                return;
            }
            let (start, end) = partition_contiguous(numel, rank, workers);
            write_range(isa, span, (start, end, masked));
        })?;

        return Ok(());
    }
    if packed {
        let span = {
            let outputs = call.outputs();
            TangentSpan::from_inputs(inputs, [outputs[0].as_mut_ptr(), outputs[1].as_mut_ptr()])
        };

        write_range(isa, span, (0, numel, masked));
        return Ok(());
    }

    write_strided(inputs, call.outputs());
    Ok(())
}

#[derive(Clone, Copy)]
struct TangentSpan {
    seed: *const f32,
    base: *const f32,
    exponent: *const f32,
    result: *const f32,
    base_grad: *mut f32,
    exponent_grad: *mut f32,
}

// SAFETY: each rank writes a disjoint pair of output partitions. Inputs are immutable.
unsafe impl Send for TangentSpan {}
// SAFETY: each rank writes a disjoint pair of output partitions. Inputs are immutable.
unsafe impl Sync for TangentSpan {}

impl TangentSpan {
    fn from_inputs(inputs: [KernelInput<'_>; 4], outputs: [*mut u8; 2]) -> Self {
        let pointer = |input: KernelInput<'_>| {
            input
                .as_ptr()
                .wrapping_add(input.spec().layout.byte_offset())
                .cast::<f32>()
        };
        Self {
            seed: pointer(inputs[0]),
            base: pointer(inputs[1]),
            exponent: pointer(inputs[2]),
            result: pointer(inputs[3]),
            base_grad: outputs[0].cast(),
            exponent_grad: outputs[1].cast(),
        }
    }
}

fn write_range(isa: Option<Isa>, span: TangentSpan, bounds: (usize, usize, bool)) {
    let (start, end, _) = bounds;
    if start >= end {
        return;
    }

    match isa {
        // SAFETY: the caller built a packed partition and checked SSE2.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Sse) => unsafe { write_sse(span, bounds) },
        // SAFETY: the caller built a packed partition and checked AVX2+FMA.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Avx2) => unsafe { write_avx2(span, bounds) },
        // SAFETY: the caller built a packed partition and checked AVX-512F.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Some(Isa::Avx512) => unsafe { write_avx512(span, bounds) },
        _ => write_lanes::<F32x1>(span, (start, end, false)),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
/// # Safety
///
/// `span` is a packed partition and the host supports SSE2.
unsafe fn write_sse(span: TangentSpan, bounds: (usize, usize, bool)) {
    let (start, end, _) = bounds;
    write_lanes::<F32x4>(span, (start, end, false));
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
/// # Safety
///
/// `span` is a packed partition and the host supports AVX2 and FMA.
unsafe fn write_avx2(span: TangentSpan, bounds: (usize, usize, bool)) {
    write_lanes::<F32x8>(span, bounds);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
/// # Safety
///
/// `span` is a packed partition and the host supports AVX-512F.
unsafe fn write_avx512(span: TangentSpan, bounds: (usize, usize, bool)) {
    write_lanes::<F32x16>(span, bounds);
}

#[inline(always)]
fn write_lanes<L: Lanes>(span: TangentSpan, bounds: (usize, usize, bool)) {
    let (start, end, masked) = bounds;
    let mut index = start;
    let wide_end = start + (end - start) / L::WIDTH * L::WIDTH;
    while index < wide_end {
        // SAFETY: a full vector lies in this disjoint packed partition.
        unsafe { store_full::<L>(span, index) }
        index += L::WIDTH;
    }

    let remaining = end - index;
    if remaining == 0 {
        return;
    }

    if masked && L::WIDTH > 1 {
        let active = L::Mask::first_n(remaining);
        // SAFETY: only the active lanes of this tail are loaded and stored.
        unsafe { store_masked::<L>(span, index, active) }
        return;
    }

    while index < end {
        // SAFETY: the scalar tail index is in the partition.
        unsafe { store_full::<F32x1>(span, index) }
        index += 1;
    }
}

/// # Safety
/// `index` starts a full `L::WIDTH` of initialized inputs and exclusive outputs.
#[inline(always)]
unsafe fn store_full<L: Lanes>(span: TangentSpan, index: usize) {
    // SAFETY: `index` starts a full vector of initialized inputs.
    let sample = unsafe { load_full::<L>(span, index) };
    // SAFETY: this rank exclusively owns both output lanes at `index`.
    unsafe {
        sample.base_grad.store(span.base_grad.add(index));
        sample.exponent_grad.store(span.exponent_grad.add(index));
    }
}

/// # Safety
/// Active lanes at `index` are initialized inputs and exclusive outputs.
#[inline(always)]
unsafe fn store_masked<L: Lanes>(span: TangentSpan, index: usize, active: L::Mask) {
    // SAFETY: active lanes at `index` are initialized inputs.
    let sample = unsafe { load_masked::<L>(span, index, active) };
    // SAFETY: this rank exclusively owns the active output lanes.
    unsafe {
        L::store_masked(sample.base_grad, span.base_grad.add(index), active);
        L::store_masked(sample.exponent_grad, span.exponent_grad.add(index), active);
    }
}

struct Sample<L> {
    base_grad: L,
    exponent_grad: L,
}

/// # Safety
/// `span`'s four inputs are initialized for a full vector of `L` lanes starting at `index`, and the
/// host supports the ISA of `L`.
#[inline(always)]
unsafe fn load_full<L: Lanes>(span: TangentSpan, index: usize) -> Sample<L> {
    // SAFETY: caller proved a full vector of initialized inputs.
    let (seed, base, exponent, result) = unsafe {
        (
            L::load(span.seed.add(index)),
            L::load(span.base.add(index)),
            L::load(span.exponent.add(index)),
            L::load(span.result.add(index)),
        )
    };
    Sample {
        base_grad: pow_base_tangent(seed, base, exponent),
        exponent_grad: pow_exponent_tangent(seed, (base, exponent, result)),
    }
}

/// # Safety
/// `span`'s four inputs are initialized for the active lanes of `active` starting at `index`, and
/// the host supports the ISA of `L`.
#[inline(always)]
unsafe fn load_masked<L: Lanes>(span: TangentSpan, index: usize, active: L::Mask) -> Sample<L> {
    // SAFETY: caller proved the active lanes are initialized inputs.
    let (seed, base, exponent, result) = unsafe {
        (
            L::load_masked(span.seed.add(index), active),
            L::load_masked(span.base.add(index), active),
            L::load_masked(span.exponent.add(index), active),
            L::load_masked(span.result.add(index), active),
        )
    };
    Sample {
        base_grad: pow_base_tangent(seed, base, exponent),
        exponent_grad: pow_exponent_tangent(seed, (base, exponent, result)),
    }
}

fn write_strided(inputs: [KernelInput<'_>; 4], outputs: &mut [KernelOutput<'_>]) {
    let destination = outputs[0].spec().layout;
    if destination.numel() == 0 {
        return;
    }

    let rank = destination.rank();
    let mut inline_coords = [0usize; INLINE_RANK];
    let mut heap_coords;

    let coords = if rank <= INLINE_RANK {
        &mut inline_coords[..rank]
    } else {
        heap_coords = vec![0; rank];
        &mut heap_coords[..]
    };

    let strides = [
        inputs[0].spec().layout.byte_strides(),
        inputs[1].spec().layout.byte_strides(),
        inputs[2].spec().layout.byte_strides(),
        inputs[3].spec().layout.byte_strides(),
    ];

    let mut walk = StridedTangent {
        bases: [
            inputs[0].as_ptr(),
            inputs[1].as_ptr(),
            inputs[2].as_ptr(),
            inputs[3].as_ptr(),
        ],
        offsets: [
            inputs[0].spec().layout.byte_offset(),
            inputs[1].spec().layout.byte_offset(),
            inputs[2].spec().layout.byte_offset(),
            inputs[3].spec().layout.byte_offset(),
        ],
        strides,
        out_base: outputs[0].as_mut_ptr(),
        out_exponent: outputs[1].as_mut_ptr(),
        out_offset: destination.byte_offset(),
        out_strides: destination.byte_strides(),
        coords,
        shape: destination.shape(),
        numel: destination.numel(),
    };

    // SAFETY: shapes match the fresh outputs. Stride 0 repeats an initialized element.
    unsafe { strided_tangents(&mut walk) };
}

struct StridedTangent<'a> {
    bases: [*const u8; 4],
    offsets: [usize; 4],
    strides: [&'a [isize]; 4],
    out_base: *mut u8,
    out_exponent: *mut u8,
    out_offset: usize,
    out_strides: &'a [isize],
    coords: &'a mut [usize],
    shape: &'a [usize],
    numel: usize,
}

/// # Safety
/// Stride rows and `coords` have the output rank. Inputs are initialized F32.
/// Both outputs are exclusive packed storage.
unsafe fn strided_tangents(walk: &mut StridedTangent<'_>) {
    for index in 0..walk.numel {
        // SAFETY: the odometer stays on layout-proven scalar starts.
        unsafe {
            let seed = F32x1::load(walk.bases[0].add(walk.offsets[0]).cast());
            let base = F32x1::load(walk.bases[1].add(walk.offsets[1]).cast());
            let exponent = F32x1::load(walk.bases[2].add(walk.offsets[2]).cast());
            let result = F32x1::load(walk.bases[3].add(walk.offsets[3]).cast());
            pow_base_tangent(seed, base, exponent).store(walk.out_base.add(walk.out_offset).cast());
            pow_exponent_tangent(seed, (base, exponent, result))
                .store(walk.out_exponent.add(walk.out_offset).cast());
        }

        if index + 1 == walk.numel {
            break;
        }
        step(walk);
    }
}

fn step(walk: &mut StridedTangent<'_>) {
    for dim in (0..walk.shape.len()).rev() {
        if walk.coords[dim] + 1 < walk.shape[dim] {
            walk.coords[dim] += 1;
            for lane in 0..4 {
                walk.offsets[lane] =
                    walk.offsets[lane].wrapping_add_signed(walk.strides[lane][dim]);
            }
            walk.out_offset = walk.out_offset.wrapping_add_signed(walk.out_strides[dim]);
            return;
        }

        for lane in 0..4 {
            walk.offsets[lane] = walk.offsets[lane]
                .wrapping_sub((walk.strides[lane][dim] as usize).wrapping_mul(walk.coords[dim]));
        }

        walk.out_offset = walk
            .out_offset
            .wrapping_sub((walk.out_strides[dim] as usize).wrapping_mul(walk.coords[dim]));
        walk.coords[dim] = 0;
    }
}
