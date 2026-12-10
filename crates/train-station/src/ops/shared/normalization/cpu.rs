//! One statistics input pass and direct wide-normalized affine publication.

use crate::TensorError;
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::shared::canonical::{BLOCK_F64, reduce_blocks, strided_block_f64};
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes, WideLanes, WideUnary};
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::shared::online_statistics::moments;
use crate::ops::shared::row_walk::{SyncOut, for_output_rows};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::ReadSpan;

#[derive(Clone, Copy)]
struct Outputs {
    value: *mut u8,
    statistics: *mut u8,
}
// SAFETY: the call joins before both exclusive output allocations can retire.
unsafe impl Send for Outputs {}
// SAFETY: ranks own disjoint rows of both outputs.
unsafe impl Sync for Outputs {}

impl Outputs {
    fn statistics(self, row: usize, (mean, rstd): (f64, f64)) {
        // SAFETY: inference allocated two exclusive F64 slots for this row.
        unsafe {
            self.statistics.cast::<f64>().add(row * 2).write(mean);
            self.statistics.cast::<f64>().add(row * 2 + 1).write(rstd);
        }
    }
}

pub(in crate::ops::shared) fn run(
    attributes: &Normalization,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = ReadSpan::new(call.inputs()[0].as_ptr(), call.inputs()[0].spec().layout);
    let weight = attributes
        .weight
        .then(|| ReadSpan::new(call.inputs()[1].as_ptr(), call.inputs()[1].spec().layout));
    let bias = attributes.bias.then(|| {
        let ordinal = 1 + usize::from(attributes.weight);
        ReadSpan::new(
            call.inputs()[ordinal].as_ptr(),
            call.inputs()[ordinal].spec().layout,
        )
    });

    let rows = call.outputs()[1].spec().layout.shape()[0];
    let outputs = Outputs {
        value: call.outputs()[0].as_mut_ptr(),
        statistics: call.outputs()[1].as_mut_ptr(),
    };

    let extent = attributes.extent;
    let masked = call.configuration().is_some_and(|configuration| {
        configuration.tail() == crate::kernel::TailStrategy::MaskedEdge
    });

    for_output_rows(call, rows, |row| {
        let (mean, variance) = match attributes.kind {
            NormalizationKind::Layer => {
                let statistics = moments(extent, |index| input.get(row * extent + index));
                (statistics.mean(), statistics.variance())
            }
            NormalizationKind::Rms => {
                let squares = reduce_blocks((0, extent.div_ceil(BLOCK_F64)), |block| {
                    strided_block_f64(extent, block, |index| {
                        let value = f64::from(input.get(row * extent + index));
                        value * value
                    })
                });
                (0.0, squares / extent as f64)
            }
        };

        let rstd = 1.0 / (variance + attributes.epsilon()).sqrt();
        outputs.statistics(row, (mean, rstd));

        let affine = Affine {
            input,
            weight,
            bias,
            output: SyncOut::new(outputs.value),
            destination: outputs.value,
            extent,
            mean,
            rstd,
            row,
            masked,
        };

        if input.is_packed()
            && weight.is_none_or(|weight| weight.is_packed())
            && bias.is_none_or(|bias| bias.is_packed())
        {
            packed(affine, isa);
        } else {
            for index in 0..extent {
                let mut value = normalize(input.get(row * extent + index), mean, rstd);
                if let Some(weight) = weight {
                    value *= weight.get(index);
                }
                if let Some(bias) = bias {
                    value += bias.get(index);
                }
                affine
                    .output
                    .store(0, row * extent + index, canonical_nan(value));
            }
        }
    })?;

    Ok(KernelOutcome::Ready)
}

#[inline]
pub(in crate::ops::shared) fn normalize(value: f32, mean: f64, rstd: f64) -> f32 {
    ((f64::from(value) - mean) * rstd) as f32
}

#[inline]
pub(in crate::ops::shared) fn canonical_nan(value: f32) -> f32 {
    if value.is_nan() { f32::NAN } else { value }
}

#[derive(Clone, Copy)]
struct Affine<'a> {
    input: ReadSpan<'a, f32>,
    weight: Option<ReadSpan<'a, f32>>,
    bias: Option<ReadSpan<'a, f32>>,
    output: SyncOut,
    destination: *mut u8,
    extent: usize,
    mean: f64,
    rstd: f64,
    row: usize,
    masked: bool,
}

#[derive(Clone, Copy)]
struct Normalize {
    mean: f64,
    rstd: f64,
}

impl WideUnary for Normalize {
    #[inline(always)]
    fn apply<W: WideLanes>(self, value: W) -> W {
        value.sub(W::splat(self.mean)).mul(W::splat(self.rstd))
    }
}

fn packed(affine: Affine<'_>, isa: Option<Isa>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match isa {
        // SAFETY: the registered specialist's supports and feature guard proved the ISA.
        Some(Isa::Avx512) => return unsafe { avx512(affine) },
        // SAFETY: the registered specialist's supports and feature guard proved the ISA.
        Some(Isa::Avx2) => return unsafe { avx2(affine) },
        // SAFETY: the registered specialist's supports and feature guard proved the ISA.
        Some(Isa::Sse) => return unsafe { sse(affine) },
        None => (),
    }
    let _ = isa;
    // SAFETY: packed spans cover the row and scalar execution needs no optional ISA.
    unsafe { affine_row::<F32x1>(affine) }
}

/// # Safety
/// `affine` addresses an initialized packed input row, any weight and bias spans, and an exclusive
/// output row of `affine.extent` elements at row `affine.row`; the host supports the ISA of `L`.
#[inline(always)]
unsafe fn affine_row<L: Lanes>(affine: Affine<'_>) {
    let input = affine.input.pointer_at(affine.row * affine.extent);
    let body = Normalize {
        mean: affine.mean,
        rstd: affine.rstd,
    };

    let mut index = 0;
    while index + L::WIDTH <= affine.extent {
        // SAFETY: the packed source and optional parameter spans cover this whole vector.
        let mut value = unsafe { L::load(input.add(index)) }.map_wide(body);
        if let Some(weight) = affine.weight {
            // SAFETY: the parameter's checked normalized extent covers this vector.
            value = value.mul(unsafe { L::load(weight.pointer_at(index)) });
        }
        if let Some(bias) = affine.bias {
            // SAFETY: the parameter's checked normalized extent covers this vector.
            value = value.add(unsafe { L::load(bias.pointer_at(index)) });
        }

        value = L::select(value.cmpeq(value), value, L::splat(f32::NAN));
        // SAFETY: this row owns the complete vector in the packed F32 destination.
        unsafe {
            value.store(
                affine
                    .destination
                    .cast::<f32>()
                    .add(affine.row * affine.extent + index),
            )
        };

        index += L::WIDTH;
    }

    if affine.masked && index < affine.extent {
        let mask = L::Mask::first_n(affine.extent - index);
        // SAFETY: the mask admits exactly the initialized remaining source elements.
        let mut value = unsafe { L::load_masked(input.add(index), mask) }.map_wide(body);
        if let Some(weight) = affine.weight {
            // SAFETY: normalized parameter extent covers every active tail lane.
            value = value.mul(unsafe { L::load_masked(weight.pointer_at(index), mask) });
        }
        if let Some(bias) = affine.bias {
            // SAFETY: normalized parameter extent covers every active tail lane.
            value = value.add(unsafe { L::load_masked(bias.pointer_at(index), mask) });
        }

        value = L::select(value.cmpeq(value), value, L::splat(f32::NAN));
        // SAFETY: the exact remaining mask writes only this row's exclusive destination.
        unsafe {
            value.store_masked(
                affine
                    .destination
                    .cast::<f32>()
                    .add(affine.row * affine.extent + index),
                mask,
            )
        };

        return;
    }

    for index in index..affine.extent {
        let mut value = normalize(
            affine.input.get(affine.row * affine.extent + index),
            affine.mean,
            affine.rstd,
        );

        if let Some(weight) = affine.weight {
            value *= weight.get(index);
        }
        if let Some(bias) = affine.bias {
            value += bias.get(index);
        }

        affine
            .output
            .store(0, affine.row * affine.extent + index, canonical_nan(value));
    }
}

/// # Safety
/// The host supports SSE2.
/// `affine` satisfies the contract of `affine_row`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse(affine: Affine<'_>) {
    // SAFETY: caller proved SSE2 and packed row/affine spans.
    unsafe { affine_row::<crate::ops::shared::lanes::F32x4>(affine) }
}

/// # Safety
/// The host supports AVX2.
/// `affine` satisfies the contract of `affine_row`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2(affine: Affine<'_>) {
    // SAFETY: caller proved AVX2 and packed row/affine spans.
    unsafe { affine_row::<crate::ops::shared::lanes::F32x8>(affine) }
}

/// # Safety
/// The host supports AVX-512F.
/// `affine` satisfies the contract of `affine_row`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512(affine: Affine<'_>) {
    // SAFETY: caller proved AVX-512F and packed row/affine spans.
    unsafe { affine_row::<crate::ops::shared::lanes::F32x16>(affine) }
}
