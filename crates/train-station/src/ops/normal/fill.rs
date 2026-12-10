//! Normal sample bodies: the scalar reference and AVX2 counter-block lanes.
//!
//! Box–Muller needs `ln` and `cos`, and the stream is defined by the platform libm results,
//! so the lane body keeps those two calls scalar and vectorizes everything around them: word
//! generation, integer-to-F64 conversion, the square root and the affine map. IEEE `sqrt`,
//! multiply and add are correctly rounded in every lane, so the bits match the scalar body.

use crate::ops::GeneratorState;
use crate::ops::shared::random::word;
use crate::ops::uniform::kernels::lanes::{Lane, Partition};
use crate::ops::uniform::kernels::typed::{Sample, SamplingAttributes};
use crate::{BF16_DTYPE, Bf16, C64_DTYPE, C128_DTYPE, F16, F16_DTYPE, F64_DTYPE};

#[cfg(target_arch = "x86_64")]
use crate::ops::shared::arch;
#[cfg(target_arch = "x86_64")]
use crate::ops::uniform::kernels::lanes::Stream;
#[cfg(target_arch = "x86_64")]
use crate::ops::uniform::kernels::{avx2, avx2::LANES};

/// Samples per lane batch: eight registers of four, small enough to stay in L1.
#[cfg(target_arch = "x86_64")]
const BATCH: usize = 32;

/// Storage element of a normal sample: one rounding from the F64 value.
pub(crate) trait Storage: Copy {
    fn narrow(value: f64) -> Self;
}

impl Storage for f32 {
    #[inline]
    fn narrow(value: f64) -> Self {
        value as f32
    }
}

impl Storage for f64 {
    #[inline]
    fn narrow(value: f64) -> Self {
        value
    }
}

impl Storage for F16 {
    #[inline]
    fn narrow(value: f64) -> Self {
        Self::rounded(value)
    }
}

impl Storage for Bf16 {
    #[inline]
    fn narrow(value: f64) -> Self {
        Self::rounded(value)
    }
}

/// Fills `partition` with samples of `attributes.dtype`.
///
/// # Safety
/// `partition` is an exclusive in-bounds packed partition of storage for `attributes.dtype`,
/// and `lane` was produced by [`Lane::from_isa`] or the unit tests.
pub(crate) unsafe fn fill(attributes: &SamplingAttributes, partition: Partition<u8>, lane: Lane) {
    let dtype = attributes.dtype;
    // SAFETY: inference fixed the storage dtype; the caller owns the partition exclusively.
    unsafe {
        if dtype == &C64_DTYPE || dtype == &C128_DTYPE {
            crate::ops::uniform::kernels::complex::normal(attributes, partition);
        } else if dtype == &F64_DTYPE {
            fill_typed::<f64>(attributes, partition.cast(), lane);
        } else if dtype == &F16_DTYPE {
            fill_typed::<F16>(attributes, partition.cast(), lane);
        } else if dtype == &BF16_DTYPE {
            fill_typed::<Bf16>(attributes, partition.cast(), lane);
        } else {
            fill_typed::<f32>(attributes, partition.cast(), lane);
        }
    }
}

/// # Safety
/// As [`fill`], with `T` storage.
unsafe fn fill_typed<T: Storage>(
    attributes: &SamplingAttributes,
    partition: Partition<T>,
    lane: Lane,
) {
    match lane {
        Lane::Scalar => {
            // SAFETY: the caller owns the partition exclusively.
            unsafe { scalar(attributes, partition) }
        }
        #[cfg(target_arch = "x86_64")]
        Lane::Avx2 => {
            // A zero scale publishes the location without drawing any word.
            if attributes.random.distribution.scale == 0.0 {
                // SAFETY: the caller owns the partition exclusively.
                unsafe { scalar(attributes, partition) }
            } else {
                // SAFETY: `Lane::Avx2` exists only after AVX2 detection.
                unsafe { avx2_batches(attributes, partition) }
            }
        }
    }
}

/// Standard normal deviate of sample `index`: Box–Muller on words 0 and 1.
#[inline]
fn standard(generator: GeneratorState, index: usize) -> f64 {
    let first = ((word(generator, index, 0) >> 11) + 1) as f64 * (1.0 / 9007199254740992.0);
    let angle =
        (word(generator, index, 1) >> 11) as f64 * (std::f64::consts::TAU / 9007199254740992.0);

    (-2.0 * first.ln()).sqrt() * angle.cos()
}

/// # Safety
/// As [`fill`], with `T` storage.
unsafe fn scalar<T: Storage>(attributes: &SamplingAttributes, partition: Partition<T>) {
    let random = &attributes.random;
    let location = random.distribution.loc;
    let scale = random.distribution.scale;

    for index in partition.start..partition.end {
        let value = if scale == 0.0 {
            location
        } else {
            location + scale * standard(random.generator, index)
        };

        // SAFETY: T matches this exclusive initialized-in-full output partition.
        unsafe {
            partition.elements.add(index).write(T::narrow(value));
        }
    }
}

/// Scratch for one batch: Box–Muller operands, then their transcendental results, then samples.
#[cfg(target_arch = "x86_64")]
struct Batch {
    first: [f64; BATCH],
    angle: [f64; BATCH],
    value: [f64; BATCH],
}

/// Affine map of a standard deviate.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Affine {
    location: f64,
    scale: f64,
}

/// Writes every sample of `partition` in batches of up to 32.
///
/// # Safety
/// AVX2 is present and `partition` is an exclusive in-bounds `T` partition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_batches<T: Storage>(attributes: &SamplingAttributes, partition: Partition<T>) {
    let random = &attributes.random;
    let affine = Affine {
        location: random.distribution.loc,
        scale: random.distribution.scale,
    };
    let stream = Stream::new(random.generator);
    let mut batch = Batch {
        first: [0.0; BATCH],
        angle: [0.0; BATCH],
        value: [0.0; BATCH],
    };
    let mut index = partition.start;
    while index < partition.end {
        let count = (partition.end - index).min(BATCH);
        let blocks = count.div_ceil(LANES);

        draw(&mut batch, avx2::origins(stream, index), blocks);
        evaluate(&mut batch, count);
        combine(&mut batch, blocks, affine);

        for (offset, &value) in batch.value[..count].iter().enumerate() {
            // SAFETY: `index + offset` is below `partition.end`.
            unsafe {
                partition
                    .elements
                    .add(index + offset)
                    .write(T::narrow(value));
            }
        }

        index += count;
    }
}

/// Converts the words of `blocks` blocks of four samples into `first` in `(0, 1]` and `angle`
/// in `[0, TAU)`. The last block may run past the batch's samples; those lanes are ignored.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn draw(batch: &mut Batch, mut origins: arch::__m256i, blocks: usize) {
    let mixer = avx2::mixer();
    let first_scale = arch::_mm256_set1_pd(1.0 / 9007199254740992.0);
    let angle_scale = arch::_mm256_set1_pd(std::f64::consts::TAU / 9007199254740992.0);
    let one = arch::_mm256_set1_epi64x(1);
    let (first_blocks, _) = batch.first.as_chunks_mut::<LANES>();
    let (angle_blocks, _) = batch.angle.as_chunks_mut::<LANES>();
    let slots = first_blocks.iter_mut().zip(angle_blocks.iter_mut());

    for (first_slot, angle_slot) in slots.take(blocks) {
        let first_words = avx2::finalize(origins, mixer);
        let angle_words = avx2::finalize(avx2::next_substream(origins), mixer);

        // Word 0 maps to (0, 1] so the logarithm is finite; word 1 maps to [0, TAU).
        let first_integers =
            arch::_mm256_add_epi64(arch::_mm256_srli_epi64::<11>(first_words), one);
        let angle_integers = arch::_mm256_srli_epi64::<11>(angle_words);
        let first = arch::_mm256_mul_pd(avx2::unsigned_to_f64(first_integers), first_scale);
        let angle = arch::_mm256_mul_pd(avx2::unsigned_to_f64(angle_integers), angle_scale);

        // SAFETY: each slot holds exactly four F64 values.
        unsafe {
            arch::_mm256_storeu_pd(first_slot.as_mut_ptr(), first);
            arch::_mm256_storeu_pd(angle_slot.as_mut_ptr(), angle);
        }

        origins = avx2::next_block(origins);
    }
}

/// Replaces the first `count` operands with `ln(first)` and `cos(angle)` through the same libm
/// calls as the scalar body.
#[cfg(target_arch = "x86_64")]
fn evaluate(batch: &mut Batch, count: usize) {
    let operands = batch.first[..count]
        .iter_mut()
        .zip(batch.angle[..count].iter_mut());
    for (first, angle) in operands {
        *first = first.ln();
        *angle = angle.cos();
    }
}

/// `location + scale * (sqrt(-2 * ln) * cos)` for `blocks` blocks of four samples.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn combine(batch: &mut Batch, blocks: usize, affine: Affine) {
    let minus_two = arch::_mm256_set1_pd(-2.0);
    let location = arch::_mm256_set1_pd(affine.location);
    let scale = arch::_mm256_set1_pd(affine.scale);
    let (value_blocks, _) = batch.value.as_chunks_mut::<LANES>();
    let (logarithm_blocks, _) = batch.first.as_chunks::<LANES>();
    let (cosine_blocks, _) = batch.angle.as_chunks::<LANES>();
    let slots = value_blocks
        .iter_mut()
        .zip(logarithm_blocks)
        .zip(cosine_blocks);

    for ((value_slot, logarithm_slot), cosine_slot) in slots.take(blocks) {
        // SAFETY: each slot holds exactly four F64 values.
        let (logarithm, cosine) = unsafe {
            (
                arch::_mm256_loadu_pd(logarithm_slot.as_ptr()),
                arch::_mm256_loadu_pd(cosine_slot.as_ptr()),
            )
        };

        let radius = arch::_mm256_sqrt_pd(arch::_mm256_mul_pd(minus_two, logarithm));
        let standard = arch::_mm256_mul_pd(radius, cosine);
        let value = arch::_mm256_add_pd(location, arch::_mm256_mul_pd(scale, standard));

        // SAFETY: the value slot holds exactly four F64 values.
        unsafe {
            arch::_mm256_storeu_pd(value_slot.as_mut_ptr(), value);
        }
    }
}
