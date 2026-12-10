//! Uniform sample bodies: the scalar reference and AVX2 counter-block lanes. A lane writes the
//! same bits as the scalar body for the same sample indices; the scalar body also finishes the
//! tail a lane body leaves.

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

/// Shift of the F32 unit interval: the high 24 bits over 2^24.
const F32_SHIFT: u32 = 40;
/// The F32 unit interval, shared by the scalar and lane bodies.
const F32_UNIT: f64 = 1.0 / 16777216.0;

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
            crate::ops::uniform::kernels::complex::uniform(attributes, partition);
        } else if dtype == &F64_DTYPE {
            fill_f64(attributes, partition.cast(), lane);
        } else if dtype == &F16_DTYPE {
            fill_half::<F16>(attributes, partition.cast(), lane);
        } else if dtype == &BF16_DTYPE {
            fill_half::<Bf16>(attributes, partition.cast(), lane);
        } else {
            fill_f32(attributes, partition.cast(), lane);
        }
    }
}

/// # Safety
/// As [`fill`], with F32 storage.
unsafe fn fill_f32(attributes: &SamplingAttributes, partition: Partition<f32>, lane: Lane) {
    let remaining = match lane {
        Lane::Scalar => partition,
        #[cfg(target_arch = "x86_64")]
        Lane::Avx2 => {
            // SAFETY: `Lane::Avx2` exists only after AVX2 detection; the partition is exclusive.
            let next = unsafe { avx2_f32(attributes, partition) };
            partition.resume(next)
        }
    };
    // SAFETY: the remaining indices lie inside the exclusive partition.
    unsafe { scalar_f32(attributes, remaining) }
}

/// # Safety
/// As [`fill`], with F32 storage.
unsafe fn scalar_f32(attributes: &SamplingAttributes, partition: Partition<f32>) {
    let random = &attributes.random;
    let distribution = random.distribution;

    for index in partition.start..partition.end {
        let value = if distribution.scale == 0.0 {
            distribution.loc as f32
        } else {
            let unit = (word(random.generator, index, 0) >> F32_SHIFT) as f64 * F32_UNIT;
            let mut value = (distribution.loc + distribution.scale * unit) as f32;
            // Rounding must not publish the excluded upper endpoint. Comparing the
            // difference handles a width smaller than an ULP at a large location.
            if f64::from(value) - distribution.loc >= distribution.scale {
                value = value.next_down().max(distribution.loc as f32);
            }
            value
        };

        // SAFETY: exclusive packed F32 partition admitted by the constructor kernel.
        unsafe {
            partition.elements.add(index).write(value);
        }
    }
}

/// Writes whole blocks of four samples and returns the first index left to the scalar body.
/// A zero width writes nothing: the scalar body publishes the location.
///
/// # Safety
/// AVX2 is present and `partition` is an exclusive in-bounds F32 partition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_f32(attributes: &SamplingAttributes, partition: Partition<f32>) -> usize {
    let random = &attributes.random;
    let location = random.distribution.loc;
    let width = random.distribution.scale;
    if width == 0.0 {
        return partition.start;
    }

    let mixer = avx2::mixer();
    let mut origins = avx2::origins(Stream::new(random.generator), partition.start);
    let location_lanes = arch::_mm256_set1_pd(location);
    let width_lanes = arch::_mm256_set1_pd(width);
    let mut index = partition.start;
    while index + LANES <= partition.end {
        let unit = avx2::unit_interval(avx2::finalize(origins, mixer), F32_SHIFT);
        let wide = arch::_mm256_add_pd(location_lanes, arch::_mm256_mul_pd(width_lanes, unit));
        let value = arch::_mm256_cvtpd_ps(wide);
        let excess = arch::_mm256_cmp_pd::<{ arch::_CMP_GE_OQ }>(
            arch::_mm256_sub_pd(arch::_mm256_cvtps_pd(value), location_lanes),
            width_lanes,
        );

        // SAFETY: four exclusive F32 slots start at `index`.
        unsafe {
            arch::_mm_storeu_ps(partition.elements.add(index), value);
        }

        // The rounded sample reached the excluded endpoint: step below it, as the scalar body does.
        let repairs = arch::_mm256_movemask_pd(excess);
        if repairs != 0 {
            for lane in 0..LANES {
                if repairs & (1 << lane) != 0 {
                    // SAFETY: lane `lane` of this block was stored just above.
                    unsafe {
                        let slot = partition.elements.add(index + lane);
                        slot.write(slot.read().next_down().max(random.distribution.loc as f32));
                    }
                }
            }
        }

        origins = avx2::next_block(origins);
        index += LANES;
    }

    index
}

/// The rounded interval of a half-open sample range for a stored element type.
struct Interval<T> {
    location: f64,
    width: f64,
    lower: T,
    upper: T,
    repaired: T,
}

impl<T: Sample> Interval<T> {
    #[inline]
    fn new(attributes: &SamplingAttributes) -> Self {
        let random = &attributes.random;
        let location = random.distribution.loc;
        let width = random.distribution.scale;
        let lower = T::rounded(location);
        let upper = T::rounded(location + width);
        let below = upper.next_down();
        let repaired = if below.widened() > lower.widened() {
            below
        } else {
            lower
        };

        Self {
            location,
            width,
            lower,
            upper,
            repaired,
        }
    }

    /// Rounds `raw` to storage and replaces a sample that reached the excluded upper endpoint.
    #[inline]
    fn finish(&self, raw: f64) -> T {
        let value = T::rounded(raw);
        if value.widened() >= self.upper.widened() {
            self.repaired
        } else {
            value
        }
    }
}

/// # Safety
/// As [`fill`], with F64 storage.
unsafe fn fill_f64(attributes: &SamplingAttributes, partition: Partition<f64>, lane: Lane) {
    let remaining = match lane {
        Lane::Scalar => partition,
        #[cfg(target_arch = "x86_64")]
        Lane::Avx2 => {
            // SAFETY: `Lane::Avx2` exists only after AVX2 detection; the partition is exclusive.
            let next = unsafe { avx2_f64(attributes, partition) };
            partition.resume(next)
        }
    };
    // SAFETY: the remaining indices lie inside the exclusive partition.
    unsafe { scalar_typed::<f64>(attributes, remaining) }
}

/// # Safety
/// As [`fill`], with `T` storage.
unsafe fn scalar_typed<T: Sample>(attributes: &SamplingAttributes, partition: Partition<T>) {
    let generator = attributes.random.generator;
    let interval = Interval::<T>::new(attributes);
    let divisor = (1u64 << (64 - T::UNIFORM_SHIFT)) as f64;

    for index in partition.start..partition.end {
        let value = if interval.width == 0.0 {
            interval.lower
        } else {
            let unit = (word(generator, index, 0) >> T::UNIFORM_SHIFT) as f64 / divisor;
            interval.finish(interval.location + interval.width * unit)
        };

        // SAFETY: T matches this exclusive initialized-in-full output partition.
        unsafe {
            partition.elements.add(index).write(value);
        }
    }
}

/// # Safety
/// AVX2 is present and `partition` is an exclusive in-bounds F64 partition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_f64(attributes: &SamplingAttributes, partition: Partition<f64>) -> usize {
    let interval = Interval::<f64>::new(attributes);
    if interval.width == 0.0 {
        return partition.start;
    }

    let mixer = avx2::mixer();
    let mut origins = avx2::origins(Stream::new(attributes.random.generator), partition.start);
    let location = arch::_mm256_set1_pd(interval.location);
    let width = arch::_mm256_set1_pd(interval.width);
    let upper = arch::_mm256_set1_pd(interval.upper);
    let repaired = arch::_mm256_set1_pd(interval.repaired);
    let mut index = partition.start;
    while index + LANES <= partition.end {
        let unit = avx2::unit_interval(avx2::finalize(origins, mixer), f64::UNIFORM_SHIFT);
        let raw = arch::_mm256_add_pd(location, arch::_mm256_mul_pd(width, unit));
        let reached = arch::_mm256_cmp_pd::<{ arch::_CMP_GE_OQ }>(raw, upper);
        let value = arch::_mm256_blendv_pd(raw, repaired, reached);

        // SAFETY: four exclusive F64 slots start at `index`.
        unsafe {
            arch::_mm256_storeu_pd(partition.elements.add(index), value);
        }

        origins = avx2::next_block(origins);
        index += LANES;
    }

    index
}

/// # Safety
/// As [`fill`], with half storage `T`.
unsafe fn fill_half<T: Sample>(
    attributes: &SamplingAttributes,
    partition: Partition<T>,
    lane: Lane,
) {
    let remaining = match lane {
        Lane::Scalar => partition,
        #[cfg(target_arch = "x86_64")]
        Lane::Avx2 => {
            // SAFETY: `Lane::Avx2` exists only after AVX2 detection; the partition is exclusive.
            let next = unsafe { avx2_half(attributes, partition) };
            partition.resume(next)
        }
    };
    // SAFETY: the remaining indices lie inside the exclusive partition.
    unsafe { scalar_typed::<T>(attributes, remaining) }
}

/// Half rounding stays scalar so storage bits match `from_f64`; the lanes generate the F64
/// samples that feed it.
///
/// # Safety
/// AVX2 is present and `partition` is an exclusive in-bounds `T` partition.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_half<T: Sample>(attributes: &SamplingAttributes, partition: Partition<T>) -> usize {
    let interval = Interval::<T>::new(attributes);
    if interval.width == 0.0 {
        return partition.start;
    }

    let mixer = avx2::mixer();
    let mut origins = avx2::origins(Stream::new(attributes.random.generator), partition.start);
    let location = arch::_mm256_set1_pd(interval.location);
    let width = arch::_mm256_set1_pd(interval.width);
    let mut raw = [0.0f64; LANES];
    let mut index = partition.start;
    while index + LANES <= partition.end {
        let unit = avx2::unit_interval(avx2::finalize(origins, mixer), T::UNIFORM_SHIFT);
        let wide = arch::_mm256_add_pd(location, arch::_mm256_mul_pd(width, unit));

        // SAFETY: `raw` holds four F64 values.
        unsafe {
            arch::_mm256_storeu_pd(raw.as_mut_ptr(), wide);
        }

        for (offset, &sample) in raw.iter().enumerate() {
            // SAFETY: four exclusive `T` slots start at `index`.
            unsafe {
                partition
                    .elements
                    .add(index + offset)
                    .write(interval.finish(sample));
            }
        }

        origins = avx2::next_block(origins);
        index += LANES;
    }

    index
}
