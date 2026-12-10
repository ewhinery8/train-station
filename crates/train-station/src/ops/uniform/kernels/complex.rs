//! Complex samples are written directly as independent component streams, with one counter
//! per logical element. All admitted ISA and team schedules use these same scalar formulas.

use crate::ops::shared::random::word;
use crate::ops::uniform::kernels::lanes::Partition;
use crate::ops::uniform::kernels::typed::SamplingAttributes;
use crate::{C64, C64_DTYPE, C128};

/// # Safety
/// `partition` exclusively covers packed C64 or C128 storage matching `attributes.dtype`.
pub(crate) unsafe fn uniform(attributes: &SamplingAttributes, partition: Partition<u8>) {
    // SAFETY: the caller established the matching exclusive complex destination.
    unsafe { write(attributes, partition, uniform_pair) }
}

/// # Safety
/// `partition` exclusively covers packed C64 or C128 storage matching `attributes.dtype`.
pub(crate) unsafe fn normal(attributes: &SamplingAttributes, partition: Partition<u8>) {
    // SAFETY: the caller established the matching exclusive complex destination.
    unsafe { write(attributes, partition, normal_pair) }
}

/// # Safety
/// As the public module fill functions; `pair` returns two components for one logical index.
unsafe fn write<F: Fn(&SamplingAttributes, usize) -> (f64, f64)>(
    attributes: &SamplingAttributes,
    partition: Partition<u8>,
    pair: F,
) {
    if attributes.dtype == &C64_DTYPE {
        let output = partition.elements.cast::<C64>();
        for index in partition.start..partition.end {
            let (real, imag) = pair(attributes, index);
            // SAFETY: one complete complex element lies in this exclusive partition.
            unsafe { output.add(index).write(C64::new(real as f32, imag as f32)) }
        }
    } else {
        let output = partition.elements.cast::<C128>();
        for index in partition.start..partition.end {
            let (real, imag) = pair(attributes, index);
            // SAFETY: one complete complex element lies in this exclusive partition.
            unsafe { output.add(index).write(C128::new(real, imag)) }
        }
    }
}

fn uniform_pair(attributes: &SamplingAttributes, index: usize) -> (f64, f64) {
    let distribution = attributes.random.distribution;
    let location = distribution.loc;
    let scale = distribution.scale;

    if scale == 0.0 {
        return (location, location);
    }

    let narrow = attributes.dtype == &C64_DTYPE;
    let shift = if narrow { 40 } else { 11 };
    let divisor = (1u64 << (64 - shift)) as f64;
    let lower = location;
    let upper = location + scale;
    let rounded_upper = if narrow {
        f64::from(upper as f32)
    } else {
        upper
    };
    let below = if narrow {
        f64::from((upper as f32).next_down())
    } else {
        upper.next_down()
    };

    let sample = |stream| {
        let unit = (word(attributes.random.generator, index, stream) >> shift) as f64 / divisor;
        let value = location + scale * unit;
        let rounded = if narrow {
            f64::from(value as f32)
        } else {
            value
        };

        if rounded >= rounded_upper {
            below.max(lower)
        } else {
            rounded
        }
    };

    (sample(0), sample(1))
}

fn normal_pair(attributes: &SamplingAttributes, index: usize) -> (f64, f64) {
    let distribution = attributes.random.distribution;
    let location = distribution.loc;
    let scale = distribution.scale / std::f64::consts::SQRT_2;

    if scale == 0.0 {
        return (location, location);
    }

    let standard = |stream| {
        let first = ((word(attributes.random.generator, index, stream) >> 11) + 1) as f64
            / 9_007_199_254_740_992.0;
        let angle = (word(attributes.random.generator, index, stream + 1) >> 11) as f64
            * (std::f64::consts::TAU / 9_007_199_254_740_992.0);
        (-2.0 * first.ln()).sqrt() * angle.cos()
    };

    (
        location + scale * standard(0),
        location + scale * standard(2),
    )
}
