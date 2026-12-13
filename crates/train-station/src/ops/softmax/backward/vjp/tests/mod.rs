//! Lane VJPs against the canonical block tree, including tails and signed zero.

use std::marker::PhantomData;

use crate::dtype::{Bf16, F16};
use crate::ops::shared::axis_rows::along;
use crate::ops::shared::canonical::{
    BLOCK, BLOCK_F64, reduce_blocks, strided_block, strided_block_f64,
};
use crate::ops::shared::lanes::{F32x1, F64x1};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::math::exp_f64::exp_f64;
use crate::ops::shared::simd::Isa;

use super::Walk;
use crate::ops::softmax::kernels::float::RowStorage;

#[derive(Clone, Copy)]
struct Binding {
    origin: usize,
    stride: isize,
    seed_stride: isize,
    extent: usize,
}

impl Binding {
    fn new(origin: usize, stride: isize, extent: usize) -> Self {
        Self {
            origin,
            stride,
            seed_stride: stride,
            extent,
        }
    }

    fn with_seed_stride(mut self, stride: isize) -> Self {
        self.seed_stride = stride;
        self
    }
}

fn each_isa(mut body: impl FnMut(Option<Isa>)) {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
        if Isa::optional_available(isa) {
            body(isa);
        }
    }
}

fn exp32(value: f32) -> f32 {
    use crate::ops::shared::lanes::Lanes;
    let mut out = 0.0;
    // SAFETY: `out` is one exclusive f32 slot.
    unsafe { exp_lanes(F32x1::splat(value)).store(&mut out) };
    out
}

fn exp64(value: f64) -> f64 {
    use crate::ops::shared::lane_ops::LaneOps;
    let mut out = 0.0;
    // SAFETY: `out` is one exclusive f64 slot.
    unsafe { exp_f64(F64x1::splat(value)).store(&mut out) };
    out
}

fn finite(index: usize) -> f32 {
    let mixed = 0x9E37_79B9u32.wrapping_mul(index as u32 + 1);
    if index.is_multiple_of(11) {
        -0.0
    } else {
        ((mixed % 20_001) as i32 - 10_000) as f32 / 64.0
    }
}

fn project(value: f32, norm: Option<(f32, f32)>) -> f32 {
    match norm {
        Some((maximum, shift)) if maximum.is_finite() => value - maximum - shift,
        Some(_) => f32::NAN,
        None => value,
    }
}

fn execute<S: RowStorage, const LOG: bool>(
    pointers: (*const u8, *const u8, *mut u8),
    (binding, isa): (Binding, Option<Isa>),
    norm: Option<(S::Float, S::Float)>,
) {
    let (seed, value, destination) = pointers;
    Walk::<S> {
        seed,
        value,
        destination,
        seed_origin: binding.origin,
        value_origin: binding.origin,
        destination_origin: binding.origin,
        seed_stride: binding.seed_stride,
        value_stride: binding.stride,
        destination_stride: binding.stride,
        extent: binding.extent,
        norm,
        marker: PhantomData,
    }
    .run::<LOG>(isa);
}

fn load<F: Copy>(buffer: &[F], (origin, stride): (usize, isize), index: usize) -> F {
    buffer[along(origin, stride, index) / size_of::<F>()]
}

/// `result` with the canonical NaN of one primitive on `(left, right)`: the first NaN operand,
/// quieted, or the default NaN when neither is NaN.
fn canonical(left: f32, right: f32, result: f32) -> f32 {
    if !result.is_nan() {
        return result;
    }

    [left, right]
        .into_iter()
        .find(|operand| operand.is_nan())
        .map_or(f32::from_bits(0xffc0_0000), |operand| {
            f32::from_bits(operand.to_bits() | 0x0040_0000)
        })
}

/// Whether the dot's NaN bits are open: two NaN sources meet in its sum, and IEEE 754 and
/// Rust leave the surviving payload to the compiled operand order (as in `canonical_sum_row`).
/// A source is a NaN payload of a summed operand, or the default NaN that `inf * 0` or
/// infinite terms of both signs make.
fn dot_is_open(operands: &[(f32, Option<f32>)]) -> bool {
    let mut payloads = Vec::new();
    let mut infinities = [false; 2];
    let mut invalid = false;
    for &(seed, value) in operands {
        for operand in std::iter::once(seed).chain(value) {
            if operand.is_nan() {
                payloads.push(operand.to_bits() | 0x0040_0000);
            }
        }

        let term = value.map_or(seed, |value| seed * value);
        if seed.is_nan() || value.is_some_and(f32::is_nan) {
            continue;
        }
        invalid |= term.is_nan();
        if term.is_infinite() {
            infinities[usize::from(term.is_sign_negative())] = true;
        }
    }

    payloads.sort_unstable();
    payloads.dedup();
    payloads.len() + usize::from(invalid || infinities == [true; 2]) > 1
}

/// Each output's canonical bits, and whether only its NaN class is fixed: it takes the dot's
/// NaN, whose bits are open.
fn expect32<const LOG: bool>(
    buffers: (&[f32], &[f32]),
    binding: Binding,
    norm: Option<(f32, f32)>,
) -> Vec<(f32, bool)> {
    let (seed, value) = buffers;
    let operand = |index| {
        (
            load(seed, (binding.origin, binding.seed_stride), index),
            load(value, (binding.origin, binding.stride), index),
        )
    };

    let dot = reduce_blocks((0, binding.extent.div_ceil(BLOCK)), |block| {
        strided_block(binding.extent, block, |index| {
            let (sample, value) = operand(index);
            if LOG { sample } else { sample * value }
        })
    });
    let summed: Vec<(f32, Option<f32>)> = (0..binding.extent)
        .map(|index| {
            let (seed, value) = operand(index);
            (seed, (!LOG).then_some(value))
        })
        .collect();
    let open = dot.is_nan() && dot_is_open(&summed);

    (0..binding.extent)
        .map(|index| {
            let (seed, value) = operand(index);
            let output = if LOG {
                let term = exp32(project(value, norm));
                let product = canonical(term, dot, term * dot);
                canonical(seed, product, seed - product)
            } else {
                let difference = canonical(seed, dot, seed - dot);
                canonical(value, difference, value * difference)
            };
            (output, open && output.to_bits() == dot.to_bits())
        })
        .collect()
}

fn check32<const LOG: bool>(buffers: (&[f32], &[f32]), binding: Binding, norm: Option<(f32, f32)>) {
    let (seed, value) = buffers;
    let canary = f32::from_bits(0x7fc1_2345);
    let expected = expect32::<LOG>((seed, value), binding, norm);

    each_isa(|isa| {
        let mut destination = vec![canary; seed.len()];
        execute::<f32, LOG>(
            (
                seed.as_ptr().cast(),
                value.as_ptr().cast(),
                destination.as_mut_ptr().cast(),
            ),
            (binding, isa),
            norm,
        );

        let mut written = vec![false; destination.len()];
        for (index, &(expected, open)) in expected.iter().enumerate() {
            let slot = along(binding.origin, binding.stride, index) / 4;
            written[slot] = true;
            if open && destination[slot].is_nan() {
                continue;
            }
            assert_eq!(
                destination[slot].to_bits(),
                expected.to_bits(),
                "{isa:?} log {LOG} len {} index {index}",
                binding.extent
            );
        }

        for (slot, value) in destination.iter().enumerate() {
            if !written[slot] {
                assert_eq!(value.to_bits(), canary.to_bits(), "{isa:?} slot {slot}");
            }
        }
    });
}

fn fill32(count: usize) -> (Vec<f32>, Vec<f32>, Binding) {
    let canary = f32::from_bits(0x7fc1_2345);
    let mut seed = vec![canary; count + 2];
    let mut value = vec![canary; count + 2];

    for index in 1..=count {
        seed[index] = finite(index);
        value[index] = finite(index.wrapping_mul(3).wrapping_add(9));
    }

    (seed, value, Binding::new(4, 4, count))
}

#[test]
fn f32_rows_match_the_canonical_tree() {
    let lengths = [
        0,
        1,
        31,
        32,
        33,
        63,
        64,
        65,
        511,
        512,
        513,
        1023,
        1024,
        1025,
        2048 + 3,
    ];

    for count in lengths {
        let (seed, value, binding) = fill32(count);
        check32::<false>((&seed, &value), binding, None);
        check32::<true>((&seed, &value), binding, None);
        check32::<true>((&seed, &value), binding, Some((1.25, -0.5)));
        check32::<true>((&seed, &value), binding, Some((f32::NAN, 0.0)));
        check32::<true>((&seed, &value), binding, Some((f32::INFINITY, 1.0)));
    }
}

#[test]
fn f32_specials_and_strided_rows_keep_canonical_bits() {
    let count = 1024;
    let canary = f32::from_bits(0x7fc1_2345);
    let mut seed = vec![canary; count + 2];
    let mut value = vec![canary; count + 2];

    for position in [0, 1, 31, 32, 63, 64, 511, 512, 1023] {
        seed[position + 1] = f32::NAN;
        value[position + 1] = f32::from_bits(1);
        seed[(position + 3) % count + 1] = f32::INFINITY;
        value[(position + 5) % count + 1] = f32::NEG_INFINITY;
    }
    let binding = Binding::new(4, 4, count);

    check32::<false>((&seed, &value), binding, None);
    check32::<true>((&seed, &value), binding, Some((-0.0, f32::MIN_POSITIVE)));
    check32::<false>((&seed, &value), binding.with_seed_stride(0), None);
    check32::<true>((&seed, &value), binding.with_seed_stride(0), None);

    let count = 17;
    let mut wide_seed = vec![f32::from_bits(0x7fc1_2345); count * 2 + 2];
    let mut wide_value = wide_seed.clone();
    for index in 0..count {
        wide_seed[1 + index * 2] = finite(index + 40);
        wide_value[1 + index * 2] = finite(index + 80);
    }
    let strided = Binding::new(4, 8, count);

    check32::<false>((&wide_seed, &wide_value), strided, None);
    check32::<true>((&wide_seed, &wide_value), strided, None);

    let count = 33;
    let canary = f32::from_bits(0x7fc1_2345);
    let mut backward_seed = vec![canary; count + 2];
    let mut backward_value = vec![canary; count + 2];
    for index in 1..=count {
        backward_seed[index] = finite(index + 7);
        backward_value[index] = finite(index + 11);
    }
    let negative = Binding::new(count * 4, -4, count);

    check32::<false>((&backward_seed, &backward_value), negative, None);
    check32::<true>((&backward_seed, &backward_value), negative, None);
}

fn check64<const LOG: bool>(count: usize) {
    let canary = f64::from_bits(0x7ff8_1234_5678_9abc);
    let mut seed = vec![canary; count + 2];
    let mut value = vec![canary; count + 2];

    for index in 1..=count {
        seed[index] = f64::from(finite(index)) + f64::from(index as u32) * 2.0f64.powi(-50);
        value[index] = f64::from(finite(index + 4));
        if index % 13 == 0 {
            seed[index] = -0.0;
        }
    }

    let binding = Binding::new(8, 8, count);
    let dot = reduce_blocks((0, count.div_ceil(BLOCK_F64)), |block| {
        strided_block_f64(count, block, |index| {
            let sample = load(&seed, (binding.origin, binding.seed_stride), index);
            if LOG {
                sample
            } else {
                sample * load(&value, (binding.origin, binding.stride), index)
            }
        })
    });

    each_isa(|isa| {
        let mut destination = vec![canary; count + 2];
        execute::<f64, LOG>(
            (
                seed.as_ptr().cast(),
                value.as_ptr().cast(),
                destination.as_mut_ptr().cast(),
            ),
            (binding, isa),
            None,
        );

        assert_eq!(destination[0].to_bits(), canary.to_bits());
        assert_eq!(destination[count + 1].to_bits(), canary.to_bits());

        for index in 0..count {
            let seed = load(&seed, (binding.origin, binding.seed_stride), index);
            let value = load(&value, (binding.origin, binding.stride), index);
            let expected = if LOG {
                seed - exp64(value) * dot
            } else {
                value * (seed - dot)
            };

            assert_eq!(
                destination[index + 1].to_bits(),
                expected.to_bits(),
                "{isa:?} log {LOG} len {count} index {index}"
            );
        }
    });
}

#[test]
fn f64_rows_match_the_canonical_tree() {
    for count in [
        0,
        1,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        511,
        512,
        513,
        1024 + 3,
    ] {
        check64::<false>(count);
        check64::<true>(count);
    }
}

trait HalfBits: RowStorage<Float = f32> + Copy {
    fn from_sample(value: f32) -> Self;
    fn to_sample(self) -> f32;
    fn bits(self) -> u16;
    fn canary() -> Self;
}

impl HalfBits for F16 {
    fn from_sample(value: f32) -> Self {
        Self::from_f32(value)
    }
    fn to_sample(self) -> f32 {
        self.to_f32()
    }
    fn bits(self) -> u16 {
        self.to_bits()
    }
    fn canary() -> Self {
        Self::from_bits(0x7e01)
    }
}

impl HalfBits for Bf16 {
    fn from_sample(value: f32) -> Self {
        Self::from_f32(value)
    }
    fn to_sample(self) -> f32 {
        self.to_f32()
    }
    fn bits(self) -> u16 {
        self.to_bits()
    }
    fn canary() -> Self {
        Self::from_bits(0x7f81)
    }
}

fn check_half<S: HalfBits, const LOG: bool>(count: usize) {
    let canary = S::canary();
    let mut seed = vec![canary; count + 2];
    let mut value = vec![canary; count + 2];

    for index in 1..=count {
        seed[index] = S::from_sample(finite(index));
        value[index] = S::from_sample(finite(index + 6));
    }

    let widened_seed: Vec<f32> = (1..=count).map(|index| seed[index].to_sample()).collect();
    let widened_value: Vec<f32> = (1..=count).map(|index| value[index].to_sample()).collect();
    let binding = Binding::new(2, 2, count);
    let expected = expect32::<LOG>(
        (&widened_seed, &widened_value),
        Binding::new(0, 4, count),
        None,
    );

    each_isa(|isa| {
        let mut destination = vec![canary; count + 2];
        execute::<S, LOG>(
            (
                seed.as_ptr().cast(),
                value.as_ptr().cast(),
                destination.as_mut_ptr().cast(),
            ),
            (binding, isa),
            None,
        );

        assert_eq!(destination[0].bits(), canary.bits());
        assert_eq!(destination[count + 1].bits(), canary.bits());

        for (index, &(gradient, _)) in expected.iter().enumerate() {
            assert_eq!(
                destination[index + 1].bits(),
                S::from_sample(gradient).bits(),
                "{isa:?} log {LOG} len {count} index {index}"
            );
        }
    });
}

#[test]
fn half_rows_match_the_widened_f32_tree() {
    for count in [0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127] {
        check_half::<F16, false>(count);
        check_half::<F16, true>(count);
        check_half::<Bf16, false>(count);
        check_half::<Bf16, true>(count);
    }
}
