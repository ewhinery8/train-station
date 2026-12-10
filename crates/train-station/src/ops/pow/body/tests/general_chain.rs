//! Dead selected-chain elimination against the frozen scalar1.10 mask body.
//! The magnitude follows the current canonical stage, proved independently in
//! product_tests; this is not historical whole-pow numerical equivalence.

use super::super::{QNAN, pow_impl};
use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
use crate::ops::shared::math::exp::exp2_hi_lo;
use crate::ops::shared::math::log::log2_hi_lo;
use crate::ops::shared::pair_lanes::PairLanes;
use crate::ops::shared::simd::Isa;
use crate::{BuiltinCpuProvider, DispatchMode, Runtime, Tensor};

#[inline(always)]
fn old_power<L: Lanes>(base: L, exponent: L) -> L {
    let one = L::splat(1.0);
    if !base.cmpne(one).any() {
        return one;
    }

    let zero = L::splat(0.0);
    let infinity = L::splat(f32::INFINITY);
    let abs_base = base.abs();
    let exp_trunc = exponent.trunc();

    // `cvttps2dq` maps ±Inf and |y| ≥ 2^31 (all even) to 0x80000000.
    let odd_int = exponent.cmpeq(exp_trunc).and(
        exp_trunc
            .trunc_to_i32_bits()
            .and_u32(1)
            .i32_bits_to_f32()
            .cmpne(zero),
    );

    // Integer sign-bit test; a float compare would miss `-0`.
    let sign_bit = base.shr_u32(31).i32_bits_to_f32().cmpne(zero);
    let mag = old_magnitude(abs_base, exponent);
    let mut y = L::select(sign_bit.and(odd_int), mag.neg(), mag);

    let base_nonnegative = base.cmpge(zero);
    let sqrt_abs = abs_base.sqrt();
    y = L::select(exponent.cmpeq(L::splat(-1.0)), one.div(base), y);
    y = L::select(
        exponent.cmpeq(L::splat(-0.5)).and(base.cmpgt(zero)),
        one.div(sqrt_abs),
        y,
    );
    y = L::select(
        exponent.cmpeq(L::splat(1.5)).and(base_nonnegative),
        abs_base.mul(sqrt_abs),
        y,
    );
    y = L::select(
        exponent.cmpeq(L::splat(0.5)).and(base_nonnegative),
        sqrt_abs,
        y,
    );
    let square = base.mul(base);
    y = L::select(exponent.cmpeq(L::splat(3.0)), square.mul(base), y);
    y = L::select(exponent.cmpeq(L::splat(2.0)), square, y);
    y = L::select(exponent.cmpeq(one), base, y);

    let finite_negative = base
        .cmplt(zero)
        .and(base.cmpgt(L::splat(f32::NEG_INFINITY)));
    let non_int = exponent.cmpne(exp_trunc);
    let nan_in = base.cmpne(base).or(exponent.cmpne(exponent));
    y = L::select(finite_negative.and(non_int).or(nan_in), L::splat(QNAN), y);
    let unit = exponent.cmpeq(zero).or(base.cmpeq(one)).or(base
        .cmpeq(L::splat(-1.0))
        .and(exponent.abs().cmpeq(infinity)));
    L::select(unit, one, y)
}

#[inline(always)]
fn old_magnitude<L: Lanes>(abs_base: L, exponent: L) -> L {
    let (log_hi, log_lo) = log2_hi_lo(abs_base);

    // This checker isolates the unchanged selected masks/dispatch. The new
    // canonical magnitude has its own independent both-word product proof;
    // the historical DD product is retained there, not asserted equivalent.
    let (product_hi, product_lo) = super::super::pow_product(exponent, (log_hi, log_lo));
    let magnitude = exp2_hi_lo(product_hi, product_lo);

    L::select(magnitude.cmpne(magnitude), L::splat(QNAN), magnitude)
}

fn attributes() -> Vec<f32> {
    let mut values = vec![
        1.25,
        -2.25,
        2.5,
        4.0,
        -3.0,
        0.25,
        -0.25,
        16_777_216.0,
        -16_777_216.0,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123),
        f32::from_bits(0xffa0_0456),
        f32::from_bits(1),
        -f32::from_bits(1),
    ];

    for bits in [
        0x3f00_0000u32,
        0xbf00_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x3fc0_0000,
        0x4000_0000,
        0xc000_0000,
        0x4040_0000,
    ] {
        values.extend([f32::from_bits(bits - 1), f32::from_bits(bits + 1)]);
    }

    values
}

fn bases() -> Vec<f32> {
    let mut values = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123),
        f32::from_bits(0xffc0_0456),
        f32::from_bits(0x7fa0_0123),
        f32::from_bits(0xffa0_0456),
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        -f32::from_bits(0x007f_ffff),
    ];

    for exponent in 1..255u32 {
        for mantissa in [0u32, 1, 0x0035_04f2, 0x0035_04f3, 0x007f_ffff] {
            let bits = exponent << 23 | mantissa;
            values.extend([f32::from_bits(bits), f32::from_bits(bits | 0x8000_0000)]);
        }
    }

    let mut state = 0x9e37_79b9u32;
    for _ in 0..4096 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        values.push(f32::from_bits(state));
    }

    values
}

fn expected(base: f32, exponent: f32) -> u32 {
    old_power(F32x1::splat(base), F32x1::splat(exponent)).to_bits()
}

fn lane_equivalence<L: Lanes>() {
    const { assert!(L::WIDTH <= 16) };
    let values = bases();
    for exponent in attributes() {
        for start in (0..values.len()).step_by(L::WIDTH) {
            let mut input = [0.0f32; 32];
            for lane in 0..L::WIDTH {
                input[lane] = values[(start + lane) % values.len()];
                input[L::WIDTH + lane] = values[values.len() - 1 - (start + lane) % values.len()];
            }

            // SAFETY: initialized arrays cover both vectors, including Pair<F32x16>.
            let left = unsafe { L::load(input.as_ptr()) };
            // SAFETY: the second vector is initialized and within the fixed array.
            let right = unsafe { L::load(input.as_ptr().add(L::WIDTH)) };

            let ordinary = pow_impl::<L, false>(left, L::splat(exponent));
            let retained = pow_impl::<L, true>(left, L::splat(exponent));
            let paired = super::super::PowScalarPairedBody { exponent }.apply_pair(left, right);
            let combined = pow_impl::<PairLanes<L>, false>(
                PairLanes::new(left, right),
                PairLanes::splat(exponent),
            );

            let mut output = [0.0f32; 32];
            for value in [ordinary, retained, paired.0] {
                // SAFETY: the initialized output covers one complete vector.
                unsafe { value.store(output.as_mut_ptr()) };
                for lane in 0..L::WIDTH {
                    assert_eq!(output[lane].to_bits(), expected(input[lane], exponent));
                }
            }

            // SAFETY: the initialized output covers both vectors.
            unsafe { combined.store(output.as_mut_ptr()) };
            for lane in 0..2 * L::WIDTH {
                assert_eq!(output[lane].to_bits(), expected(input[lane], exponent));
            }

            // SAFETY: output covers a complete second component.
            unsafe { paired.1.store(output.as_mut_ptr()) };
            for lane in 0..L::WIDTH {
                assert_eq!(
                    output[lane].to_bits(),
                    expected(input[L::WIDTH + lane], exponent)
                );
            }
        }

        for (left, right) in [(1.0, -4.0), (-4.0, 1.0), (1.0, 1.0)] {
            let result = super::super::PowScalarPairedBody { exponent }
                .apply_pair(L::splat(left), L::splat(right));
            let mut output = [0.0f32; 32];
            for (value, input) in [(result.0, left), (result.1, right)] {
                // SAFETY: output covers one complete vector.
                unsafe { value.store(output.as_mut_ptr()) };
                assert!(
                    output[..L::WIDTH]
                        .iter()
                        .all(|value| value.to_bits() == expected(input, exponent))
                );
            }
        }
    }
}

#[test]
fn general_scalar_dead_chains_preserve_frozen_bits_and_pair_orientations() {
    lane_equivalence::<F32x1>();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if Isa::Sse.host_available() {
            // SAFETY: host_available checks the ISA and OS state.
            unsafe { sse_equivalence() };
        }
        if Isa::Avx2.host_available() {
            // SAFETY: host_available checks AVX2/FMA and OS state.
            unsafe { avx2_equivalence() };
        }
        if Isa::Avx512.host_available() {
            // SAFETY: host_available checks the ISA and OS state.
            unsafe { avx512_equivalence() };
        }
    }
}

/// # Safety
/// The host supports SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse_equivalence() {
    lane_equivalence::<crate::ops::shared::lanes::F32x4>();
}

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_equivalence() {
    lane_equivalence::<crate::ops::shared::lanes::F32x8>();
}

/// # Safety
/// The host supports AVX-512F.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_equivalence() {
    lane_equivalence::<crate::ops::shared::lanes::F32x16>();
}

#[test]
fn general_scalar_dead_chains_preserve_forced_offset_tails() {
    let values = bases();
    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .dispatch_mode(DispatchMode::force(
                format!("pow_scalar_cpu_{suffix}"),
                "1.0.0",
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            for length in [
                0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025,
            ] {
                for exponent in attributes() {
                    let mut backing = vec![99.0];
                    backing.extend((0..length).map(|index| values[index % values.len()]));
                    backing.push(99.0);

                    let tensor = Tensor::from_slice(&backing)
                        .unwrap()
                        .slice(0, crate::SliceRange::new(1, length + 1))
                        .unwrap();
                    let output = tensor
                        .pow_scalar(exponent)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();

                    for (actual, input) in output.iter().zip(&backing[1..1 + length]) {
                        assert_eq!(actual.to_bits(), expected(*input, exponent));
                    }
                }
            }
        });
    }
}
