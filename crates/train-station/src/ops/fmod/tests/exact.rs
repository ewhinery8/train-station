//! Independent integer residue oracle for native packed fmod.

use crate::kernel::DispatchMode;
use crate::ops::{
    fmod::tests::test_support::{assert_bits, encoded_view, observe},
    shared::simd::Isa,
};
use crate::runtime::CpuExecutionOptions;
use crate::{BuiltinCpuProvider, Runtime};

fn decode(bits: u32) -> (u64, i32) {
    let exponent = (bits >> 23) & 255;
    let fraction = u64::from(bits & 0x7f_ffff);
    if exponent == 0 {
        (fraction, -149)
    } else {
        (fraction | (1 << 23), exponent as i32 - 150)
    }
}

/// Integer modular arithmetic is independent of the candidate divide/product.
fn oracle(dividend: f32, divisor: f32) -> f32 {
    let left = dividend.to_bits() & 0x7fff_ffff;
    let right = divisor.to_bits() & 0x7fff_ffff;
    assert!(dividend.is_finite() && divisor.is_finite() && right != 0);
    if left < right {
        return dividend;
    }

    let (numerator, numerator_exponent) = decode(left);
    let (denominator, denominator_exponent) = decode(right);
    let mut exponent = numerator_exponent - denominator_exponent;
    assert!(exponent >= 0);
    let mut residue = numerator % denominator;
    let mut power = 2 % denominator;

    while exponent != 0 {
        if exponent & 1 != 0 {
            residue = (residue * power) % denominator;
        }
        power = (power * power) % denominator;
        exponent >>= 1;
    }

    // Products above are <2^48. This final <=24-bit dyadic is exactly F32.
    let scale = f64::from_bits(((denominator_exponent + 1023) as u64) << 52);
    let magnitude = (residue as f64 * scale) as f32;
    f32::from_bits(magnitude.to_bits() | (dividend.to_bits() & 0x8000_0000))
}

fn kernels() -> Vec<&'static str> {
    let mut result = vec!["fmod_cpu_scalar"];

    for (isa, name) in [
        (Isa::Sse, "fmod_cpu_sse"),
        (Isa::Avx2, "fmod_cpu_avx2"),
        (Isa::Avx512, "fmod_cpu_avx512"),
    ] {
        if isa.host_available() {
            result.push(name);
        }
    }

    result
}

fn runtime(kernel: &str) -> Runtime {
    Runtime::builder()
        .cpu_features(crate::runtime::CpuFeatures::ALL)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn pairs() -> Vec<(f32, f32)> {
    let mut result = vec![
        (33_554_432.0, 3.0),
        (-33_554_432.0, -3.0),
        (0.0, 1.0),
        (-0.0, -1.0),
        (536_870_880.0, 1.0),
        (536_870_912.0, 1.0),
        (f32::MAX, 1.0),
        (f32::from_bits(1), f32::from_bits(3)),
        (f32::MIN_POSITIVE, f32::from_bits(0x7f_ffff)),
    ];

    for exponent in [
        0u32, 1, 2, 63, 96, 126, 127, 128, 149, 150, 151, 200, 253, 254,
    ] {
        for fraction in [0u32, 1, 0x3f_ffff, 0x7f_fffe, 0x7f_ffff] {
            let value = f32::from_bits((exponent << 23) | fraction);
            for divisor in [
                f32::from_bits(1),
                f32::MIN_POSITIVE,
                0.5,
                3.0,
                31.75,
                f32::MAX,
            ] {
                result.extend([(value, divisor), (-value, -divisor)]);
            }
        }
    }

    for integer in [1.0f32, 2.0, 8_388_608.0, 536_870_912.0] {
        let bits = integer.to_bits();
        for neighbor in [bits - 1, bits, bits + 1] {
            for divisor in [1.0, 3.0, f32::from_bits(0x3f80_0001)] {
                result.push((f32::from_bits(neighbor), divisor));
            }
        }
    }

    let mut state = 0xd5b4_7219u32;
    for _ in 0..12_000 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let left = f32::from_bits(state);
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let right = f32::from_bits(state);
        if left.is_finite() && right.is_finite() && right != 0.0 {
            result.push((left, right));
        }
    }

    result
}

#[test]
fn exact_integer_oracle_certifies_all_host_paths_and_independent_offsets() {
    let pairs = pairs();
    let left: Vec<_> = pairs.iter().map(|pair| pair.0).collect();
    let right: Vec<_> = pairs.iter().map(|pair| pair.1).collect();
    let expected: Vec<_> = pairs
        .iter()
        .map(|&(left, right)| oracle(left, right))
        .collect();

    assert_eq!(expected[0].to_bits(), 2.0f32.to_bits());

    for kernel in kernels() {
        runtime(kernel).enter(|| {
            for (left_offset, right_offset) in [(0, 0), (1, 2), (2, 3), (3, 1)] {
                let left = encoded_view(&left, (&[left.len()], &[4]), left_offset);
                let right = encoded_view(&right, (&[right.len()], &[4]), right_offset);
                assert_bits(&observe(&left.fmod(&right).unwrap()), &expected);
            }
        });
    }
}

#[test]
fn finite_lane_tail_and_cutoff_neighbors_match_integer_residues() {
    let patterns = [
        (33_554_432.0, 3.0),
        (-31.75, 2.0),
        (-0.0, 7.0),
        (5.25, -2.0),
        (0.25, 0.5),
        (536_870_880.0, 1.0),
        (8_388_609.0, 3.0),
        (f32::from_bits(1), 1.0),
    ];

    for kernel in kernels() {
        runtime(kernel).enter(|| {
            for numel in [0, 1, 7, 8, 9, 16, 17, 1023, 1024, 1025, 8191, 8192, 8193] {
                let left: Vec<_> = (0..numel).map(|i| patterns[i % 8].0).collect();
                let right: Vec<_> = (0..numel).map(|i| patterns[i % 8].1).collect();

                let expected: Vec<_> = left
                    .iter()
                    .zip(&right)
                    .map(|(&left, &right)| oracle(left, right))
                    .collect();

                let left = encoded_view(&left, (&[numel], &[4]), 1);
                let right = encoded_view(&right, (&[numel], &[4]), 3);
                assert_bits(&observe(&left.fmod(&right).unwrap()), &expected);
            }
        });
    }
}

#[test]
fn mixed_fallback_halves_retain_special_classes_and_signed_zero() {
    let exceptional = [
        (f32::INFINITY, 3.0),
        (3.0, f32::INFINITY),
        (f32::from_bits(0x7fc0_0123), 3.0),
        (3.0, f32::from_bits(0xffa0_0123)),
        (f32::MAX, f32::from_bits(1)),
        (f32::from_bits(1), f32::from_bits(3)),
    ];

    for kernel in kernels() {
        runtime(kernel).enter(|| {
            for pair in exceptional {
                for index in 0..17 {
                    let mut left = vec![-33_554_432.0f32; 17];
                    let mut right = vec![-3.0f32; 17];
                    left[index] = pair.0;
                    right[index] = pair.1;

                    let expected: Vec<_> = left
                        .iter()
                        .zip(&right)
                        .map(|(&left, &right)| left % right)
                        .collect();

                    let left = encoded_view(&left, (&[17], &[4]), 2);
                    let right = encoded_view(&right, (&[17], &[4]), 1);
                    assert_bits(&observe(&left.fmod(&right).unwrap()), &expected);
                }
            }
        });
    }
}
