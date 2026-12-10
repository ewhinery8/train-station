use std::io::Write;

use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::log::log2_hi_lo;
use crate::ops::shared::pair_lanes::PairLanes;
use crate::ops::shared::simd::Isa;
use crate::{BuiltinCpuProvider, DispatchMode, Runtime, Tensor};

/// The initial high product is finite MAX, but normalization overflows.
/// Classes follow directly from x>2 and |y|>2^127; no rounded pow oracle needed.
#[test]
fn combined_product_overflow_preserves_power_classes() {
    let base = f32::from_bits(0x4000_0001);
    let mut failures = Vec::new();
    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
        (Some(Isa::Avx512), "avx512"),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }
        for (operation, version) in [("pow", "1.0.0"), ("pow_scalar", "1.0.0")] {
            let runtime = Runtime::builder()
                .cpu_features(crate::runtime::CpuFeatures::ALL)
                .dispatch_mode(DispatchMode::force(
                    format!("{operation}_cpu_{suffix}"),
                    version,
                ))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                for (exponent_bits, expected) in [(0x7f7f_fffd, 0x7f80_0000), (0xff7f_fffd, 0)] {
                    let input = Tensor::from_slice(&[base; 17]).unwrap();
                    let exponent = f32::from_bits(exponent_bits);
                    let output = if operation == "pow" {
                        input.pow(&Tensor::from_slice(&[exponent; 17]).unwrap()).unwrap()
                    } else { input.pow_scalar(exponent).unwrap() };
                    let bits: Vec<u32> = output.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
                    writeln!(std::io::stderr(),"product class {operation}/{suffix} x=40000001 y={exponent_bits:08x} expected={expected:08x} actual={bits:x?}").unwrap();

                    if bits.iter().any(|&bits| bits != expected) {
                        failures.push((operation, suffix, exponent_bits, bits));
                    }
                }
            });
        }
    }

    assert!(
        failures.is_empty(),
        "combined product overflow: {failures:x?}"
    );
}

/// Independent scalar definition uses an error-free F64 sum as its reference.
/// Products are exact normal F64 dyadics; no reference FMA or libm is used.
fn reference(factor: f32, pair: (f32, f32)) -> (f32, f32) {
    let primary = factor * pair.0;

    if primary.to_bits() & 0x7f80_0000 == 0x7f80_0000 {
        return (
            if primary.is_nan() {
                super::super::QNAN
            } else {
                primary
            },
            0.0,
        );
    }

    let (sum, _) = exact_sum(
        f64::from(factor) * f64::from(pair.0),
        f64::from(factor) * f64::from(pair.1),
    );
    let high = sum as f32;

    if high.to_bits() & 0x7fff_ffff == 0 {
        return (0.0, 0.0);
    }
    if high.to_bits() & 0x7f80_0000 == 0x7f80_0000 {
        return (high, 0.0);
    }
    let residual = (sum - f64::from(high)) as f32;

    (
        high,
        if residual.to_bits() & 0x7fff_ffff == 0 {
            0.0
        } else {
            residual
        },
    )
}

fn exact_sum(left: f64, right: f64) -> (f64, f64) {
    let sum = left + right;
    let right_virtual = sum - left;
    let left_virtual = sum - right_virtual;
    let right_error = right - right_virtual;
    let left_error = left - left_virtual;
    (sum, left_error + right_error)
}

fn enclosure(factor: f32, logarithm: (f32, f32), actual: (f32, f32)) {
    let initial = factor * logarithm.0;

    if !initial.is_finite() || !actual.0.is_finite() {
        return;
    }

    assert!(
        logarithm.0 == 0.0
            || f64::from(logarithm.1).abs()
                <= f64::from(logarithm.0).abs() * (2.0f64.powi(-24) + 2.0f64.powi(-48))
    );

    let (sum, error) = exact_sum(
        f64::from(factor) * f64::from(logarithm.0),
        f64::from(factor) * f64::from(logarithm.1),
    );

    // high-sum is Sterbenz-exact for a nonzero normal rounded high word.
    // The comparison's residual additions contribute an explicit enclosure.
    let difference = ((f64::from(actual.0) - sum) + f64::from(actual.1)) - error;
    let bound = (2.0f64.powi(-48) * (1.0 + 2.0f64.powi(-53)) + 3.0 * 2.0f64.powi(-53)) * sum.abs()
        + 2.0f64.powi(-149);

    assert!(
        difference.abs() <= bound,
        "{factor:?} {logarithm:?}: {actual:?}, error={difference:e}, bound={bound:e}"
    );
}

/// Frozen first construction: class branches precede the same F64 association.
fn frozen_initial<L: Lanes>(exponent: L, logarithm: (L, L)) -> (L, L) {
    const { assert!(L::WIDTH <= 32) };
    let mut factors = [0.0f32; 32];
    let mut high = [0.0f32; 32];
    let mut low = [0.0f32; 32];
    let mut initial = [0.0f32; 32];
    let mut output_high = [0.0f32; 32];
    let mut output_low = [0.0f32; 32];

    // SAFETY: all initialized buffers cover L::WIDTH, including paired AVX512.
    unsafe {
        exponent.store(factors.as_mut_ptr());
        logarithm.0.store(high.as_mut_ptr());
        logarithm.1.store(low.as_mut_ptr());
        exponent.mul(logarithm.0).store(initial.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        if !initial[lane].is_finite() {
            output_high[lane] = if initial[lane].is_nan() {
                super::super::QNAN
            } else {
                initial[lane]
            };
            continue;
        }

        let primary = f64::from(factors[lane]) * f64::from(high[lane]);
        let correction = f64::from(factors[lane]) * f64::from(low[lane]);
        let product = primary + correction;
        let rounded = product as f32;

        if rounded.is_infinite() {
            output_high[lane] = rounded;
        } else if rounded != 0.0 {
            output_high[lane] = rounded;
            let residual = (product - f64::from(rounded)) as f32;
            output_low[lane] = if residual == 0.0 { 0.0 } else { residual };
        }
    }

    // SAFETY: the initialized result arrays cover the complete logical width.
    unsafe { (L::load(output_high.as_ptr()), L::load(output_low.as_ptr())) }
}

fn check<L: Lanes>(bases: &[f32; 32], factors: &[f32; 32]) {
    const { assert!(L::WIDTH <= 32) };

    // SAFETY: both initialized arrays cover the logical width, including Pair32.
    let (input, factor) = unsafe { (L::load(bases.as_ptr()), L::load(factors.as_ptr())) };
    let logarithm = log2_hi_lo(input);
    let result = super::super::pow_product(factor, logarithm);
    let frozen = frozen_initial(factor, logarithm);

    let mut high = [0.0f32; 32];
    let mut low = [0.0f32; 32];
    let mut output_high = [0.0f32; 32];
    let mut output_low = [0.0f32; 32];
    let mut frozen_high = [0.0f32; 32];
    let mut frozen_low = [0.0f32; 32];

    // SAFETY: initialized buffers cover every active lane.
    unsafe {
        logarithm.0.store(high.as_mut_ptr());
        logarithm.1.store(low.as_mut_ptr());
        result.0.store(output_high.as_mut_ptr());
        result.1.store(output_low.as_mut_ptr());
        frozen.0.store(frozen_high.as_mut_ptr());
        frozen.1.store(frozen_low.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        let scalar_log = log2_hi_lo(F32x1::splat(bases[lane]));
        let pair = (
            f32::from_bits(scalar_log.0.to_bits()),
            f32::from_bits(scalar_log.1.to_bits()),
        );

        assert_eq!(
            (high[lane].to_bits(), low[lane].to_bits()),
            (pair.0.to_bits(), pair.1.to_bits())
        );
        assert!(!pair.0.is_finite() || pair.1.is_finite());

        let actual = (output_high[lane], output_low[lane]);
        assert_eq!(
            (actual.0.to_bits(), actual.1.to_bits()),
            (frozen_high[lane].to_bits(), frozen_low[lane].to_bits()),
            "staged vs frozen product width={} base={:08x} exponent={:08x}",
            L::WIDTH,
            bases[lane].to_bits(),
            factors[lane].to_bits()
        );

        let expected = reference(factors[lane], pair);
        assert_eq!(
            (actual.0.to_bits(), actual.1.to_bits()),
            (expected.0.to_bits(), expected.1.to_bits()),
            "width={} base={:08x} exponent={:08x}",
            L::WIDTH,
            bases[lane].to_bits(),
            factors[lane].to_bits()
        );

        enclosure(factors[lane], pair, actual);
    }
}

fn every_mantissa<L: Lanes>() {
    const { assert!(L::WIDTH <= 16) };
    let factors = [
        0.0,
        -0.0,
        1.25,
        -2.25,
        2.5,
        4.0,
        -3.0,
        f32::from_bits(0x3fbf_ffff),
        f32::from_bits(0x3fc0_0001),
        f32::from_bits(0x7f7f_fffd),
        -f32::from_bits(0x7f7f_fffd),
        f32::MAX,
        -f32::MAX,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fa0_0123),
    ];

    for start in (0..0x80_0000u32).step_by(L::WIDTH) {
        let mut bases = [1.0f32; 32];
        let mut exponents = [0.0f32; 32];

        for lane in 0..L::WIDTH {
            let index = start + lane as u32;
            for (position, index) in [(lane, index), (L::WIDTH + lane, 0x7f_ffff - index)] {
                bases[position] = f32::from_bits(((1 + index % 254) << 23) | index);
                exponents[position] = if index % 2 == 0 {
                    factors[(index as usize / 2) % factors.len()]
                } else {
                    f32::from_bits(index.wrapping_mul(0x9e37_79b9).rotate_left(11))
                };
            }
        }

        check::<L>(&bases, &exponents);
        check::<PairLanes<L>>(&bases, &exponents);
    }
}

fn edges<L: Lanes>() {
    const { assert!(L::WIDTH <= 16) };
    for biased in 1..255u32 {
        for mantissa in [0, 1, 0x35_04f2, 0x35_04f3, 0x7f_ffff] {
            let base = f32::from_bits((biased << 23) | mantissa);
            for factor in [
                0.0,
                -0.0,
                2.5,
                -2.25,
                f32::from_bits(1),
                f32::MAX,
                -f32::MAX,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0x7fc0_0123),
            ] {
                check::<L>(&[base; 32], &[factor; 32]);
            }
        }
    }

    for bits in [
        0,
        1,
        2,
        0x3f_ffff,
        0x7f_fffe,
        0x7f_ffff,
        0x80_0000,
        0x3f80_0000,
        0x4000_0001,
        0x7f80_0000,
        0x7fc0_0123,
    ] {
        for factor in [
            0.0,
            -0.0,
            f32::from_bits(1),
            0.5,
            -0.5,
            2.5,
            f32::from_bits(0x7f7f_fffd),
            -f32::from_bits(0x7f7f_fffd),
            f32::INFINITY,
        ] {
            check::<L>(&[f32::from_bits(bits); 32], &[factor; 32]);
        }
    }
}

#[test]
fn product_canonical_words_cover_all_mantissas_and_paired_components() {
    edges::<F32x1>();
    every_mantissa::<F32x1>();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if Isa::Sse.host_available() {
            // SAFETY: the host and OS support SSE2.
            unsafe { sse_product() };
        }
        if Isa::Avx2.host_available() {
            // SAFETY: the host and OS support AVX2 and FMA.
            unsafe { avx2_product() };
        }
        if Isa::Avx512.host_available() {
            // SAFETY: the host and OS support AVX512F.
            unsafe { avx512_product() };
        }
    }
}

/// # Safety
/// The host supports SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse_product() {
    edges::<crate::ops::shared::lanes::F32x4>();
    every_mantissa::<crate::ops::shared::lanes::F32x4>();
}

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_product() {
    edges::<crate::ops::shared::lanes::F32x8>();
    every_mantissa::<crate::ops::shared::lanes::F32x8>();
}

/// # Safety
/// The host supports AVX-512F.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_product() {
    edges::<crate::ops::shared::lanes::F32x16>();
    every_mantissa::<crate::ops::shared::lanes::F32x16>();
}

#[test]
fn product_historical_overflow_and_low_word_fault_are_distinct() {
    let logarithm = log2_hi_lo(F32x1::splat(f32::from_bits(0x4000_0001)));

    for exponent in [f32::from_bits(0x7f7f_fffd), -f32::from_bits(0x7f7f_fffd)] {
        let old = crate::ops::shared::math::poly::mul_f32_pair(
            F32x1::splat(exponent),
            logarithm.0,
            logarithm.1,
        );
        assert!(f32::from_bits(old.0.to_bits()).is_nan());

        let new = super::super::pow_product(F32x1::splat(exponent), logarithm);
        assert_eq!(
            new.0.to_bits(),
            if exponent.is_sign_negative() {
                0xff80_0000
            } else {
                0x7f80_0000
            }
        );
        assert_eq!(new.1.to_bits(), 0);
    }

    let pair = log2_hi_lo(F32x1::splat(1.5));
    let expected = reference(
        1.25,
        (
            f32::from_bits(pair.0.to_bits()),
            f32::from_bits(pair.1.to_bits()),
        ),
    );

    assert_ne!(
        expected.1.to_bits(),
        0,
        "the low-word fault fixture must be active"
    );

    assert!(
        std::panic::catch_unwind(|| enclosure(
            1.25,
            (
                f32::from_bits(pair.0.to_bits()),
                f32::from_bits(pair.1.to_bits())
            ),
            (expected.0, 0.0)
        ))
        .is_err()
    );
}
