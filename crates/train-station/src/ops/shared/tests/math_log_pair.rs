//! Canonical separate-F64 positive log, local enclosures, and retained reduction.
//! These checks are not a full-domain power-accuracy certificate. The double-double
//! pipeline is a numerical control, not the canonical definition.

use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
use crate::ops::shared::math::log::{
    LOG2_C_HI, LOG2_C_LO, LOG2_TERMS, log2_positive_pair, reduce_log_arg,
};
use crate::ops::shared::pair_lanes::PairLanes;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;

#[inline(always)]
fn original_pipeline<L: Lanes>(input: L) -> (L, L) {
    let (mantissa, exponent) = reduce_log_arg(input);
    let offset = mantissa.sub(L::splat(1.0));
    let denominator = original_sum(L::splat(2.0), offset);
    let quotient = offset.div(denominator.0);
    let residual = denominator.0.fma(quotient.neg(), offset);
    let adjust = quotient.mul(denominator.1).neg();
    let numerator = original_sum(residual, adjust);
    let correction = numerator.0.add(numerator.1).div(denominator.0);
    let step = original_sum(quotient, correction);
    let square = original_product(step, step);

    let mut polynomial = (
        L::splat(LOG2_C_HI[LOG2_TERMS - 1]),
        L::splat(LOG2_C_LO[LOG2_TERMS - 1]),
    );
    for coefficient in (0..LOG2_TERMS - 1).rev() {
        polynomial = original_add(
            original_product(polynomial, square),
            (
                L::splat(LOG2_C_HI[coefficient]),
                L::splat(LOG2_C_LO[coefficient]),
            ),
        );
    }

    original_add(
        (exponent, L::splat(0.0)),
        original_product(step, polynomial),
    )
}

#[inline(always)]
fn original_sum<L: Lanes>(left: L, right: L) -> (L, L) {
    let sum = left.add(right);
    let right_virtual = sum.sub(left);
    let left_virtual = sum.sub(right_virtual);
    let right_error = right.sub(right_virtual);
    let left_error = left.sub(left_virtual);
    (sum, left_error.add(right_error))
}

#[inline(always)]
fn original_product<L: Lanes>(left: (L, L), right: (L, L)) -> (L, L) {
    let product = left.0.mul(right.0);
    let error = left.0.fma(right.0, product.neg());
    let cross = left.0.mul(right.1).add(left.1.mul(right.0));
    original_sum(product, error.add(cross))
}

#[inline(always)]
fn original_add<L: Lanes>(left: (L, L), right: (L, L)) -> (L, L) {
    let (sum, error) = original_sum(left.0, right.0);
    let (low_sum, low_error) = original_sum(left.1, right.1);
    let (merged, merged_error) = original_sum(sum, low_sum);
    original_sum(merged, error.add(low_error).add(merged_error))
}

#[inline(always)]
fn assert_fast_sum_domain<L: Lanes>(left: L, right: L) {
    let zero = L::splat(0.0);
    let infinity = L::splat(f32::INFINITY);

    let nonfinite = left
        .cmpne(left)
        .or(right.cmpne(right))
        .or(left.abs().cmpeq(infinity))
        .or(right.abs().cmpeq(infinity));
    assert!(!nonfinite.any(), "FastTwoSum operands must be finite");
    assert!(!left.abs().cmplt(right.abs()).any(), "FastTwoSum dominance");

    let negative_zero = right
        .cmpeq(zero)
        .and(right.shr_u32(31).i32_bits_to_f32().cmpne(zero));
    assert!(
        !negative_zero.any(),
        "FastTwoSum must preserve the +0 error word"
    );

    let sum = left.add(right);
    assert!(
        !sum.cmpne(sum).or(sum.abs().cmpeq(infinity)).any(),
        "finite sum"
    );
}

/// Independent scalar association; no production array helper or pair wrapper.
fn canonical_scalar(input: f32) -> (f32, f32) {
    let (mantissa, exponent) = reduce_log_arg(F32x1::splat(input));
    let offset = f64::from(f32::from_bits(mantissa.to_bits())) - 1.0;
    let step = offset / (2.0 + offset);
    let square = step * step;

    let mut polynomial =
        f64::from(LOG2_C_HI[LOG2_TERMS - 1]) + f64::from(LOG2_C_LO[LOG2_TERMS - 1]);
    for index in (0..LOG2_TERMS - 1).rev() {
        polynomial *= square;
        polynomial += f64::from(LOG2_C_HI[index]) + f64::from(LOG2_C_LO[index]);
    }

    let logarithm = f64::from(f32::from_bits(exponent.to_bits())) + step * polynomial;
    let high = logarithm as f32;
    (high, (logarithm - f64::from(high)) as f32)
}

fn logarithm_enclosure(actual: (f32, f32), input: f32) {
    let (mantissa, exponent) = reduce_log_arg(F32x1::splat(input));
    let offset = f64::from(f32::from_bits(mantissa.to_bits())) - 1.0;
    let step = offset / (2.0 + offset);
    let square = step * step;

    assert!((0.0..=0.029_438).contains(&square));

    let mut reference = f64::from(LOG2_C_HI[LOG2_TERMS - 1]) + f64::from(LOG2_C_LO[LOG2_TERMS - 1]);
    for index in (0..LOG2_TERMS - 1).rev() {
        // TEST ONLY: one correctly rounded FMA; production keeps separate ops.
        reference = reference.mul_add(
            square,
            f64::from(LOG2_C_HI[index]) + f64::from(LOG2_C_LO[index]),
        );
    }

    reference = step.mul_add(reference, f64::from(f32::from_bits(exponent.to_bits())));

    // The complete production local bound is 7.2e-15 relative. Separately,
    // this FMA reference's division/square/gamma10/final merge, coefficient
    // approximation and series tail are enclosed by 3e-15; reconstruction
    // contributes <=2^-53. Sum <1.1e-14. This is not a power/VJP certificate.
    let reconstructed = f64::from(actual.0) + f64::from(actual.1);
    assert!(
        (reconstructed - reference).abs() <= 1.1e-14 * reference.abs(),
        "logarithm enclosure"
    );
}

fn check_inputs<L: Lanes>(inputs: &[f32; 32]) {
    const { assert!(L::WIDTH <= 32) };

    // SAFETY: the initialized array covers every active lane; callers gate ISA.
    let input = unsafe { L::load(inputs.as_ptr()) };
    let (mantissa, _) = reduce_log_arg(input);
    let offset = mantissa.sub(L::splat(1.0));
    assert_fast_sum_domain(L::splat(2.0), offset);
    let denominator = original_sum(L::splat(2.0), offset);
    let result = log2_positive_pair(input);
    let control = original_pipeline(input);

    let mut high = [0.0f32; 32];
    let mut low = [0.0f32; 32];
    let mut old_high = [0.0f32; 32];
    let mut offsets = [0.0f32; 32];
    let mut denom_high = [0.0f32; 32];
    let mut denom_low = [0.0f32; 32];

    // SAFETY: all initialized arrays cover the bounded ordinary or paired width.
    unsafe {
        result.0.store(high.as_mut_ptr());
        result.1.store(low.as_mut_ptr());
        control.0.store(old_high.as_mut_ptr());
        offset.store(offsets.as_mut_ptr());
        denominator.0.store(denom_high.as_mut_ptr());
        denominator.1.store(denom_low.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        let expected = canonical_scalar(inputs[lane]);
        assert_eq!(high[lane].to_bits(), expected.0.to_bits(), "canonical high");
        assert_eq!(low[lane].to_bits(), expected.1.to_bits(), "canonical low");
        assert_eq!(
            f64::from(denom_high[lane]) + f64::from(denom_low[lane]),
            2.0 + f64::from(offsets[lane]),
            "exact F64 denominator"
        );
        logarithm_enclosure((high[lane], low[lane]), inputs[lane]);
        // High-word control; neither frozen bits nor a pow oracle.
        assert!(high[lane].to_bits().abs_diff(old_high[lane].to_bits()) <= 1);
    }
}

fn exponent_edges<L: Lanes>() {
    let mantissas = [
        0,
        1,
        0x0035_04f2,
        0x0035_04f3,
        0x0040_0000,
        0x007f_fffe,
        0x007f_ffff,
    ];

    let mut values = Vec::new();

    for biased in 1..=254u32 {
        for mantissa in mantissas {
            values.push(f32::from_bits(biased << 23 | mantissa));
        }
    }

    for bit in 0..23 {
        for bits in [(1u32 << bit) - 1, 1 << bit, (1 << bit) + 1] {
            if bits > 0 {
                values.push(f32::from_bits(bits));
            }
        }
    }

    values.push(f32::from_bits(0x007f_ffff));

    for chunk in values.chunks(L::WIDTH) {
        let mut inputs = [1.0f32; 32];
        for (lane, input) in inputs[..L::WIDTH].iter_mut().enumerate() {
            *input = chunk[lane % chunk.len()];
        }
        check_inputs::<L>(&inputs);
    }

    for exponent in -149..=127 {
        let bits = if exponent < -126 {
            1u32 << (exponent + 149)
        } else {
            ((exponent + 127) as u32) << 23
        };
        let input = f32::from_bits(bits);
        let expected = exponent as f32;
        let actual = canonical_scalar(input);
        assert_eq!(actual.0.to_bits(), expected.to_bits());
        assert_eq!(actual.1.to_bits(), 0);
    }
}

fn every_mantissa<L: Lanes>() {
    for scaled in [false, true] {
        for index in (0..1usize << 23).step_by(L::WIDTH) {
            let mut inputs = [1.0f32; 32];
            for (lane, input) in inputs[..L::WIDTH].iter_mut().enumerate() {
                let mantissa = (index + lane) as u32;
                let biased = if scaled { mantissa % 254 + 1 } else { 127 };
                *input = f32::from_bits(biased << 23 | mantissa);
            }
            check_inputs::<L>(&inputs);
        }
    }
}

fn every_paired_mantissa<L: Lanes>() {
    for scaled in [false, true] {
        for index in (0..1usize << 23).step_by(L::WIDTH) {
            let mut inputs = [1.0f32; 32];
            for lane in 0..L::WIDTH {
                let mantissa = (index + lane) as u32;
                let biased = if scaled { mantissa % 254 + 1 } else { 127 };
                let reverse_biased = if scaled { 255 - biased } else { 127 };
                inputs[lane] = f32::from_bits(biased << 23 | mantissa);
                inputs[L::WIDTH + lane] =
                    f32::from_bits(reverse_biased << 23 | (0x007f_ffff - mantissa));
            }
            // Independent scalar references and distinct reversed components
            // catch copied/swapped forwarding; mixed k covers every exponent.
            check_inputs::<PairLanes<L>>(&inputs);
        }
    }
}

#[test]
fn literal_coefficients_have_exact_f64_sums() {
    for index in 0..LOG2_TERMS {
        let left = f64::from(LOG2_C_HI[index]);
        let right = f64::from(LOG2_C_LO[index]);
        let sum = left + right;
        let virtual_right = sum - left;
        let error = (left - (sum - virtual_right)) + (right - virtual_right);
        assert_eq!(error, 0.0);
    }
}

#[test]
#[should_panic(expected = "logarithm enclosure")]
fn logarithm_checker_rejects_a_perturbed_low_word() {
    logarithm_enclosure((1.0, 1.0e-8), 2.0);
}

#[test]
fn signed_zero_counterexample_rejects_unrestricted_fast_two_sum() {
    let one = F32x1::splat(1.0);
    let negative_zero = F32x1::splat(-0.0);
    let sum = one.add(negative_zero);
    assert_eq!(original_sum(one, negative_zero).1.to_bits(), 0);
    assert_eq!(negative_zero.sub(sum.sub(one)).to_bits(), 0x8000_0000);
    assert!(std::panic::catch_unwind(|| assert_fast_sum_domain(one, negative_zero)).is_err());
}

#[test]
fn pow_f64_all_mantissas_keep_canonical_words_and_local_enclosure() {
    exponent_edges::<F32x1>();
    exponent_edges::<PairLanes<F32x1>>();
    every_mantissa::<F32x1>();
    every_paired_mantissa::<F32x1>();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if Isa::Sse.host_available() {
            // SAFETY: the host has the required ISA and OS state.
            unsafe { sse_mantissas() };
        }
        if Isa::Avx2.host_available() {
            // SAFETY: the host has AVX2/FMA and the required OS state.
            unsafe { avx2_mantissas() };
        }
        if Isa::Avx512.host_available() {
            // SAFETY: the host has the required ISA and OS state.
            unsafe { avx512_mantissas() };
        }
    }
}

/// # Safety
/// The host supports SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse_mantissas() {
    exponent_edges::<crate::ops::shared::lanes::F32x4>();
    exponent_edges::<PairLanes<crate::ops::shared::lanes::F32x4>>();
    every_mantissa::<crate::ops::shared::lanes::F32x4>();
    every_paired_mantissa::<crate::ops::shared::lanes::F32x4>();
}

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_mantissas() {
    exponent_edges::<crate::ops::shared::lanes::F32x8>();
    exponent_edges::<PairLanes<crate::ops::shared::lanes::F32x8>>();
    every_mantissa::<crate::ops::shared::lanes::F32x8>();
    every_paired_mantissa::<crate::ops::shared::lanes::F32x8>();
}

/// # Safety
/// The host supports AVX-512F.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_mantissas() {
    exponent_edges::<crate::ops::shared::lanes::F32x16>();
    exponent_edges::<PairLanes<crate::ops::shared::lanes::F32x16>>();
    every_mantissa::<crate::ops::shared::lanes::F32x16>();
    every_paired_mantissa::<crate::ops::shared::lanes::F32x16>();
}
