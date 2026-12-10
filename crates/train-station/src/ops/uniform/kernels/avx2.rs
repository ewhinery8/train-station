//! AVX2 four-lane SplitMix word generation and exact integer-to-binary64 conversion.
//!
//! AVX2 has no 64-bit multiply, so each finalizer multiply is built from three 32-bit
//! products. Every function needs AVX2 and is safe to call only from a function that enables it.

use crate::ops::shared::arch;
use crate::ops::uniform::kernels::lanes::{GOLDEN, SUBSTREAM, Stream};

/// Samples per register.
pub(crate) const LANES: usize = 4;

/// A constant multiplier split into 32-bit halves for `_mm256_mul_epu32`.
#[derive(Clone, Copy)]
pub(crate) struct Multiplier {
    low: arch::__m256i,
    high: arch::__m256i,
}

/// The two SplitMix64 finalizer multipliers.
#[derive(Clone, Copy)]
pub(crate) struct Mixer {
    first: Multiplier,
    second: Multiplier,
}

#[target_feature(enable = "avx2")]
#[inline]
fn multiplier(constant: u64) -> Multiplier {
    Multiplier {
        low: arch::_mm256_set1_epi64x((constant & 0xffff_ffff) as i64),
        high: arch::_mm256_set1_epi64x((constant >> 32) as i64),
    }
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn mixer() -> Mixer {
    Mixer {
        first: multiplier(0xbf58_476d_1ce4_e5b9),
        second: multiplier(0x94d0_49bb_1331_11eb),
    }
}

/// Low 64 bits of `value * constant` in each lane.
#[target_feature(enable = "avx2")]
#[inline]
fn multiply(value: arch::__m256i, constant: Multiplier) -> arch::__m256i {
    let value_high = arch::_mm256_srli_epi64::<32>(value);
    // Only the low 32 bits of the cross terms survive the shift by 32.
    let cross = arch::_mm256_add_epi64(
        arch::_mm256_mul_epu32(value_high, constant.low),
        arch::_mm256_mul_epu32(value, constant.high),
    );

    arch::_mm256_add_epi64(
        arch::_mm256_mul_epu32(value, constant.low),
        arch::_mm256_slli_epi64::<32>(cross),
    )
}

/// `mix` of every lane's pre-mix argument.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn finalize(origins: arch::__m256i, mixer: Mixer) -> arch::__m256i {
    let value = arch::_mm256_xor_si256(origins, arch::_mm256_srli_epi64::<30>(origins));
    let value = multiply(value, mixer.first);
    let value = arch::_mm256_xor_si256(value, arch::_mm256_srli_epi64::<27>(value));
    let value = multiply(value, mixer.second);

    arch::_mm256_xor_si256(value, arch::_mm256_srli_epi64::<31>(value))
}

/// Retry-0 pre-mix arguments of samples `index..index + 4`, lowest sample in lane 0.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn origins(stream: Stream, index: usize) -> arch::__m256i {
    let first = stream.origin(index, 0);
    let lane = |offset: u64| first.wrapping_add(offset.wrapping_mul(GOLDEN)) as i64;

    arch::_mm256_set_epi64x(lane(3), lane(2), lane(1), lane(0))
}

/// Origins of the next four samples.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn next_block(origins: arch::__m256i) -> arch::__m256i {
    let step = (LANES as u64).wrapping_mul(GOLDEN) as i64;

    arch::_mm256_add_epi64(origins, arch::_mm256_set1_epi64x(step))
}

/// Origins of word `retry + 1` for the same samples.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn next_substream(origins: arch::__m256i) -> arch::__m256i {
    arch::_mm256_add_epi64(origins, arch::_mm256_set1_epi64x(SUBSTREAM as i64))
}

/// Unsigned 64-bit lanes to binary64 with one rounding, the same value as `as f64`.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn unsigned_to_f64(value: arch::__m256i) -> arch::__m256d {
    // The high half rides in the low mantissa bits of 2^84 and the low half of 2^52, so each
    // half converts exactly; subtracting the biases leaves `high * 2^32` and `low` to add.
    let high = arch::_mm256_or_si256(
        arch::_mm256_srli_epi64::<32>(value),
        arch::_mm256_set1_epi64x(0x4530_0000_0000_0000),
    );
    let low = arch::_mm256_or_si256(
        arch::_mm256_and_si256(value, arch::_mm256_set1_epi64x(0xffff_ffff)),
        arch::_mm256_set1_epi64x(0x4330_0000_0000_0000),
    );
    let bias = f64::from_bits(0x4530_0000_0000_0000) + f64::from_bits(0x4330_0000_0000_0000);
    let high = arch::_mm256_sub_pd(arch::_mm256_castsi256_pd(high), arch::_mm256_set1_pd(bias));

    arch::_mm256_add_pd(high, arch::_mm256_castsi256_pd(low))
}

/// `(word >> shift) as f64 / 2^(64 - shift)` per lane. Both steps are exact for `shift >= 11`.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn unit_interval(words: arch::__m256i, shift: u32) -> arch::__m256d {
    let count = arch::_mm_cvtsi32_si128(shift as i32);
    let integers = unsigned_to_f64(arch::_mm256_srl_epi64(words, count));
    let reciprocal = 1.0 / (1u64 << (64 - shift)) as f64;

    arch::_mm256_mul_pd(integers, arch::_mm256_set1_pd(reciprocal))
}
