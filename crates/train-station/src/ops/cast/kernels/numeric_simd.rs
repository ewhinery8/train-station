//! Finite SIMD cast table. Unsupported pairs retain the portable table, including direct
//! F64-to-half rounding and fallible integer narrowing. Each body streams straight into the
//! output; scalar cleanup uses the same conversion rule as the portable table.

use super::table::Entry;
use crate::dtype::NumericKind;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::cast::mode::CastMode;
use crate::ops::cast::mode::CastPlan;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;

/// Select once per invocation, including the independent F16C feature guard.
pub(in crate::ops::cast) fn entry(source: NumericKind, plan: CastPlan, isa: u8) -> Option<Entry> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use NumericKind::{Bf16, Bool, F16, F32, F64, I8, I16, I32, I64, U8, U16, U32, U64};
        let block = match (isa, source, plan.target) {
            (1, I32, F32) => i32_f32_sse as super::table::Block,
            (1, I32, F64) => i32_f64_sse,
            (2, I32, F32) => i32_f32_avx2,
            (2, I32, F64) => i32_f64_avx2,
            (2, F32, I32) => {
                let block = match plan.mode {
                    CastMode::Exact => f32_i32::<0>,
                    CastMode::Truncate => f32_i32::<1>,
                    CastMode::Saturate => f32_i32::<2>,
                };
                return Some(Entry {
                    block,
                    ..*super::table::entry(source, plan)?
                });
            }
            (2, Bool | U8, U16 | I16) => u8_u16,
            (2, Bool | U8, U32 | I32) => u8_u32,
            (2, Bool | U8, U64 | I64) => u8_u64,
            (2, I8, I16) => i8_i16,
            (2, I8, I32) => i8_i32,
            (2, I8, I64) => i8_i64,
            (2, U16, U32 | I32) => u16_u32,
            (2, U16, U64 | I64) => u16_u64,
            (2, I16, I32) => i16_i32,
            (2, I16, I64) => i16_i64,
            (2, U32, U64 | I64) => u32_u64,
            (2, I32, I64) => i32_i64,
            (2, F32, Bf16) => super::half_simd::narrow_bf16,
            (2, Bf16, F32) => super::half_simd::widen_bf16,
            (2, F32, F16) if std::is_x86_feature_detected!("f16c") => super::half_simd::narrow_f16,
            (2, F16, F32) if std::is_x86_feature_detected!("f16c") => super::half_simd::widen_f16,
            _ => return None,
        };

        Some(Entry {
            block,
            locate: None,
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (source, plan, isa);
        None
    }
}

/// Generate a widening integer body; every admitted source value fits the target.
macro_rules! widening {
    ($name:ident, $source:ty, $target:ty, $load:ident, $convert:ident) => {
        /// # Safety
        /// AVX2 is present; source and exclusive destination contain `count` elements.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = "avx2")]
        unsafe fn $name(source: *const u8, destination: *mut u8, count: usize) -> bool {
            let source = source.cast::<$source>();
            let destination = destination.cast::<$target>();
            const LANES: usize = 32 / size_of::<$target>();

            let mut index = 0;
            while index + LANES <= count {
                // SAFETY: the load reads exactly LANES source elements; the store writes
                // LANES output elements, both inside the caller's spans. No alignment needed.
                unsafe {
                    let values = $load(source.add(index).cast());
                    arch::_mm256_storeu_si256(
                        destination.add(index).cast(),
                        arch::$convert(values),
                    );
                }
                index += LANES;
            }

            for index in index..count {
                // SAFETY: scalar cleanup stays inside both spans.
                unsafe {
                    destination
                        .add(index)
                        .write_unaligned(source.add(index).read_unaligned() as $target);
                }
            }

            false
        }
    };
}

/// # Safety
/// `source` addresses 16 initialized bytes; SSE2 is present.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn load16(source: *const u8) -> arch::__m128i {
    // SAFETY: the caller establishes the span and ISA; unaligned loads are permitted.
    unsafe { arch::_mm_loadu_si128(source.cast()) }
}

/// # Safety
/// `source` addresses 8 initialized bytes; SSE2 is present.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn load8(source: *const u8) -> arch::__m128i {
    // SAFETY: the caller establishes the span and ISA; unaligned loads are permitted.
    unsafe { arch::_mm_loadl_epi64(source.cast()) }
}

/// # Safety
/// `source` addresses 4 initialized bytes; SSE2 is present.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn load4(source: *const u8) -> arch::__m128i {
    // SAFETY: the caller establishes the span and ISA; the scalar read is unaligned.
    unsafe { arch::_mm_cvtsi32_si128(source.cast::<i32>().read_unaligned()) }
}

widening!(u8_u16, u8, u16, load16, _mm256_cvtepu8_epi16);
widening!(u8_u32, u8, u32, load8, _mm256_cvtepu8_epi32);
widening!(u8_u64, u8, u64, load4, _mm256_cvtepu8_epi64);
widening!(i8_i16, i8, i16, load16, _mm256_cvtepi8_epi16);
widening!(i8_i32, i8, i32, load8, _mm256_cvtepi8_epi32);
widening!(i8_i64, i8, i64, load4, _mm256_cvtepi8_epi64);
widening!(u16_u32, u16, u32, load16, _mm256_cvtepu16_epi32);
widening!(u16_u64, u16, u64, load8, _mm256_cvtepu16_epi64);
widening!(i16_i32, i16, i32, load16, _mm256_cvtepi16_epi32);
widening!(i16_i64, i16, i64, load8, _mm256_cvtepi16_epi64);
widening!(u32_u64, u32, u64, load16, _mm256_cvtepu32_epi64);
widening!(i32_i64, i32, i64, load16, _mm256_cvtepi32_epi64);

macro_rules! integer_float {
    ($name:ident, $feature:literal, $target:ty, $lanes:literal, $load:ident, $convert:ident, $store:ident) => {
        /// # Safety
        /// The named ISA is present; source and exclusive destination contain `count` elements.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(source: *const u8, destination: *mut u8, count: usize) -> bool {
            let source = source.cast::<i32>();
            let destination = destination.cast::<$target>();

            let mut index = 0;
            while index + $lanes <= count {
                // SAFETY: the load/store cover exactly $lanes elements within both spans.
                unsafe {
                    let values = arch::$load(source.add(index).cast());
                    arch::$store(destination.add(index), arch::$convert(values));
                }
                index += $lanes;
            }

            for index in index..count {
                // SAFETY: scalar cleanup stays within both spans.
                unsafe {
                    destination
                        .add(index)
                        .write_unaligned(source.add(index).read_unaligned() as $target);
                }
            }

            false
        }
    };
}

integer_float!(
    i32_f32_sse,
    "sse2",
    f32,
    4,
    _mm_loadu_si128,
    _mm_cvtepi32_ps,
    _mm_storeu_ps
);
integer_float!(
    i32_f64_sse,
    "sse2",
    f64,
    2,
    _mm_loadl_epi64,
    _mm_cvtepi32_pd,
    _mm_storeu_pd
);
integer_float!(
    i32_f32_avx2,
    "avx2",
    f32,
    8,
    _mm256_loadu_si256,
    _mm256_cvtepi32_ps,
    _mm256_storeu_ps
);
integer_float!(
    i32_f64_avx2,
    "avx2",
    f64,
    4,
    _mm_loadu_si128,
    _mm256_cvtepi32_pd,
    _mm256_storeu_pd
);

/// # Safety
/// AVX2 is present; source and exclusive destination contain `count` F32/I32 elements.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn f32_i32<const MODE: u8>(source: *const u8, destination: *mut u8, count: usize) -> bool {
    let mut index = 0;
    let mut flagged = false;
    while index + 8 <= count {
        // SAFETY: each unaligned load/store covers eight elements inside the spans.
        unsafe {
            let values = arch::_mm256_loadu_ps(source.cast::<f32>().add(index));
            let low = arch::_mm256_set1_ps(-2147483648.0);
            let high = arch::_mm256_set1_ps(2147483648.0);

            let in_range = arch::_mm256_and_ps(
                arch::_mm256_cmp_ps::<{ arch::_CMP_GE_OQ }>(values, low),
                arch::_mm256_cmp_ps::<{ arch::_CMP_LT_OQ }>(values, high),
            );

            let mut converted = arch::_mm256_cvttps_epi32(values);
            if MODE == CastMode::Saturate as u8 {
                let above = arch::_mm256_castps_si256(arch::_mm256_cmp_ps::<{ arch::_CMP_GE_OQ }>(
                    values, high,
                ));
                converted =
                    arch::_mm256_blendv_epi8(converted, arch::_mm256_set1_epi32(i32::MAX), above);
                let nan = arch::_mm256_castps_si256(arch::_mm256_cmp_ps::<{ arch::_CMP_UNORD_Q }>(
                    values, values,
                ));
                converted = arch::_mm256_andnot_si256(nan, converted);
            } else {
                let accepted = if MODE == CastMode::Exact as u8 {
                    arch::_mm256_and_ps(
                        in_range,
                        arch::_mm256_cmp_ps::<{ arch::_CMP_EQ_OQ }>(
                            values,
                            arch::_mm256_cvtepi32_ps(converted),
                        ),
                    )
                } else {
                    in_range
                };
                flagged |= arch::_mm256_movemask_ps(accepted) != 0xff;
            }

            arch::_mm256_storeu_si256(destination.cast::<i32>().add(index).cast(), converted);
        }
        index += 8;
    }

    let plan = CastPlan {
        target: NumericKind::I32,
        mode: match MODE {
            0 => CastMode::Exact,
            1 => CastMode::Truncate,
            _ => CastMode::Saturate,
        },
    };
    let scalar = super::table::entry(NumericKind::F32, plan).expect("F32 to I32 table cell");

    // SAFETY: cleanup covers only the remaining initialized input and exclusive output slots.
    flagged
        | unsafe {
            (scalar.block)(
                source.add(index * 4),
                destination.add(index * 4),
                count - index,
            )
        }
}
