//! Single-core FMA peak probes. Measured rates; chains sized to hide FMA latency.

use std::hint::black_box;
use std::time::Instant;

use super::{Peak, median};

pub(super) fn scalar_peak(repeats: u32) -> Peak {
    let mut samples = Vec::new();
    for _ in 0..repeats {
        samples.push(scalar_flops());
    }

    Peak {
        isa: "scalar",
        flops_per_second: median(&samples),
    }
}

pub(super) fn scalar_flops() -> f64 {
    let iterations = fit_scalar();
    let started = Instant::now();
    let value = scalar_body(iterations);
    let seconds = started.elapsed().as_secs_f64().max(1e-9);
    black_box(value);

    if !value.is_finite() {
        return 0.0;
    }

    (iterations as f64) * SCALAR_FLOPS_PER_TRIP / seconds
}

fn fit_scalar() -> u64 {
    let started = Instant::now();
    let value = scalar_body(20_000);
    black_box(value);
    let nanos = started.elapsed().as_nanos().max(1) as f64;
    ((20_000.0 * 20_000_000.0) / nanos) as u64
}

/// Twelve independent scalar chains, one FMA (or mul + add) per chain per trip.
const SCALAR_CHAINS: usize = 12;
const SCALAR_FLOPS_PER_TRIP: f64 = 2.0 * SCALAR_CHAINS as f64;

/// Scalar peak in the form the scalar kernels issue: FMA3 `vfmadd231ss` when
/// the host has FMA, else `mulss` + `addss`. Twelve chains cover FMA latency
/// (4 cycles) × 2 ports; inline asm keeps LLVM from vectorizing the lanes.
fn scalar_body(iterations: u64) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: fma was detected on this host.
            return unsafe { scalar_fma_body(iterations) };
        }
        scalar_sse_body(iterations)
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        scalar_portable_body(iterations)
    }
}

#[cfg(target_arch = "x86_64")]
fn scalar_seed() -> [f32; SCALAR_CHAINS] {
    let mut acc = [1.0f32; SCALAR_CHAINS];
    for (index, lane) in acc.iter_mut().enumerate() {
        *lane += index as f32 * 1.0e-3;
    }
    acc
}

/// # Safety
///
/// The caller must have detected `fma` on this host.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn scalar_fma_body(iterations: u64) -> f32 {
    let factor = black_box(0.999_999f32);
    let addend = black_box(1.0e-7f32);

    let [
        mut a0,
        mut a1,
        mut a2,
        mut a3,
        mut a4,
        mut a5,
        mut a6,
        mut a7,
        mut a8,
        mut a9,
        mut a10,
        mut a11,
    ] = scalar_seed();

    for _ in 0..iterations {
        // SAFETY: register-only FMA3 on detected hardware; no memory or stack access.
        unsafe {
            std::arch::asm!(
                "vfmadd231ss {a0}, {f}, {c}",
                "vfmadd231ss {a1}, {f}, {c}",
                "vfmadd231ss {a2}, {f}, {c}",
                "vfmadd231ss {a3}, {f}, {c}",
                "vfmadd231ss {a4}, {f}, {c}",
                "vfmadd231ss {a5}, {f}, {c}",
                "vfmadd231ss {a6}, {f}, {c}",
                "vfmadd231ss {a7}, {f}, {c}",
                "vfmadd231ss {a8}, {f}, {c}",
                "vfmadd231ss {a9}, {f}, {c}",
                "vfmadd231ss {a10}, {f}, {c}",
                "vfmadd231ss {a11}, {f}, {c}",
                a0 = inout(xmm_reg) a0, a1 = inout(xmm_reg) a1, a2 = inout(xmm_reg) a2,
                a3 = inout(xmm_reg) a3, a4 = inout(xmm_reg) a4, a5 = inout(xmm_reg) a5,
                a6 = inout(xmm_reg) a6, a7 = inout(xmm_reg) a7, a8 = inout(xmm_reg) a8,
                a9 = inout(xmm_reg) a9, a10 = inout(xmm_reg) a10, a11 = inout(xmm_reg) a11,
                f = in(xmm_reg) factor, c = in(xmm_reg) addend,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11
}

#[cfg(target_arch = "x86_64")]
fn scalar_sse_body(iterations: u64) -> f32 {
    let factor = black_box(0.999_999f32);
    let addend = black_box(1.0e-7f32);

    let [
        mut a0,
        mut a1,
        mut a2,
        mut a3,
        mut a4,
        mut a5,
        mut a6,
        mut a7,
        mut a8,
        mut a9,
        mut a10,
        mut a11,
    ] = scalar_seed();

    for _ in 0..iterations {
        // SAFETY: register-only SSE scalar math; SSE2 is baseline on x86_64.
        unsafe {
            std::arch::asm!(
                "mulss {a0}, {f}", "addss {a0}, {c}",
                "mulss {a1}, {f}", "addss {a1}, {c}",
                "mulss {a2}, {f}", "addss {a2}, {c}",
                "mulss {a3}, {f}", "addss {a3}, {c}",
                "mulss {a4}, {f}", "addss {a4}, {c}",
                "mulss {a5}, {f}", "addss {a5}, {c}",
                "mulss {a6}, {f}", "addss {a6}, {c}",
                "mulss {a7}, {f}", "addss {a7}, {c}",
                "mulss {a8}, {f}", "addss {a8}, {c}",
                "mulss {a9}, {f}", "addss {a9}, {c}",
                "mulss {a10}, {f}", "addss {a10}, {c}",
                "mulss {a11}, {f}", "addss {a11}, {c}",
                a0 = inout(xmm_reg) a0, a1 = inout(xmm_reg) a1, a2 = inout(xmm_reg) a2,
                a3 = inout(xmm_reg) a3, a4 = inout(xmm_reg) a4, a5 = inout(xmm_reg) a5,
                a6 = inout(xmm_reg) a6, a7 = inout(xmm_reg) a7, a8 = inout(xmm_reg) a8,
                a9 = inout(xmm_reg) a9, a10 = inout(xmm_reg) a10, a11 = inout(xmm_reg) a11,
                f = in(xmm_reg) factor, c = in(xmm_reg) addend,
                options(nomem, nostack, preserves_flags),
            );
        }
    }

    a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11
}

#[cfg(not(target_arch = "x86_64"))]
fn scalar_portable_body(iterations: u64) -> f32 {
    let factor = black_box(0.999_999f32);
    let addend = black_box(1.0e-7f32);
    let mut acc = [1.0f32; SCALAR_CHAINS];

    for _ in 0..iterations {
        for lane in &mut acc {
            *lane = lane.mul_add(factor, addend);
        }
    }

    acc.iter().sum()
}

pub(super) fn vector_peak(repeats: u32) -> Option<Peak> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut samples = Vec::new();
            for _ in 0..repeats {
                samples.push(avx2_flops());
            }

            let flops_per_second = median(&samples);

            if !accept_avx2_peak(flops_per_second) {
                return None;
            }

            return Some(Peak {
                isa: "avx2",
                flops_per_second,
            });
        }
    }

    let _ = repeats;
    None
}

/// Credible single-core AVX2 FMA peak on this class of host. Outside this
/// window the chain was optimized away or the clock is not a peak sample.
pub(super) fn accept_avx2_peak(flops_per_second: f64) -> bool {
    (1.0e10..=5.0e11).contains(&flops_per_second)
}

#[cfg(target_arch = "x86_64")]
pub(super) fn avx2_flops() -> f64 {
    let iterations = 5_000_000u64;
    let started = Instant::now();

    // SAFETY: avx2 and fma were detected on this host before the call.
    let value = unsafe { avx2_body(iterations) };
    let seconds = started.elapsed().as_secs_f64().max(1e-9);

    if !value.is_finite() {
        return 0.0;
    }

    (iterations as f64) * AVX2_CHAINS as f64 * 8.0 * 2.0 / seconds
}

/// Independent 8-lane FMA chains: ≥ FMA latency (4) × ports (2) with margin.
#[cfg(target_arch = "x86_64")]
const AVX2_CHAINS: usize = 12;

/// Twelve independent AVX2 FMA accumulators.
///
/// # Safety
///
/// The caller must have detected `avx2` and `fma` on this host.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_body(iterations: u64) -> f32 {
    // SAFETY: AVX2 and FMA intrinsics run only when those features were detected.
    unsafe {
        use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_set1_ps, _mm256_storeu_ps};

        // Non-unit factor keeps a true dependence chain so LLVM cannot delete the
        // loop; sink only the final reduction (no per-op black_box — that capped
        // the probe near 30 GF/s and made GEMM appear >100% of peak).
        let factor = _mm256_set1_ps(1.000_000_1);
        let addend = _mm256_set1_ps(1.0e-10);
        let mut acc = [_mm256_set1_ps(1.0); AVX2_CHAINS];
        let mut index = 0u64;

        while index < iterations {
            for lane in &mut acc {
                *lane = _mm256_fmadd_ps(*lane, factor, addend);
            }
            index += 1;
        }

        let mut reduced = acc[0];
        for &lane in &acc[1..] {
            reduced = _mm256_add_ps(reduced, lane);
        }

        let mut out = [0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), reduced);
        black_box(out[0] + out[1] + out[2] + out[3])
    }
}
