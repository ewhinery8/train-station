//! Lane-generic packed softmax and log-softmax normalization.

use crate::ops::shared::canonical::maxsum::MaxSum;
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::simd::Isa;

/// # Safety
/// The pointers cover `count` initialized input and exclusive output F32 slots;
/// the spans do not overlap, and the host supports `isa`. For `LOG`, `shift` is
/// `ln(statistics.sum)`; otherwise it is unused.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn normalize<const LOG: bool>(
    isa: Option<Isa>,
    pointers: (*const f32, *mut f32),
    count: usize,
    statistics: MaxSum,
    shift: f32,
) {
    // Exceptional arithmetic retains the scalar path's NaN bits.
    let isa = if statistics.max.is_finite() {
        isa
    } else {
        None
    };

    // SAFETY: the caller proves the spans and ISA; each body writes exactly count elements.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Sse) => sse::<LOG>(pointers, count, statistics, shift),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx2) => avx2::<LOG>(pointers, count, statistics, shift),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx512) => avx512::<LOG>(pointers, count, statistics, shift),
            _ => packed::<F32x1, LOG>(pointers, count, statistics, shift),
        }
    }
}

macro_rules! normalize_kernel {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled target features; pointers cover disjoint initialized
        /// input and exclusive output spans of `count` F32 slots.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name<const LOG: bool>(
            pointers: (*const f32, *mut f32),
            count: usize,
            statistics: MaxSum,
            shift: f32,
        ) {
            // SAFETY: the caller proves the spans; this region supplies the lane features.
            unsafe { packed::<$lanes, LOG>(pointers, count, statistics, shift) };
        }
    };
}

normalize_kernel!(sse, "sse2", crate::ops::shared::lanes::F32x4);
normalize_kernel!(avx2, "avx2,fma", crate::ops::shared::lanes::F32x8);
normalize_kernel!(avx512, "avx512f", crate::ops::shared::lanes::F32x16);

/// # Safety
/// Pointers cover disjoint initialized input and exclusive output spans of `count` F32 slots,
/// and the host supports `L`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn packed<L: Lanes, const LOG: bool>(
    (source, destination): (*const f32, *mut f32),
    count: usize,
    statistics: MaxSum,
    shift: f32,
) {
    // SAFETY: the caller proves the spans; full-width loads/stores are bounded by count.
    unsafe {
        let mut index = 0;
        while index + L::WIDTH <= count {
            let values = L::load(source.add(index));
            result::<L, LOG>(values, statistics, shift).store(destination.add(index));
            index += L::WIDTH;
        }

        while index < count {
            let value = F32x1::load(source.add(index));
            result::<F32x1, LOG>(value, statistics, shift).store(destination.add(index));
            index += 1;
        }
    }
}

/// Divides `count` kept `exp(x - max)` terms by the row sum, in place: the quotient
/// [`normalize`] forms, without forming the exponential again.
///
/// # Safety
/// `destination` covers `count` initialized exclusive F32 slots and the host supports `isa`.
pub(crate) unsafe fn scale(isa: Option<Isa>, (destination, count): (*mut f32, usize), sum: f32) {
    // SAFETY: the caller proves the span and the ISA.
    unsafe {
        match isa {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Sse) => scale_sse(destination, count, sum),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx2) => scale_avx2(destination, count, sum),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Some(Isa::Avx512) => scale_avx512(destination, count, sum),
            _ => scaled::<F32x1>(destination, count, sum),
        }
    }
}

macro_rules! scale_kernel {
    ($name:ident, $feature:literal, $lanes:ty) => {
        /// # Safety
        /// The host supports the enabled target features; `destination` covers `count`
        /// initialized exclusive F32 slots.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name(destination: *mut f32, count: usize, sum: f32) {
            // SAFETY: the caller proves the span; this region supplies the lane features.
            unsafe { scaled::<$lanes>(destination, count, sum) };
        }
    };
}

scale_kernel!(scale_sse, "sse2", crate::ops::shared::lanes::F32x4);
scale_kernel!(scale_avx2, "avx2,fma", crate::ops::shared::lanes::F32x8);
scale_kernel!(scale_avx512, "avx512f", crate::ops::shared::lanes::F32x16);

/// # Safety
/// `destination` covers `count` initialized exclusive F32 slots and the host supports `L`.
#[inline(always)]
unsafe fn scaled<L: Lanes>(destination: *mut f32, count: usize, sum: f32) {
    // SAFETY: full-width loads and stores are bounded by `count`.
    unsafe {
        let divisor = L::splat(sum);
        let mut index = 0;
        while index + L::WIDTH <= count {
            let slot = destination.add(index);
            L::load(slot).div(divisor).store(slot);
            index += L::WIDTH;
        }

        while index < count {
            let slot = destination.add(index);
            slot.write_unaligned(slot.read_unaligned() / sum);
            index += 1;
        }
    }
}

#[inline(always)]
fn result<L: Lanes, const LOG: bool>(values: L, statistics: MaxSum, shift: f32) -> L {
    if LOG {
        if statistics.max.is_finite() {
            values.sub(L::splat(statistics.max)).sub(L::splat(shift))
        } else {
            L::splat(f32::NAN)
        }
    } else {
        exp_lanes(values.sub(L::splat(statistics.max))).div(L::splat(statistics.sum))
    }
}

#[cfg(test)]
mod tests;
