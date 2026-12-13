//! Comparison tiles retain native indices and reload the selected stored encoding.

#[cfg(target_arch = "x86_64")]
use std::marker::PhantomData;

use crate::dtype::{Bf16, Element, F16, Half};
use crate::ops::min::real::better;
#[cfg(target_arch = "x86_64")]
use crate::ops::shared::lane_ops::CompareLanes;
#[cfg(target_arch = "x86_64")]
use crate::ops::shared::lanes::{F32x4, F32x8, F64x2, F64x4};
#[cfg(target_arch = "x86_64")]
use crate::ops::shared::lanes::{LaneMask, Lanes};
use crate::ops::shared::simd::Isa;

pub(super) trait Real: Element {
    fn number(self) -> f64;
    fn from_number(value: f64) -> Self;
    fn divided(self, count: usize) -> Self;
    fn packed(values: &[Self], mode: (bool, Option<Isa>)) -> usize;
    #[inline]
    fn width(isa: Option<Isa>) -> usize {
        if !cfg!(target_arch = "x86_64") {
            return 1;
        }

        match isa {
            Some(Isa::Sse) => {
                if size_of::<Self>() == 8 {
                    2
                } else {
                    4
                }
            }
            Some(Isa::Avx2) => {
                if size_of::<Self>() == 8 {
                    4
                } else {
                    8
                }
            }
            _ => 1,
        }
    }
    /// # Safety
    /// The pointer holds a complete ISA-width vector at every nonzero, stride-separated step.
    /// The selected ISA is available and the source lease remains live.
    unsafe fn independent(
        pointer: *const Self,
        shape: (usize, usize),
        mode: (bool, Option<Isa>),
    ) -> [usize; 8];
}

macro_rules! primitive {
    ($element:ty, $scan:ident, $independent:ident, $number:expr, $from:expr) => {
        impl Real for $element {
            #[inline(always)]
            fn number(self) -> f64 {
                ($number)(self)
            }
            #[inline(always)]
            fn from_number(value: f64) -> Self {
                ($from)(value)
            }
            #[inline(always)]
            fn divided(self, count: usize) -> Self {
                self / count as Self
            }
            fn packed(values: &[Self], mode: (bool, Option<Isa>)) -> usize {
                $scan(values, mode)
            }
            /// # Safety
            /// Every stride-separated vector is in bounds and the selected ISA is available.
            unsafe fn independent(
                pointer: *const Self,
                shape: (usize, usize),
                mode: (bool, Option<Isa>),
            ) -> [usize; 8] {
                // SAFETY: caller established every vector's bounds, the ISA and lease lifetime.
                unsafe { $independent(pointer, shape, mode) }
            }
        }
    };
}
primitive!(f32, scalar, scalar_independent, f64::from, |value| value
    as f32);
primitive!(
    f64,
    double,
    double_independent,
    std::convert::identity,
    std::convert::identity
);

macro_rules! half {
    ($element:ty) => {
        impl Real for $element {
            #[inline(always)]
            fn number(self) -> f64 {
                f64::from(self.to_f32())
            }
            #[inline(always)]
            fn from_number(value: f64) -> Self {
                Self::from_f64(value)
            }
            #[inline(always)]
            fn divided(self, count: usize) -> Self {
                Self::from_f32(self.to_f32() / count as f32)
            }
            fn packed(values: &[Self], mode: (bool, Option<Isa>)) -> usize {
                half_scan(values, mode)
            }
            /// # Safety
            /// Every stride-separated vector is in bounds and the selected ISA is available.
            unsafe fn independent(
                pointer: *const Self,
                shape: (usize, usize),
                mode: (bool, Option<Isa>),
            ) -> [usize; 8] {
                // SAFETY: caller established every vector's bounds, the ISA and lease lifetime.
                unsafe { half_independent(pointer, shape, mode) }
            }
        }
    };
}
half!(F16);
half!(Bf16);

pub(super) fn scan_packed<E: Real>(values: &[E], mode: (bool, Option<Isa>)) -> usize {
    E::packed(values, mode)
}

fn scalar<E: Real>(values: &[E], mode: (bool, Option<Isa>)) -> usize {
    let mut index = 0;
    let mut best = values[0].number();

    for (step, value) in values.iter().enumerate().skip(1) {
        let next = value.number();
        if better(mode.0, best, next) {
            index = step;
            best = next;
        }
    }

    index
}

fn double(values: &[f64], mode: (bool, Option<Isa>)) -> usize {
    #[cfg(target_arch = "x86_64")]
    match mode.1 {
        // SAFETY: the owning kernel's supports gate proved SSE2 or AVX2 available.
        Some(Isa::Sse) => return unsafe { double_sse(values, mode.0) },
        // SAFETY: the owning kernel's supports gate proved AVX2 available.
        Some(Isa::Avx2) => return unsafe { double_avx2(values, mode.0) },
        _ => {}
    }

    scalar(values, mode)
}

fn half_scan<H: Half + Real>(values: &[H], mode: (bool, Option<Isa>)) -> usize {
    #[cfg(target_arch = "x86_64")]
    match mode.1 {
        // SAFETY: the owning kernel's supports gate proved SSE2 or AVX2 available.
        Some(Isa::Sse) => return unsafe { half_sse(values, mode.0) },
        // SAFETY: the owning kernel's supports gate proved AVX2 available.
        Some(Isa::Avx2) => return unsafe { half_avx2(values, mode.0) },
        _ => {}
    }

    scalar(values, mode)
}

#[cfg(target_arch = "x86_64")]
pub(super) trait Register<const CAPACITY: usize>: Copy {
    type Element: Copy;
    const WIDTH: usize;
    /// # Safety
    /// The pointer contains WIDTH initialized elements and the register ISA is available.
    unsafe fn load(pointer: *const Self::Element) -> Self;
    fn update(self, next: Self, minimum: bool) -> (Self, [u8; CAPACITY]);
    fn improves(best: Self::Element, next: Self::Element, minimum: bool) -> bool;
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Double<L>(L);

#[cfg(target_arch = "x86_64")]
impl<L: CompareLanes> Register<8> for Double<L> {
    type Element = f64;
    const WIDTH: usize = L::WIDTH;

    #[inline(always)]
    fn improves(best: f64, next: f64, minimum: bool) -> bool {
        better(minimum, best, next)
    }
    /// # Safety
    /// The pointer covers WIDTH initialized elements and the register ISA is available.
    #[inline(always)]
    unsafe fn load(pointer: *const f64) -> Self {
        // SAFETY: caller established bounds and register ISA.
        Self(unsafe { L::load(pointer) })
    }

    #[inline(always)]
    fn update(self, next: Self, minimum: bool) -> (Self, [u8; 8]) {
        let ordered = if minimum {
            next.0.cmplt(self.0)
        } else {
            next.0.cmpgt(self.0)
        };
        let first_nan = next.0.cmpne(next.0).and(self.0.cmpeq(self.0));
        let replace = ordered.or(first_nan);

        let mut flags = [0u8; 8];
        // SAFETY: array covers every F64 register's width, at most eight lanes.
        unsafe { L::store_bool_mask(replace, flags.as_mut_ptr()) };

        (Self(L::select(replace, next.0, self.0)), flags)
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct HalfRegister<H, L>(L, PhantomData<H>);

#[cfg(target_arch = "x86_64")]
impl<H: Half + Real, L: Lanes> Register<8> for HalfRegister<H, L> {
    type Element = H;
    const WIDTH: usize = L::WIDTH;

    #[inline(always)]
    fn improves(best: H, next: H, minimum: bool) -> bool {
        better(minimum, best.number(), next.number())
    }
    /// # Safety
    /// The pointer covers WIDTH initialized elements and the register ISA is available.
    #[inline(always)]
    unsafe fn load(pointer: *const H) -> Self {
        let mut values = [0.0f32; 8];
        for (index, value) in values.iter_mut().enumerate().take(L::WIDTH) {
            // SAFETY: caller established WIDTH initialized half elements.
            *value = unsafe { pointer.add(index).read_unaligned() }.widen();
        }

        // SAFETY: local array holds WIDTH initialized F32 lanes (SSE2 or AVX2).
        Self(unsafe { L::load(values.as_ptr()) }, PhantomData)
    }

    #[inline(always)]
    fn update(self, next: Self, minimum: bool) -> (Self, [u8; 8]) {
        let ordered = if minimum {
            next.0.cmplt(self.0)
        } else {
            next.0.cmpgt(self.0)
        };
        let first_nan = next.0.cmpne(next.0).and(self.0.cmpeq(self.0));
        let replace = ordered.or(first_nan);

        let mut flags = [0u8; 8];
        // SAFETY: only SSE2/AVX2 registers instantiate this adapter, at most eight lanes.
        unsafe { L::store_bool_mask(replace, flags.as_mut_ptr(), L::Mask::first_n(L::WIDTH)) };

        (Self(L::select(replace, next.0, self.0), PhantomData), flags)
    }
}

#[cfg(target_arch = "x86_64")]
/// # Safety
/// R's register ISA must be available, R::WIDTH <= CAPACITY, and the slice is nonempty.
#[inline(always)]
pub(super) unsafe fn packed<R: Register<CAPACITY>, const CAPACITY: usize>(
    values: &[R::Element],
    minimum: bool,
) -> usize {
    if values.len() < R::WIDTH {
        let mut index = 0;
        for step in 1..values.len() {
            if R::improves(values[index], values[step], minimum) {
                index = step;
            }
        }
        return index;
    }

    let end = values.len() / R::WIDTH * R::WIDTH;
    let mut indices = std::array::from_fn::<_, CAPACITY, _>(std::convert::identity);

    // SAFETY: the first full tile is within values, and the caller proved ISA.
    let mut best = unsafe { R::load(values.as_ptr()) };
    for step in (R::WIDTH..end).step_by(R::WIDTH) {
        // SAFETY: only full in-bounds tiles are loaded.
        let next = unsafe { R::load(values.as_ptr().add(step)) };
        let (chosen, flags) = best.update(next, minimum);
        best = chosen;
        for lane in 0..R::WIDTH {
            if flags[lane] != 0 {
                indices[lane] = step + lane;
            }
        }
    }

    let mut index = indices[0];
    for &candidate in &indices[1..R::WIDTH] {
        let left = values[index];
        let right = values[candidate];
        if R::improves(left, right, minimum)
            || (!R::improves(right, left, minimum) && candidate < index)
        {
            index = candidate;
        }
    }

    for step in end..values.len() {
        if R::improves(values[index], values[step], minimum) {
            index = step;
        }
    }

    index
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// # Safety
/// SSE2 is available.
unsafe fn double_sse(values: &[f64], minimum: bool) -> usize {
    // SAFETY: slice bounds are consumed by packed, and SSE2 is enabled here.
    unsafe { packed::<Double<F64x2>, 8>(values, minimum) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// AVX2 is available.
unsafe fn double_avx2(values: &[f64], minimum: bool) -> usize {
    // SAFETY: slice bounds are consumed by packed, and AVX2 is enabled here.
    unsafe { packed::<Double<F64x4>, 8>(values, minimum) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// # Safety
/// SSE2 is available.
unsafe fn half_sse<H: Half + Real>(values: &[H], minimum: bool) -> usize {
    // SAFETY: slice bounds are consumed by packed, and SSE2 is enabled here.
    unsafe { packed::<HalfRegister<H, F32x4>, 8>(values, minimum) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// AVX2 is available.
unsafe fn half_avx2<H: Half + Real>(values: &[H], minimum: bool) -> usize {
    // SAFETY: slice bounds are consumed by packed, and AVX2 is enabled here.
    unsafe { packed::<HalfRegister<H, F32x8>, 8>(values, minimum) }
}

/// # Safety
/// Every stride-separated source vector covers E::width(mode.1) initialized elements.
unsafe fn scalar_independent<E: Real>(
    pointer: *const E,
    shape: (usize, usize),
    mode: (bool, Option<Isa>),
) -> [usize; 8] {
    let mut indices = [0; 8];
    for (lane, index) in indices.iter_mut().enumerate().take(E::width(mode.1)) {
        // SAFETY: the first complete vector and every subsequent step are within the source.
        let mut best = unsafe { pointer.add(lane).read_unaligned() }.number();
        for step in 1..shape.0 {
            // SAFETY: the caller proved every stride-separated vector's bounds.
            let next = unsafe { pointer.add(step * shape.1 + lane).read_unaligned() }.number();
            if better(mode.0, best, next) {
                best = next;
                *index = step;
            }
        }
    }

    indices
}

/// # Safety
/// Every stride-separated vector is in bounds, and the selected ISA is available.
unsafe fn double_independent(
    pointer: *const f64,
    shape: (usize, usize),
    mode: (bool, Option<Isa>),
) -> [usize; 8] {
    #[cfg(target_arch = "x86_64")]
    match mode.1 {
        // SAFETY: caller established ISA and tile bounds.
        Some(Isa::Sse) => return unsafe { independent_double_sse(pointer, shape, mode.0) },
        // SAFETY: caller established ISA and tile bounds.
        Some(Isa::Avx2) => return unsafe { independent_double_avx2(pointer, shape, mode.0) },
        _ => {}
    }

    // SAFETY: caller established the scalar tile bounds.
    unsafe { scalar_independent(pointer, shape, mode) }
}

/// # Safety
/// Every stride-separated vector is in bounds, and the selected ISA is available.
unsafe fn half_independent<H: Half + Real>(
    pointer: *const H,
    shape: (usize, usize),
    mode: (bool, Option<Isa>),
) -> [usize; 8] {
    #[cfg(target_arch = "x86_64")]
    match mode.1 {
        // SAFETY: caller established ISA and tile bounds.
        Some(Isa::Sse) => return unsafe { independent_half_sse(pointer, shape, mode.0) },
        // SAFETY: caller established ISA and tile bounds.
        Some(Isa::Avx2) => return unsafe { independent_half_avx2(pointer, shape, mode.0) },
        _ => {}
    }

    // SAFETY: caller established the scalar tile bounds.
    unsafe { scalar_independent(pointer, shape, mode) }
}

#[cfg(target_arch = "x86_64")]
/// # Safety
/// R's ISA is available, R::WIDTH <= CAPACITY, and every vector lies inside the live source.
#[inline(always)]
pub(super) unsafe fn independent<R: Register<CAPACITY>, const CAPACITY: usize>(
    pointer: *const R::Element,
    shape: (usize, usize),
    minimum: bool,
) -> [usize; CAPACITY] {
    let mut indices = [0; CAPACITY];
    // SAFETY: the caller proved the first complete vector's bounds and the ISA.
    let mut best = unsafe { R::load(pointer) };
    for step in 1..shape.0 {
        // SAFETY: the caller proved the bounds of every subsequent complete vector.
        let next = unsafe { R::load(pointer.add(step * shape.1)) };
        let (chosen, flags) = best.update(next, minimum);
        best = chosen;
        for lane in 0..R::WIDTH {
            if flags[lane] != 0 {
                indices[lane] = step;
            }
        }
    }

    indices
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// # Safety
/// SSE2 is available and every stride-separated vector is in bounds.
unsafe fn independent_double_sse(
    pointer: *const f64,
    shape: (usize, usize),
    minimum: bool,
) -> [usize; 8] {
    // SAFETY: caller proved bounds and this region enables the register ISA.
    unsafe { independent::<Double<F64x2>, 8>(pointer, shape, minimum) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// AVX2 is available and every stride-separated vector is in bounds.
unsafe fn independent_double_avx2(
    pointer: *const f64,
    shape: (usize, usize),
    minimum: bool,
) -> [usize; 8] {
    // SAFETY: caller proved bounds and this region enables the register ISA.
    unsafe { independent::<Double<F64x4>, 8>(pointer, shape, minimum) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
/// # Safety
/// SSE2 is available and every stride-separated vector is in bounds.
unsafe fn independent_half_sse<H: Half + Real>(
    pointer: *const H,
    shape: (usize, usize),
    minimum: bool,
) -> [usize; 8] {
    // SAFETY: caller proved bounds and this region enables the register ISA.
    unsafe { independent::<HalfRegister<H, F32x4>, 8>(pointer, shape, minimum) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
/// # Safety
/// AVX2 is available and every stride-separated vector is in bounds.
unsafe fn independent_half_avx2<H: Half + Real>(
    pointer: *const H,
    shape: (usize, usize),
    minimum: bool,
) -> [usize; 8] {
    // SAFETY: caller proved bounds and this region enables the register ISA.
    unsafe { independent::<HalfRegister<H, F32x8>, 8>(pointer, shape, minimum) }
}
