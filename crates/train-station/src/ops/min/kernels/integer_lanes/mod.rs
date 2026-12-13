//! Native integer adapters for the same packed and independent-row comparison tiles as floats.

#[cfg(target_arch = "x86_64")]
use crate::ops::min::kernels::integer_compare::{NativeInteger, select_avx2, select_sse};
use crate::ops::shared::int::vector::extreme_index;
use crate::ops::shared::simd::Isa;

pub(in crate::ops::min) trait Integer: Copy + Ord + Sync {
    fn packed(values: &[Self], mode: (bool, Option<Isa>)) -> usize;
    /// # Safety
    /// Every stride-separated vector covers width(mode.1) initialized elements; ISA is available.
    unsafe fn independent(
        pointer: *const Self,
        shape: (usize, usize),
        mode: (bool, Option<Isa>),
    ) -> [usize; 32];

    #[inline]
    fn width(isa: Option<Isa>) -> usize {
        if !cfg!(target_arch = "x86_64") || size_of::<Self>() > 8 {
            return 1;
        }

        match isa {
            Some(Isa::Sse) => 16 / size_of::<Self>(),
            Some(Isa::Avx2) => 32 / size_of::<Self>(),
            _ => 1,
        }
    }
}

macro_rules! integers {
    ($($element:ty: $sse:literal, $avx2:literal),* $(,)?) => {$(
        impl Integer for $element {
            fn packed(values: &[Self], mode: (bool, Option<Isa>)) -> usize {
                #[cfg(target_arch = "x86_64")]
                match mode.1 {
                    // SAFETY: kernel admission established the host ISA; the slice is nonempty.
                    Some(Isa::Sse) => return unsafe { packed_sse::<Self, $sse>(values, mode.0) },
                    // SAFETY: kernel admission established the host ISA; the slice is nonempty.
                    Some(Isa::Avx2) => return unsafe { packed_avx2::<Self, $avx2>(values, mode.0) },
                    _ => {}
                }

                extreme_index(values, mode.0)
            }

            unsafe fn independent(
                pointer: *const Self,
                shape: (usize, usize),
                mode: (bool, Option<Isa>),
            ) -> [usize; 32] {
                #[cfg(target_arch = "x86_64")]
                match mode.1 {
                    // SAFETY: caller established bounds for every vector and the host ISA.
                    Some(Isa::Sse) => return unsafe {
                        independent_sse::<Self, $sse>(pointer, shape, mode.0)
                    },
                    // SAFETY: caller established bounds for every vector and the host ISA.
                    Some(Isa::Avx2) => return unsafe {
                        independent_avx2::<Self, $avx2>(pointer, shape, mode.0)
                    },
                    _ => {}
                }

                // SAFETY: scalar fallback reads one in-bounds element at every step.
                unsafe { scalar_independent(pointer, shape, mode.0) }
            }
        }
    )*};
}
integers!(i8: 16, 32, u8: 16, 32, i16: 8, 16, u16: 8, 16,
    i32: 4, 8, u32: 4, 8, i64: 2, 4, u64: 2, 4);

macro_rules! wide {
    ($($element:ty),*) => {$(
        impl Integer for $element {
            fn packed(values: &[Self], mode: (bool, Option<Isa>)) -> usize {
                extreme_index(values, mode.0)
            }
            unsafe fn independent(
                pointer: *const Self,
                shape: (usize, usize),
                mode: (bool, Option<Isa>),
            ) -> [usize; 32] {
                // SAFETY: scalar fallback reads one in-bounds element at every step.
                unsafe { scalar_independent(pointer, shape, mode.0) }
            }
        }
    )*};
}
wide!(i128, u128);

/// # Safety
/// Each stride-separated scalar is initialized and the extent is nonzero.
unsafe fn scalar_independent<E: Copy + Ord>(
    pointer: *const E,
    shape: (usize, usize),
    minimum: bool,
) -> [usize; 32] {
    let mut indices = [0; 32];

    // SAFETY: the first element and every following step are inside the source lease.
    let mut best = unsafe { pointer.read_unaligned() };

    for step in 1..shape.0 {
        // SAFETY: caller established every stride-separated element's bounds.
        let next = unsafe { pointer.add(step * shape.1).read_unaligned() };
        if if minimum { next < best } else { next > best } {
            best = next;
            indices[0] = step;
        }
    }

    indices
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Register<E, const WIDTH: usize>([E; WIDTH]);

#[cfg(target_arch = "x86_64")]
impl<E: NativeInteger, const WIDTH: usize> crate::ops::min::tiles::Register<32>
    for Register<E, WIDTH>
{
    type Element = E;
    const WIDTH: usize = WIDTH;

    #[inline(always)]
    fn improves(best: E, next: E, minimum: bool) -> bool {
        if minimum { next < best } else { next > best }
    }

    #[inline(always)]
    unsafe fn load(pointer: *const E) -> Self {
        // SAFETY: caller established WIDTH initialized elements; no vector alignment is assumed.
        Self(unsafe { pointer.cast::<[E; WIDTH]>().read_unaligned() })
    }

    #[inline(always)]
    fn update(self, next: Self, minimum: bool) -> (Self, [u8; 32]) {
        let mut chosen = self.0;

        // SAFETY: only the SSE2/AVX2 target-feature entries construct these registers;
        // WIDTH native elements cover their complete register and chosen is exclusive.
        let mask = unsafe {
            if WIDTH * size_of::<E>() == 16 {
                select_sse(
                    (self.0.as_ptr(), next.0.as_ptr()),
                    chosen.as_mut_ptr(),
                    minimum,
                )
            } else {
                select_avx2(
                    (self.0.as_ptr(), next.0.as_ptr()),
                    chosen.as_mut_ptr(),
                    minimum,
                )
            }
        };

        let mut flags = [0; 32];
        for (lane, flag) in flags.iter_mut().enumerate().take(WIDTH) {
            *flag = ((mask >> (lane * size_of::<E>())) & 1) as u8;
        }

        (Self(chosen), flags)
    }
}

macro_rules! target {
    ($packed:ident, $independent:ident, $feature:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        /// # Safety
        /// ISA is available and values is nonempty.
        unsafe fn $packed<E: NativeInteger, const WIDTH: usize>(
            values: &[E],
            minimum: bool,
        ) -> usize {
            // SAFETY: whole tile loop inlines in the feature region; it loads only complete tiles.
            unsafe { crate::ops::min::tiles::packed::<Register<E, WIDTH>, 32>(values, minimum) }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feature)]
        /// # Safety
        /// ISA is available; every stride-separated vector contains WIDTH initialized elements.
        unsafe fn $independent<E: NativeInteger, const WIDTH: usize>(
            pointer: *const E,
            shape: (usize, usize),
            minimum: bool,
        ) -> [usize; 32] {
            // SAFETY: whole tile loop inlines in the feature region; caller proved vector bounds.
            unsafe {
                crate::ops::min::tiles::independent::<Register<E, WIDTH>, 32>(
                    pointer, shape, minimum,
                )
            }
        }
    };
}
target!(packed_sse, independent_sse, "sse2");
target!(packed_avx2, independent_avx2, "avx2");

#[cfg(test)]
mod tests;
