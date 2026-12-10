//! Packed blends share code by encoded width, with the incumbent four-byte tile.
//!
//! Arithmetic traffic: byte-copy selection reads `width + 1` bytes and writes `width`;
//! blend tiles read both branches (`2 * width + 1`) and write `width`, with zero FLOPs.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{ByteLanes, F32x4, F32x8, F32x16, U8x16, U8x32, U8x64};
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::simd::Isa;

#[derive(Clone, Copy)]
struct PackedSelection {
    taken: *const u8,
    other: *const u8,
    condition: *const u8,
    destination: *mut u8,
}

/// # Safety
/// `range` names initialized packed elements of the given width in both value inputs,
/// initialized Bool bytes in the condition, and exclusive output elements. ISA is available.
#[allow(
    clippy::too_many_arguments,
    reason = "packed selection needs its dispatch, buffers and range"
)]
pub(in crate::ops::where_cond) unsafe fn select(
    variant: (Option<Isa>, usize),
    values: (*const u8, *const u8),
    buffers: (*const u8, *mut u8),
    range: (usize, usize),
) {
    let pointers = PackedSelection {
        taken: values.0,
        other: values.1,
        condition: buffers.0,
        destination: buffers.1,
    };

    // SAFETY: inference selects one of the built-in encoded widths; spans and ISA are forwarded.
    unsafe {
        match variant.1 {
            1 => dispatch::<1>(variant.0, pointers, range),
            2 => dispatch::<2>(variant.0, pointers, range),
            4 => dispatch::<4>(variant.0, pointers, range),
            8 => dispatch::<8>(variant.0, pointers, range),
            16 => dispatch::<16>(variant.0, pointers, range),
            _ => unreachable!("built-in encoded width"),
        }
    }
}

/// # Safety
/// Packed spans cover `range` elements of width `WIDTH`, and `isa` is available.
unsafe fn dispatch<const WIDTH: usize>(
    isa: Option<Isa>,
    pointers: PackedSelection,
    range: (usize, usize),
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: availability and packed buffer obligations are forwarded from the caller.
    unsafe {
        match isa {
            Some(Isa::Avx512) => return avx512::<WIDTH>(pointers, range),
            Some(Isa::Avx2) => return avx2::<WIDTH>(pointers, range),
            Some(Isa::Sse) => return sse::<WIDTH>(pointers, range),
            None => {}
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = isa;

    // SAFETY: the scalar body requires only the forwarded packed spans.
    unsafe {
        if WIDTH == 4 {
            four_byte_tile::<F32x1>(pointers, range);
        } else {
            scalar::<WIDTH>(pointers, range);
        }
    }
}

macro_rules! vector_body {
    ($name:ident, $feature:literal, $float:ty, $bytes:ty) => {
        /// # Safety
        /// The host supports the target feature; packed spans cover `range` elements.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<const WIDTH: usize>(pointers: PackedSelection, range: (usize, usize)) {
            // SAFETY: the feature region admits the chosen lanes; spans are forwarded.
            unsafe {
                if WIDTH == 4 {
                    four_byte_tile::<$float>(pointers, range);
                } else {
                    byte_tile::<$bytes, WIDTH>(pointers, range);
                }
            }
        }
    };
}

vector_body!(sse, "sse2", F32x4, U8x16);
vector_body!(avx2, "avx2", F32x8, U8x32);
vector_body!(avx512, "avx512f", F32x16, U8x64);

/// # Safety
/// The host supports `L`; buffers cover `range` packed four-byte elements.
#[inline(always)]
unsafe fn four_byte_tile<L: Lanes>(pointers: PackedSelection, range: (usize, usize)) {
    let (taken, other) = (pointers.taken.cast::<f32>(), pointers.other.cast::<f32>());
    let destination = pointers.destination.cast::<f32>();

    // SAFETY: loads and stores stay within range. Values undergo only bitwise selection;
    // all 32-bit encodings are valid register contents, including integer payloads.
    unsafe {
        let mut index = range.0;
        while index + L::WIDTH <= range.1 {
            let left = L::load(taken.add(index));
            let right = L::load(other.add(index));

            let mut flags = [0.0f32; 16];
            for (lane, flag) in flags.iter_mut().enumerate().take(L::WIDTH) {
                *flag = if pointers.condition.add(index + lane).read() != 0 {
                    1.0
                } else {
                    0.0
                };
            }

            let mask = L::load(flags.as_ptr()).cmpeq(L::splat(1.0));
            L::select(mask, left, right).store(destination.add(index));
            index += L::WIDTH;
        }

        scalar::<4>(pointers, (index, range.1));
    }
}

/// # Safety
/// The host supports `L`. `WIDTH` divides its byte count and buffers cover `range` elements.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn byte_tile<L: ByteLanes, const WIDTH: usize>(
    pointers: PackedSelection,
    range: (usize, usize),
) {
    let elements = L::WIDTH / WIDTH;

    // SAFETY: full vectors cover only complete elements. Each condition is expanded across
    // that element's bytes. No arithmetic interprets the values or changes their bits.
    unsafe {
        let mut index = range.0;
        while index + elements <= range.1 {
            let mut flags = [0u8; 64];
            for element in 0..elements {
                let flag = 0u8.wrapping_sub(u8::from(
                    pointers.condition.add(index + element).read() != 0,
                ));
                flags[element * WIDTH..(element + 1) * WIDTH].fill(flag);
            }

            let mask = L::load(flags.as_ptr());
            let left = L::load(pointers.taken.add(index * WIDTH));
            let right = L::load(pointers.other.add(index * WIDTH));
            right
                .bit_xor(left.bit_xor(right).bit_and(mask))
                .store(pointers.destination.add(index * WIDTH));
            index += elements;
        }

        scalar::<WIDTH>(pointers, (index, range.1));
    }
}

/// # Safety
/// Packed spans cover `range` complete elements of width `WIDTH`; output is disjoint.
#[inline(always)]
unsafe fn scalar<const WIDTH: usize>(pointers: PackedSelection, range: (usize, usize)) {
    // SAFETY: the selected input and exclusive output cover each complete element.
    unsafe {
        for index in range.0..range.1 {
            let source = if pointers.condition.add(index).read() != 0 {
                pointers.taken
            } else {
                pointers.other
            };
            std::ptr::copy_nonoverlapping(
                source.add(index * WIDTH),
                pointers.destination.add(index * WIDTH),
                WIDTH,
            );
        }
    }
}

/// One packed `where` VJP pass. Null branch pointers are not written.
///
/// Logical traffic is one condition byte and one seed element read, plus one
/// write per requested branch. Selection is bitwise: unselected nonfinite seeds
/// are not arithmetic inputs, and inactive lanes store positive-zero bits.
#[derive(Clone, Copy)]
pub(in crate::ops::where_cond) struct GradientBlend {
    pub(in crate::ops::where_cond) seed: *const u8,
    pub(in crate::ops::where_cond) condition: *const u8,
    pub(in crate::ops::where_cond) taken: *mut u8,
    pub(in crate::ops::where_cond) other: *mut u8,
}

// SAFETY: the launch joins before the leases drop. Each rank writes a disjoint
// range of the requested branches and only reads the packed inputs.
unsafe impl Send for GradientBlend {}
// SAFETY: as above.
unsafe impl Sync for GradientBlend {}

/// # Safety
/// `range` names initialized packed seed elements and Bool condition bytes, and
/// exclusive output elements for every non-null branch. `variant.0` is available.
pub(in crate::ops::where_cond) unsafe fn blend_gradients(
    variant: (Option<Isa>, usize),
    pointers: GradientBlend,
    range: (usize, usize),
) {
    // SAFETY: inference selects a built-in width; spans and the ISA are forwarded.
    unsafe {
        match variant.1 {
            1 => dispatch_gradient::<1>(variant.0, pointers, range),
            2 => dispatch_gradient::<2>(variant.0, pointers, range),
            4 => dispatch_gradient::<4>(variant.0, pointers, range),
            8 => dispatch_gradient::<8>(variant.0, pointers, range),
            16 => dispatch_gradient::<16>(variant.0, pointers, range),
            _ => unreachable!("built-in encoded width"),
        }
    }
}

/// # Safety
/// Packed spans cover `range` elements of width `WIDTH`, and `isa` is available.
unsafe fn dispatch_gradient<const WIDTH: usize>(
    isa: Option<Isa>,
    pointers: GradientBlend,
    range: (usize, usize),
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: availability and packed buffer obligations are forwarded from the caller.
    unsafe {
        match isa {
            Some(Isa::Avx512) => return gradient_avx512::<WIDTH>(pointers, range),
            Some(Isa::Avx2) => return gradient_avx2::<WIDTH>(pointers, range),
            Some(Isa::Sse) => return gradient_sse::<WIDTH>(pointers, range),
            None => {}
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = isa;

    // SAFETY: the scalar body requires only the forwarded packed spans.
    unsafe {
        if WIDTH == 4 {
            gradient_words::<F32x1>(pointers, range);
        } else {
            gradient_scalar::<WIDTH>(pointers, range);
        }
    }
}

macro_rules! gradient_body {
    ($name:ident, $feature:literal, $float:ty, $bytes:ty) => {
        /// # Safety
        /// The host supports the target feature; packed spans cover `range` elements.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<const WIDTH: usize>(pointers: GradientBlend, range: (usize, usize)) {
            // SAFETY: the feature region admits the chosen lanes; spans are forwarded.
            unsafe {
                if WIDTH == 4 {
                    gradient_words::<$float>(pointers, range);
                } else {
                    gradient_bytes::<$bytes, WIDTH>(pointers, range);
                }
            }
        }
    };
}

gradient_body!(gradient_sse, "sse2", F32x4, U8x16);
gradient_body!(gradient_avx2, "avx2", F32x8, U8x32);
gradient_body!(gradient_avx512, "avx512f", F32x16, U8x64);

/// # Safety
/// The host supports `L`; buffers cover `range` packed four-byte elements.
#[inline(always)]
unsafe fn gradient_words<L: Lanes>(pointers: GradientBlend, range: (usize, usize)) {
    let seed = pointers.seed.cast::<f32>();

    // SAFETY: loads and stores stay within range. Values undergo only bitwise selection;
    // every 32-bit encoding is a valid register, including NaN payloads and signed zero.
    unsafe {
        let mut index = range.0;
        while index + L::WIDTH <= range.1 {
            let values = L::load(seed.add(index));
            let zeros = L::splat(0.0);
            let mut flags = [0.0f32; 16];
            for (lane, flag) in flags.iter_mut().enumerate().take(L::WIDTH) {
                *flag = if pointers.condition.add(index + lane).read() != 0 {
                    1.0
                } else {
                    0.0
                };
            }

            let mask = L::load(flags.as_ptr()).cmpeq(L::splat(1.0));
            let kept = L::select(mask, values, zeros);
            let rejected = L::select(mask, zeros, values);

            if !pointers.taken.is_null() {
                kept.store(pointers.taken.cast::<f32>().add(index));
            }
            if !pointers.other.is_null() {
                rejected.store(pointers.other.cast::<f32>().add(index));
            }

            index += L::WIDTH;
        }

        gradient_scalar::<4>(pointers, (index, range.1));
    }
}

/// # Safety
/// The host supports `L`. `WIDTH` divides its byte count and buffers cover `range` elements.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn gradient_bytes<L: ByteLanes, const WIDTH: usize>(
    pointers: GradientBlend,
    range: (usize, usize),
) {
    let elements = L::WIDTH / WIDTH;

    // SAFETY: full vectors cover only complete elements. Each condition expands across that
    // element's bytes. Bitwise select does not interpret the stored encoding.
    unsafe {
        let mut index = range.0;
        while index + elements <= range.1 {
            let mut flags = [0u8; 64];
            for element in 0..elements {
                let flag = 0u8.wrapping_sub(u8::from(
                    pointers.condition.add(index + element).read() != 0,
                ));
                flags[element * WIDTH..(element + 1) * WIDTH].fill(flag);
            }

            let mask = L::load(flags.as_ptr());
            let values = L::load(pointers.seed.add(index * WIDTH));
            let kept = values.bit_and(mask);
            let rejected = values.bit_xor(kept);

            if !pointers.taken.is_null() {
                kept.store(pointers.taken.add(index * WIDTH));
            }
            if !pointers.other.is_null() {
                rejected.store(pointers.other.add(index * WIDTH));
            }

            index += elements;
        }

        gradient_scalar::<WIDTH>(pointers, (index, range.1));
    }
}

/// # Safety
/// Packed spans cover `range` complete elements of width `WIDTH`; requested outputs are disjoint.
#[inline(always)]
unsafe fn gradient_scalar<const WIDTH: usize>(pointers: GradientBlend, range: (usize, usize)) {
    // SAFETY: each index names one initialized seed element, one condition byte, and an
    // exclusive output element. Zero bytes are positive zero for every differentiable dtype.
    unsafe {
        for index in range.0..range.1 {
            let selected = pointers.condition.add(index).read() != 0;
            let seed = pointers.seed.add(index * WIDTH);

            if !pointers.taken.is_null() {
                let destination = pointers.taken.add(index * WIDTH);
                if selected {
                    std::ptr::copy_nonoverlapping(seed, destination, WIDTH);
                } else {
                    std::ptr::write_bytes(destination, 0, WIDTH);
                }
            }

            if !pointers.other.is_null() {
                let destination = pointers.other.add(index * WIDTH);
                if selected {
                    std::ptr::write_bytes(destination, 0, WIDTH);
                } else {
                    std::ptr::copy_nonoverlapping(seed, destination, WIDTH);
                }
            }
        }
    }
}
