//! Masked pair storage and packed pair groups, independent of pow math.

use super::super::pair_lanes::PairLanes;
use crate::ops::shared::bodies::UnaryBody;
use crate::ops::shared::drivers::packed_unary_tile;
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;

fn masked_storage<L: Lanes>() {
    let second = PairLanes::new(L::splat(0.0), L::splat(1.0)).cmpgt(PairLanes::splat(0.0));
    assert!(second.any());
    assert!(!second.and(<PairLanes<L> as Lanes>::Mask::none()).any());

    for count in 0..=PairLanes::<L>::WIDTH {
        let active = <PairLanes<L> as Lanes>::Mask::first_n(count);
        assert_eq!(active.any(), count > 0);

        for (kind, mask) in [second, active, second.and(active), second.or(active)]
            .into_iter()
            .enumerate()
        {
            let mut bytes = vec![0x55; PairLanes::<L>::WIDTH + 2];
            // SAFETY: all pair-width output bytes are exclusive and initialized.
            unsafe {
                PairLanes::<L>::store_bool_mask(
                    mask,
                    bytes.as_mut_ptr().add(1),
                    <PairLanes<L> as Lanes>::Mask::first_n(PairLanes::<L>::WIDTH),
                );
            }

            assert_eq!(bytes[0], 0x55);
            assert_eq!(bytes[PairLanes::<L>::WIDTH + 1], 0x55);

            for lane in 0..PairLanes::<L>::WIDTH {
                let expected = match kind {
                    0 => lane >= L::WIDTH,
                    1 => lane < count,
                    2 => lane >= L::WIDTH && lane < count,
                    _ => lane >= L::WIDTH || lane < count,
                };
                assert_eq!(bytes[lane + 1], u8::from(expected));
            }
        }

        let mut input = vec![0x7bu8; 2 + count * 4];
        for lane in 0..count {
            let bits = 0x3f00_0000 + lane as u32 * 31;
            input[1 + lane * 4..5 + lane * 4].copy_from_slice(&bits.to_ne_bytes());
        }

        // SAFETY: each active lane has initialized bytes at an intentionally unaligned offset.
        let value = unsafe { PairLanes::<L>::load_masked(input.as_ptr().add(1).cast(), active) };
        let mut unpacked = [0.0f32; 32];
        // SAFETY: the fixed array covers both vectors, including deferred AVX-512 width32.
        unsafe { value.store(unpacked.as_mut_ptr()) };

        for (lane, actual) in unpacked[..PairLanes::<L>::WIDTH].iter().enumerate() {
            assert_eq!(
                actual.to_bits(),
                if lane < count {
                    0x3f00_0000 + lane as u32 * 31
                } else {
                    0
                }
            );
        }

        let mut output = vec![0x55u8; 2 + count * 4];
        // SAFETY: each active lane owns four bytes; inactive halves have no legal offset pointer.
        unsafe { value.store_masked(output.as_mut_ptr().add(1).cast(), active) };

        assert_eq!(&output[1..1 + count * 4], &input[1..1 + count * 4]);
        assert_eq!(output[0], 0x55);
        assert_eq!(output[1 + count * 4], 0x55);

        let mut booleans = vec![0x55u8; count + 2];
        // SAFETY: exactly count active output bytes are initialized and exclusive.
        unsafe { PairLanes::<L>::store_bool_mask(second, booleans.as_mut_ptr().add(1), active) };

        assert_eq!(booleans[0], 0x55);
        assert_eq!(booleans[count + 1], 0x55);

        for lane in 0..count {
            assert_eq!(booleans[lane + 1], u8::from(lane >= L::WIDTH));
        }
    }
}

#[derive(Clone, Copy)]
struct AbsolutePair;

impl UnaryBody for AbsolutePair {
    const VECTOR_UNROLL: usize = 2;
    fn apply<L: Lanes>(self, input: L) -> L {
        input.abs()
    }

    fn apply_pair<L: Lanes>(self, left: L, right: L) -> (L, L) {
        (left.abs(), right.abs())
    }
}

fn packed_groups<L: Lanes>() {
    let start = 5;
    let end = start + L::WIDTH * 2 + 1;

    for negative in [start + 1, start + L::WIDTH, end - 1] {
        let mut input = vec![1.0f32; end];
        input[2] = -8.0; // Outside the requested span.
        input[negative] = -2.0;
        input[end - 1] = -3.0;
        let mut output = vec![99.0; end];

        // SAFETY: both arrays cover the span; its output elements are exclusive.
        unsafe {
            packed_unary_tile::<AbsolutePair, L>(
                AbsolutePair,
                input.as_ptr(),
                output.as_mut_ptr(),
                start,
                end,
                true,
            )
        };

        assert_eq!(&output[..start], &[99.0; 5]);
        for index in start..end {
            assert_eq!(output[index].to_bits(), input[index].abs().to_bits());
        }
    }
}

#[test]
fn paired_masks_and_groups_preserve_active_bytes_and_output_bounds() {
    masked_storage::<F32x1>();
    packed_groups::<F32x1>();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if Isa::Sse.host_available() {
            // SAFETY: host_available verifies the required ISA and OS state.
            unsafe { sse_masks() };
        }
        if Isa::Avx2.host_available() {
            // SAFETY: host_available verifies AVX2/FMA and OS state.
            unsafe { avx2_masks() };
        }
        if Isa::Avx512.host_available() {
            // SAFETY: host_available verifies the required ISA and OS state.
            unsafe { avx512_masks() };
        }
    }
}

/// # Safety
/// The host supports SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn sse_masks() {
    masked_storage::<crate::ops::shared::lanes::F32x4>();
    packed_groups::<crate::ops::shared::lanes::F32x4>();
}

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_masks() {
    masked_storage::<crate::ops::shared::lanes::F32x8>();
    packed_groups::<crate::ops::shared::lanes::F32x8>();
}

/// # Safety
/// The host supports AVX-512F.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_masks() {
    masked_storage::<crate::ops::shared::lanes::F32x16>();
    packed_groups::<crate::ops::shared::lanes::F32x16>();
}
