//! Half adapter conversion equals the scalar `to_f32`/`from_f32` bit for bit on every
//! lane width the host runs, over all 65,536 encodings and a dense binary32 sample.

use std::marker::PhantomData;

use super::{HalfLanes, round_lanes};
use crate::dtype::{Bf16, F16, Half};
use crate::ops::shared::lane_ops::{LaneElement, LaneOps};
use crate::ops::shared::lanes::{F32x1, LaneMask, Lanes};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;

/// A half format under test: its register conversions and scalar references.
type WidenFn = unsafe fn(&[u16], &mut [u32]);
type NarrowFn = unsafe fn(&[f32], &mut [u16]);

struct Format {
    widen: WidenFn,
    narrow: NarrowFn,
    widen_scalar: fn(u16) -> u32,
    narrow_scalar: fn(f32) -> u16,
}

/// Convert `input` in `L`-wide chunks with the register path.
///
/// # Safety
/// The host supports the ISA of `L`; `input` and `output` hold at least `L::WIDTH` values.
#[inline(always)]
unsafe fn widen_chunks<H: Half + LaneElement, L: Lanes>(input: &[u16], output: &mut [u32]) {
    for start in (0..=input.len() - L::WIDTH).step_by(L::WIDTH) {
        // SAFETY: the chunk and the output each hold `L::WIDTH` values.
        unsafe {
            HalfLanes::<H, L>::load(input.as_ptr().add(start).cast())
                .0
                .store(output.as_mut_ptr().add(start).cast());
        }
    }
}

/// # Safety
/// The host supports the ISA of `L`; `input` and `output` hold at least `L::WIDTH` values.
#[inline(always)]
unsafe fn narrow_chunks<H: Half + LaneElement, L: Lanes>(input: &[f32], output: &mut [u16]) {
    for start in (0..=input.len() - L::WIDTH).step_by(L::WIDTH) {
        // SAFETY: the chunk and the output each hold `L::WIDTH` values.
        unsafe {
            let value = L::load(input.as_ptr().add(start));
            HalfLanes::<H, L>(value, PhantomData).store(output.as_mut_ptr().add(start).cast());

            let mut rounded = [0.0; 16];
            round_lanes::<H, L>(value).store(rounded.as_mut_ptr());
            for lane in 0..L::WIDTH {
                let expected = H::narrow(input[start + lane]).widen();
                assert_eq!(rounded[lane].to_bits(), expected.to_bits());
            }
        }
    }
}

macro_rules! chunk_functions {
    ($widen:ident, $narrow:ident, $lanes:ty, $features:literal, $half:ty) => {
        /// # Safety
        /// The host supports the enabled features; `input` and `output` hold at least `L::WIDTH`
        /// values.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $features)]
        unsafe fn $widen(input: &[u16], output: &mut [u32]) {
            // SAFETY: the caller proved the host runs the enabled features.
            unsafe {
                widen_chunks::<$half, $lanes>(input, output);
                masked_round_trip::<$half, $lanes>(input);
            }
        }

        /// # Safety
        /// The host supports the enabled features; `input` and `output` hold at least `L::WIDTH`
        /// values.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $features)]
        unsafe fn $narrow(input: &[f32], output: &mut [u16]) {
            // SAFETY: the caller proved the host runs the enabled features.
            unsafe { narrow_chunks::<$half, $lanes>(input, output) }
        }
    };
}
chunk_functions!(
    f16_widen_sse,
    f16_narrow_sse,
    crate::ops::shared::lanes::F32x4,
    "sse2",
    F16
);
chunk_functions!(
    f16_widen_avx2,
    f16_narrow_avx2,
    crate::ops::shared::lanes::F32x8,
    "avx2,fma",
    F16
);
chunk_functions!(
    f16_widen_avx512,
    f16_narrow_avx512,
    crate::ops::shared::lanes::F32x16,
    "avx512f,avx512bw,fma",
    F16
);
chunk_functions!(
    bf16_widen_sse,
    bf16_narrow_sse,
    crate::ops::shared::lanes::F32x4,
    "sse2",
    Bf16
);
chunk_functions!(
    bf16_widen_avx2,
    bf16_narrow_avx2,
    crate::ops::shared::lanes::F32x8,
    "avx2,fma",
    Bf16
);
chunk_functions!(
    bf16_widen_avx512,
    bf16_narrow_avx512,
    crate::ops::shared::lanes::F32x16,
    "avx512f,avx512bw,fma",
    Bf16
);

/// # Safety
/// `input` and `output` hold at least one value; scalar lanes need no optional ISA.
unsafe fn f16_widen_scalar_lane(input: &[u16], output: &mut [u32]) {
    // SAFETY: scalar lanes need no ISA.
    unsafe {
        widen_chunks::<F16, F32x1>(input, output);
        masked_round_trip::<F16, F32x1>(input);
    }
}

/// # Safety
/// `input` and `output` hold at least one value; scalar lanes need no optional ISA.
unsafe fn f16_narrow_scalar_lane(input: &[f32], output: &mut [u16]) {
    // SAFETY: scalar lanes need no ISA.
    unsafe { narrow_chunks::<F16, F32x1>(input, output) }
}

/// # Safety
/// `input` and `output` hold at least one value; scalar lanes need no optional ISA.
unsafe fn bf16_widen_scalar_lane(input: &[u16], output: &mut [u32]) {
    // SAFETY: scalar lanes need no ISA.
    unsafe {
        widen_chunks::<Bf16, F32x1>(input, output);
        masked_round_trip::<Bf16, F32x1>(input);
    }
}

/// # Safety
/// `input` and `output` hold at least one value; scalar lanes need no optional ISA.
unsafe fn bf16_narrow_scalar_lane(input: &[f32], output: &mut [u16]) {
    // SAFETY: scalar lanes need no ISA.
    unsafe { narrow_chunks::<Bf16, F32x1>(input, output) }
}

/// # Safety
/// The host supports the ISA of `L`.
#[inline(always)]
unsafe fn masked_round_trip<H: Half + LaneElement, L: Lanes>(input: &[u16]) {
    for count in 0..=L::WIDTH {
        let mask = L::Mask::first_n(count);
        // Ending at the allocation boundary covers empty and partial masked reads.
        let source = &input[input.len() - count..];
        let mut output = [0xdead_u16; 18];

        // SAFETY: only `count` initialized inputs and exclusive output slots are active.
        unsafe {
            let value = HalfLanes::<H, L>::load_masked(source.as_ptr().cast(), mask);
            let mut widened = [1.0; 16];
            value.0.store(widened.as_mut_ptr());

            for &inactive in &widened[count..L::WIDTH] {
                assert_eq!(inactive.to_bits(), 0);
            }

            value.store_masked(output.as_mut_ptr().add(1).cast(), mask);
            for index in 0..count {
                let half = source.as_ptr().add(index).cast::<H>().read_unaligned();
                let expected = H::narrow(half.widen());
                // Both sealed half formats are transparent u16 storage.
                let bits = (&expected as *const H).cast::<u16>().read_unaligned();
                assert_eq!(output[index + 1], bits);
            }
        }

        assert_eq!(output[0], 0xdead);
        assert!(output[count + 1..].iter().all(|&bits| bits == 0xdead));
    }
}

/// Binary32 inputs: a dense sample of the bit space, every neighbourhood of a rounding
/// boundary of `widen_scalar`'s format, and the special values.
fn narrow_inputs(widen_scalar: fn(u16) -> u32) -> Vec<f32> {
    let mut values: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        65504.0,
        65519.99,
        65520.0,
        -65520.0,
        6.1e-5,
        5.96e-8,
        2.98e-8,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fa0_0001),
        f32::from_bits(0xffff_ffff),
        f32::from_bits(0x7f80_2000),
    ];
    values.extend((0..u32::MAX / 997).map(|index| f32::from_bits(index * 997)));

    for encoding in 0..=u16::MAX {
        let exact = widen_scalar(encoding);
        // The tie above this value, the tie's neighbours, and the value's own neighbours.
        let next = widen_scalar(encoding.wrapping_add(1));
        let midpoint = exact.wrapping_add(next.wrapping_sub(exact) / 2);
        for bits in [
            exact,
            midpoint.wrapping_sub(1),
            midpoint,
            midpoint.wrapping_add(1),
        ] {
            values.push(f32::from_bits(bits));
        }
    }

    while !values.len().is_multiple_of(16) {
        values.push(0.0);
    }

    values
}

fn check(name: &str, format: &Format) {
    let encodings: Vec<u16> = (0..=u16::MAX).collect();
    let mut widened = vec![0u32; encodings.len()];
    // SAFETY: the caller proved the host runs this variant's ISA.
    unsafe { (format.widen)(&encodings, &mut widened) };

    for (&encoding, &got) in encodings.iter().zip(&widened) {
        assert_eq!(
            got,
            (format.widen_scalar)(encoding),
            "{name} widen {encoding:#06x}"
        );
    }

    let values = narrow_inputs(format.widen_scalar);
    let mut narrowed = vec![0u16; values.len()];
    // SAFETY: as above.
    unsafe { (format.narrow)(&values, &mut narrowed) };

    for (&value, &got) in values.iter().zip(&narrowed) {
        assert_eq!(
            got,
            (format.narrow_scalar)(value),
            "{name} narrow {:#010x}",
            value.to_bits()
        );
    }
}

#[test]
fn register_half_conversion_matches_scalar_bits_on_every_width() {
    let f16 = |widen, narrow| Format {
        widen,
        narrow,
        widen_scalar: |bits| F16(bits).to_f32().to_bits(),
        narrow_scalar: |value| F16::from_f32(value).0,
    };
    let bf16 = |widen, narrow| Format {
        widen,
        narrow,
        widen_scalar: |bits| Bf16(bits).to_f32().to_bits(),
        narrow_scalar: |value| Bf16::from_f32(value).0,
    };

    check(
        "f16 scalar",
        &f16(f16_widen_scalar_lane, f16_narrow_scalar_lane),
    );
    check(
        "bf16 scalar",
        &bf16(bf16_widen_scalar_lane, bf16_narrow_scalar_lane),
    );

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let variants: [(Isa, &str, [WidenFn; 2], [NarrowFn; 2]); 3] = [
            (
                Isa::Sse,
                "sse",
                [f16_widen_sse, bf16_widen_sse],
                [f16_narrow_sse, bf16_narrow_sse],
            ),
            (
                Isa::Avx2,
                "avx2",
                [f16_widen_avx2, bf16_widen_avx2],
                [f16_narrow_avx2, bf16_narrow_avx2],
            ),
            (
                Isa::Avx512,
                "avx512",
                [f16_widen_avx512, bf16_widen_avx512],
                [f16_narrow_avx512, bf16_narrow_avx512],
            ),
        ];
        for (isa, name, widen, narrow) in variants {
            if isa.host_available() {
                check(&format!("f16 {name}"), &f16(widen[0], narrow[0]));
                check(&format!("bf16 {name}"), &bf16(widen[1], narrow[1]));
            }
        }
    }
}
