use crate::ops::{
    reciprocal::kernels::cpu::ReciprocalBody,
    shared::bodies::UnaryBody,
    shared::drivers::{fuse_unary_tile, tile_elements},
    shared::lanes::{F32x1, Lanes},
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Multiply;
impl UnaryBody for Multiply {
    fn apply<L: Lanes>(self, input: L) -> L {
        input.mul(L::splat(f32::from_bits(0x3f80_0001)))
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SubtractOne;
impl UnaryBody for SubtractOne {
    fn apply<L: Lanes>(self, input: L) -> L {
        input.sub(L::splat(1.0))
    }
}

/// # Safety
/// The host supports the ISA of `L`.
unsafe fn check_tile<L: Lanes>(length: usize, offset: usize) {
    let values = [
        f32::from_bits(0x3f7f_fffe),
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        -3.0,
        2.0,
        7.0,
    ];
    let input: Vec<_> = (0..length + offset)
        .map(|index| values[index % values.len()])
        .collect();
    let mut output = vec![42.0; length + offset + 1];

    // SAFETY: disjoint initialized input/exclusive output of length, valid L.
    unsafe {
        fuse_unary_tile::<_, _, L>(
            Multiply,
            SubtractOne,
            input.as_ptr().add(offset),
            output.as_mut_ptr().add(offset),
            length,
        );
    }

    assert_eq!(output[..offset], vec![42.0; offset]);
    assert_eq!(output[length + offset], 42.0);

    for index in 0..length {
        let value = f64::from(input[index + offset]);
        let rounded = (value * f64::from(f32::from_bits(0x3f80_0001))) as f32;
        let expected = (f64::from(rounded) - 1.0) as f32;
        assert_eq!(output[index + offset].to_bits(), expected.to_bits());
    }

    // This literal distinguishes separate rounding from contracted mul-add.
    if offset == 0 && length != 0 {
        assert_eq!(output[0].to_bits(), 0);
    }

    let input: Vec<_> = (0..length + offset)
        .map(|index| (index % 7 + 1) as f32)
        .collect();
    let body = ReciprocalBody;
    // SAFETY: disjoint initialized packed spans; only active tail lanes accessed.
    unsafe {
        fuse_unary_tile::<_, _, L>(
            body,
            body,
            input.as_ptr().add(offset),
            output.as_mut_ptr().add(offset),
            length,
        );
    }

    for index in 0..length {
        let middle = (1.0 / f64::from(input[index + offset])) as f32;
        let expected = (1.0 / f64::from(middle)) as f32;
        assert_eq!(output[index + offset].to_bits(), expected.to_bits());
    }

    assert_eq!(output[..offset], vec![42.0; offset]);
    assert_eq!(output[length + offset], 42.0);

    // SAFETY: the same disjoint packed spans and L feature proof apply.
    unsafe {
        fuse_unary_tile::<_, _, L>(
            Multiply,
            body,
            input.as_ptr().add(offset),
            output.as_mut_ptr().add(offset),
            length,
        );
    }

    for index in 0..length {
        let middle =
            (f64::from(input[index + offset]) * f64::from(f32::from_bits(0x3f80_0001))) as f32;
        let expected = (1.0 / f64::from(middle)) as f32;
        assert_eq!(output[index + offset].to_bits(), expected.to_bits());
    }

    assert_eq!(output[..offset], vec![42.0; offset]);
    assert_eq!(output[length + offset], 42.0);
}

/// # Safety
/// The host supports the ISA of `L`.
unsafe fn check_lanes<L: Lanes>() {
    for length in (0..=2 * L::WIDTH + 1).chain([tile_elements::<f32>() - 1, tile_elements::<f32>()])
    {
        for offset in [0, 1, 3] {
            // SAFETY: inherited L feature proof; helper owns valid spans.
            unsafe { check_tile::<L>(length, offset) };
        }
    }
}

#[test]
fn scalar_rounding_tails_and_offsets() {
    // SAFETY: scalar has no optional feature requirements.
    unsafe { check_lanes::<F32x1>() };
}

/// # Safety
/// The host supports SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn check_sse2() {
    // SAFETY: function target feature supplies the lanes' feature requirements.
    unsafe { check_lanes::<crate::ops::shared::lanes::F32x4>() };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn sse2_rounding_tails_and_offsets() {
    if !std::is_x86_feature_detected!("sse2") {
        return;
    }
    // SAFETY: runtime detection above establishes support.
    unsafe { check_sse2() };
}

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn check_avx2() {
    // SAFETY: function target features supply the lanes' feature requirements.
    unsafe { check_lanes::<crate::ops::shared::lanes::F32x8>() };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn avx2_rounding_tails_and_offsets() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    // SAFETY: runtime detection above establishes both required features.
    unsafe { check_avx2() };
}

/// # Safety
/// The host supports AVX-512F.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn check_avx512() {
    // SAFETY: function target feature supplies the lanes' feature requirements.
    unsafe { check_lanes::<crate::ops::shared::lanes::F32x16>() };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn avx512_rounding_tails_and_offsets() {
    // AVX-512 kernels are disabled in this release; this runs once they are enabled again.
    if !crate::runtime::CpuFeatures::detect().avx512f() {
        return;
    }
    // SAFETY: AVX-512 kernels are enabled only on a host that supports them.
    unsafe { check_avx512() };
}
