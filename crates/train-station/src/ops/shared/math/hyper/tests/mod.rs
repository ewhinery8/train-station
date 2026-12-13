use super::sinh_lanes;
use crate::ops::shared::lanes::{F32x1, Lanes};

#[test]
fn sinh_class_boundary() {
    let mut hits = Vec::new();
    for bits in (0x42b1_7200u32..0x42b1_8000).chain([0x7f80_0000, 0x42c0_0000, 0x7f7f_ffff]) {
        for sign in [0, 0x8000_0000] {
            let input = f32::from_bits(bits | sign);
            let mut got = 0.0;
            // SAFETY: `F32x1::store` writes its one lane into `got`.
            unsafe { sinh_lanes(F32x1::splat(input)).store(&mut got) };
            let truth = f64::from(input).sinh() as f32;

            let class = |value: f32| {
                (
                    value.is_nan(),
                    value.is_infinite(),
                    value.is_sign_negative(),
                )
            };
            let class_miss = class(got) != class(truth);
            let ulp_miss = got.is_finite() && got.to_bits().abs_diff(truth.to_bits()) > 1;

            if class_miss || ulp_miss {
                hits.push((input.to_bits(), got.to_bits(), truth.to_bits()));
            }
        }
    }

    assert!(hits.is_empty(), "{hits:08x?}");
}

#[test]
fn acosh_near_one() {
    use super::acosh_lanes;
    for bits in [
        0x3f80_0000,
        0x3f80_00d5,
        0x3f90_000b,
        0x3fb3_22f7,
        0x3fb3_3333,
    ] {
        let input = f32::from_bits(bits);
        let mut got = 0.0;
        // SAFETY: `F32x1::store` writes its one lane into `got`.
        unsafe { acosh_lanes(F32x1::splat(input)).store(&mut got) };
        let truth = f64::from(input).acosh() as f32;

        assert_eq!(got.is_sign_negative(), truth.is_sign_negative());
        assert!(got.to_bits().abs_diff(truth.to_bits()) <= 1, "{bits:08x}");
    }
}

#[test]
fn atanh_midrange() {
    use super::atanh_lanes;
    for bits in [
        0x0000_0000,
        0x8000_0000,
        0x3e4c_cf96,
        0xbe4c_cf96,
        0x3eec_991d,
        0x3f00_0000,
    ] {
        let input = f32::from_bits(bits);
        let mut got = 0.0;
        // SAFETY: `F32x1::store` writes its one lane into `got`.
        unsafe { atanh_lanes(F32x1::splat(input)).store(&mut got) };
        let truth = f64::from(input).atanh() as f32;

        assert_eq!(
            got.is_sign_negative(),
            truth.is_sign_negative(),
            "{bits:08x}"
        );
        assert!(got.to_bits().abs_diff(truth.to_bits()) <= 1, "{bits:08x}");
    }
}
