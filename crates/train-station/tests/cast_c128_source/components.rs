//! How the two F64 components of a C128 source are read: the imaginary part never changes a
//! real, integer or half result (even a NaN, infinite or beyond-range one), and Bool reads both.
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, CastMode, CastOptions, ErrorKind, F16, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I8_DTYPE,
};

use super::half;
use super::oracle::Lane;
use super::vector::{plain, two};
use super::{MODES, rejection, tensor};

#[test]
fn the_imaginary_part_never_refuses_or_changes_a_real_or_integer_target() {
    // The real part converts cleanly while the imaginary one is NaN, infinite, negative zero or
    // beyond every range (including F64's own): the same result as with an imaginary zero, in
    // every mode.
    let lanes = [
        plain(3.0, f64::NAN),
        plain(3.0, f64::INFINITY),
        plain(3.0, f64::NEG_INFINITY),
        plain(3.0, -0.0),
        plain(3.0, f64::MAX),
        plain(-3.0, 1.0e300),
    ];

    let source = tensor(&lanes, &[lanes.len()]);
    for mode in MODES {
        let options = CastOptions { mode };
        let wide = source.cast_with(&I8_DTYPE, options).unwrap();
        assert_eq!(
            wide.to_vec::<i8>().unwrap(),
            [3, 3, 3, 3, 3, -3],
            "{mode:?}"
        );

        let double = source.cast_with(&F64_DTYPE, options).unwrap();
        assert_eq!(
            double.to_vec::<f64>().unwrap(),
            [3.0, 3.0, 3.0, 3.0, 3.0, -3.0],
            "{mode:?}"
        );

        let single = source.cast_with(&F32_DTYPE, options).unwrap();
        assert_eq!(
            single.to_vec::<f32>().unwrap(),
            [3.0, 3.0, 3.0, 3.0, 3.0, -3.0],
            "{mode:?}"
        );

        for (dtype, decode) in [(&F16_DTYPE, half::BINARY16), (&BF16_DTYPE, half::BFLOAT16)] {
            let half = source.cast_with(dtype, options).unwrap();
            let bits: Vec<u16> = if dtype.identity() == F16_DTYPE.identity() {
                half.to_vec::<F16>()
                    .unwrap()
                    .iter()
                    .map(|lane| lane.to_bits())
                    .collect()
            } else {
                half.to_vec::<Bf16>()
                    .unwrap()
                    .iter()
                    .map(|lane| lane.to_bits())
                    .collect()
            };

            let values: Vec<f32> = bits.into_iter().map(|bits| decode.decode(bits)).collect();
            assert_eq!(values, [3.0, 3.0, 3.0, 3.0, 3.0, -3.0], "{mode:?}");
        }
    }
}

#[test]
fn bool_reads_both_components() {
    // (real, imaginary, Truncate and Saturate result, Exact result or None when refused).
    let table: [(Lane, bool, Option<bool>); 15] = [
        (plain(0.0, 0.0), false, Some(false)),
        (plain(-0.0, -0.0), false, Some(false)),
        (plain(1.0, 0.0), true, Some(true)),
        (plain(1.0, -0.0), true, Some(true)),
        (plain(0.0, 1.0), true, None),
        (plain(1.0, 1.0), true, None),
        (plain(f64::NAN, 0.0), true, None),
        (plain(0.0, f64::NAN), true, None),
        (plain(1.0, f64::NAN), true, None),
        (plain(0.5, 0.0), true, None),
        (plain(2.0, 0.0), true, None),
        (plain(0.0, f64::INFINITY), true, None),
        (plain(f64::from_bits(1), 0.0), true, None),
        (plain(0.0, f64::from_bits(1)), true, None),
        // An F64 imaginary part below F32's smallest subnormal is still nonzero.
        (plain(0.0, two(-1000)), true, None),
    ];

    for (lane, loose, exact) in table {
        let source = tensor(&[lane], &[1]);
        for mode in [CastMode::Truncate, CastMode::Saturate] {
            let output = source.cast_with(&BOOL_DTYPE, CastOptions { mode }).unwrap();
            assert_eq!(
                output.to_vec::<Bool>().unwrap()[0].0,
                u8::from(loose),
                "{lane:x?} {mode:?}"
            );
        }

        let output = source
            .cast_with(
                &BOOL_DTYPE,
                CastOptions {
                    mode: CastMode::Exact,
                },
            )
            .unwrap();

        match exact {
            Some(value) => assert_eq!(output.to_vec::<Bool>().unwrap()[0].0, u8::from(value)),
            None => assert_eq!(
                rejection(
                    &output,
                    "Exact accepts only 0 and 1 with a zero imaginary part"
                )
                .kind(),
                ErrorKind::Execution
            ),
        }
    }
}
