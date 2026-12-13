//! The C64-source forward cross vector: every target and mode, the mode decisions it exercises,
//! the ignored imaginary part, Bool, C128 widening, the same-dtype identity, the 128-bit edges and
//! the half cuts.
use train_station::{
    BOOL_DTYPE, Bool, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions, ErrorKind, F16,
    F16_DTYPE, F32_DTYPE, I8_DTYPE,
};

use super::{
    MODES, Route, Target, check, cross, find, read_lanes, rejection, targets, tensor, two,
};
use crate::half;
use crate::oracle::{self, Lane};

#[test]
fn every_target_and_mode_converts_the_cross_vector() {
    let vector = cross();
    for target in targets() {
        for mode in MODES {
            let source = tensor(&vector, &[vector.len()]);
            check(&source, &vector, Route { target, mode });

            // The accepted lanes alone convert, and each rejected lane alone is rejected at 0.
            let (accepted, rejected): (Vec<Lane>, Vec<Lane>) = vector
                .iter()
                .partition(|&&lane| target.lowest_rejected(&[lane], mode).is_none());
            check(
                &tensor(&accepted, &[accepted.len()]),
                &accepted,
                Route { target, mode },
            );
            for lane in rejected {
                check(&tensor(&[lane], &[1]), &[lane], Route { target, mode });
            }
        }
    }
}

#[test]
fn the_cross_vector_exercises_every_mode_decision() {
    let vector = cross();
    let rejecting = |target: Target, mode: CastMode| target.lowest_rejected(&vector, mode);

    // Exact rejects a fraction, an out-of-range value, NaN and infinity; Truncate keeps the
    // fraction's integer part but still rejects NaN, infinity and an out-of-range value;
    // Saturate never rejects; no mode rejects a float or complex target.
    assert!(rejecting(find("u8"), CastMode::Exact).is_some());
    assert!(rejecting(find("u8"), CastMode::Truncate).is_some());
    assert!(rejecting(find("i64"), CastMode::Truncate).is_some());
    assert!(rejecting(find("bool"), CastMode::Exact).is_some());
    assert!(rejecting(find("bool"), CastMode::Truncate).is_none());

    for target in targets() {
        assert!(
            rejecting(target, CastMode::Saturate).is_none(),
            "{}",
            target.name()
        );
    }

    for name in ["f32", "f64", "f16", "bf16", "c128"] {
        for mode in MODES {
            assert!(rejecting(find(name), mode).is_none(), "{name} {mode:?}");
        }
    }
}

#[test]
fn the_imaginary_part_never_refuses_or_changes_a_real_or_integer_target() {
    // The real part converts cleanly while the imaginary one is NaN, infinite, negative zero or
    // beyond every range: the same result as with an imaginary zero, in every mode.
    let plain = |re: f32, im: f32| Lane {
        re: re.to_bits(),
        im: im.to_bits(),
    };

    let lanes = [
        plain(3.0, f32::NAN),
        plain(3.0, f32::INFINITY),
        plain(3.0, f32::NEG_INFINITY),
        plain(3.0, -0.0),
        plain(3.0, f32::MAX),
        plain(-3.0, 1.0e30),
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

        let float = source.cast_with(&F32_DTYPE, options).unwrap();
        assert_eq!(
            float.to_vec::<f32>().unwrap(),
            [3.0, 3.0, 3.0, 3.0, 3.0, -3.0],
            "{mode:?}"
        );

        let half = source.cast_with(&F16_DTYPE, options).unwrap();
        let half: Vec<f32> = half
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|lane| half::BINARY16.decode(lane.to_bits()))
            .collect();
        assert_eq!(half, [3.0, 3.0, 3.0, 3.0, 3.0, -3.0], "{mode:?}");
    }
}

#[test]
fn bool_reads_both_components() {
    let plain = |re: f32, im: f32| Lane {
        re: re.to_bits(),
        im: im.to_bits(),
    };

    // (real, imaginary, Truncate and Saturate result, Exact result or None when refused).
    let table: [(Lane, bool, Option<bool>); 14] = [
        (plain(0.0, 0.0), false, Some(false)),
        (plain(-0.0, -0.0), false, Some(false)),
        (plain(1.0, 0.0), true, Some(true)),
        (plain(1.0, -0.0), true, Some(true)),
        (plain(0.0, 1.0), true, None),
        (plain(1.0, 1.0), true, None),
        (plain(f32::NAN, 0.0), true, None),
        (plain(0.0, f32::NAN), true, None),
        (plain(1.0, f32::NAN), true, None),
        (plain(0.5, 0.0), true, None),
        (plain(2.0, 0.0), true, None),
        (plain(0.0, f32::INFINITY), true, None),
        (plain(f32::from_bits(1), 0.0), true, None),
        (plain(0.0, f32::from_bits(1)), true, None),
    ];

    for (lane, loose, exact) in table {
        let source = tensor(&[lane], &[1]);
        for mode in [CastMode::Truncate, CastMode::Saturate] {
            let output = source.cast_with(&BOOL_DTYPE, CastOptions { mode }).unwrap();
            assert_eq!(output.to_vec::<Bool>().unwrap()[0].0, u8::from(loose));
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

#[test]
fn c128_widens_each_component_keeping_the_nan_sign_and_payload() {
    let lanes = [
        Lane {
            re: 0xffc1_2345,
            im: 0x7fc0_0001,
        },
        Lane {
            re: 0x7fc0_0001,
            im: 0xffc1_2345,
        },
        Lane {
            re: 0x7f80_0000,
            im: 0xff80_0000,
        },
        Lane {
            re: 0x8000_0000,
            im: 0x0000_0001,
        },
    ];

    let output = tensor(&lanes, &[4]).cast(&C128_DTYPE).unwrap();
    let got = output.to_vec::<C128>().unwrap();

    // A NaN keeps its sign and its 23 payload bits in the top of the F64 payload.
    let want = [
        (0xfff8_2468_a000_0000u64, 0x7ff8_0000_2000_0000u64),
        (0x7ff8_0000_2000_0000, 0xfff8_2468_a000_0000),
        (0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000),
        (0x8000_0000_0000_0000, 0x36a0_0000_0000_0000),
    ];

    for (lane, (got, (re, im))) in got.iter().zip(want).enumerate() {
        assert_eq!(got.re.to_bits(), re, "lane {lane} re");
        assert_eq!(got.im.to_bits(), im, "lane {lane} im");
    }
}

#[test]
fn the_same_dtype_returns_the_source_in_every_mode() {
    let vector = cross();
    let source = tensor(&vector, &[vector.len()]);
    for mode in MODES {
        let output = source.cast_with(&C64_DTYPE, CastOptions { mode }).unwrap();
        assert_eq!(output.dtype().identity(), C64_DTYPE.identity());
        assert_eq!(read_lanes(&output), vector, "{mode:?}");
    }
}

#[test]
fn the_128_bit_edges_are_decided_by_the_vector() {
    // 2^127 is the first value past I128 and fits U128; the largest finite F32 fits U128 too.
    let past_i128 = Lane {
        re: oracle::exact(two(127)),
        im: 0,
    };
    let largest = Lane {
        re: 0x7f7f_ffff,
        im: 0,
    };
    let edge = |name: &str, lane: Lane, mode: CastMode| {
        find(name).lowest_rejected(&[lane], mode).is_some()
    };

    assert!(edge("i128", past_i128, CastMode::Exact));
    assert!(!edge("u128", past_i128, CastMode::Exact));
    assert!(edge("i128", largest, CastMode::Truncate));
    assert!(!edge("u128", largest, CastMode::Truncate));

    let minimum = Lane {
        re: oracle::exact(-two(127)),
        im: 0,
    };
    assert!(!edge("i128", minimum, CastMode::Exact));

    let minus_one = Lane {
        re: oracle::exact(-1.0),
        im: 0,
    };
    assert!(edge("u128", minus_one, CastMode::Exact));

    // 2^128 - 2^105 is the next F32 below the largest finite value and is exact in U128.
    let below = Lane {
        re: oracle::exact(two(128) - two(105)),
        im: 0,
    };
    assert!(!edge("u128", below, CastMode::Exact));
}

#[test]
fn the_half_cuts_are_decided_by_the_vector() {
    // Binary16: underflow ties go to the even value and overflow reaches infinity at 65520.
    let cut16 = |value: f64| oracle::to_binary16(oracle::exact(value));
    assert_eq!(cut16(two(-25)).to_bits(), 0);
    assert_eq!(cut16(two(-25) - two(-49)).to_bits(), 0);
    assert_eq!(cut16(two(-25) + two(-48)), two(-24) as f32);
    assert_eq!(cut16(1.5 * two(-24)), (2.0 * two(-24)) as f32);
    assert_eq!(cut16(2.5 * two(-24)), (2.0 * two(-24)) as f32);
    assert_eq!(cut16(2.5 * two(-24) + two(-46)), (3.0 * two(-24)) as f32);
    assert_eq!(cut16(65504.0), 65504.0);
    assert_eq!(cut16(65520.0 - two(-8)), 65504.0);
    assert_eq!(cut16(65520.0), f32::INFINITY);
    assert_eq!(cut16(-65536.0), f32::NEG_INFINITY);

    // Bfloat16: ties to even around one, subnormal ties, and overflow from 2^128 - 2^119.
    let cut = |value: f64| oracle::to_bfloat16(oracle::exact(value));
    assert_eq!(cut(1.0 + two(-8)), 1.0);
    assert_eq!(cut(1.0 + two(-8) + two(-23)), (1.0 + two(-7)) as f32);
    assert_eq!(cut(1.0 + 3.0 * two(-8)), (1.0 + two(-6)) as f32);
    assert_eq!(cut(1.0 - two(-9)), 1.0);
    assert_eq!(cut(two(-134)).to_bits(), 0);
    assert_eq!(cut(3.0 * two(-134)), (2.0 * two(-133)) as f32);
    assert_eq!(cut(two(128) - two(120)), (two(128) - two(120)) as f32);
    assert_eq!(
        cut(two(128) - two(119) - two(104)),
        (two(128) - two(120)) as f32
    );
    assert_eq!(cut(two(128) - two(119)), f32::INFINITY);
    assert_eq!(cut(two(128) - two(104)), f32::INFINITY);
}
