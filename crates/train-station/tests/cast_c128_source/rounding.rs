//! Pinned rounding and range facts of the C128 source, written as explicit bit patterns and
//! integers beside the matrix: the C64 target narrows each component on its own, F16 and BF16
//! round once from the F64 value (never through F32), and the 64- and 128-bit integer edges and
//! values past them are decided by the F64 real part.
use std::fmt::Debug;

use train_station::{
    BF16_DTYPE, Bf16, C64, C64_DTYPE, CastMode, CastOptions, Dtype, Element, F16, F16_DTYPE,
    F32_DTYPE, I64_DTYPE, I128_DTYPE, U64_DTYPE, U128_DTYPE,
};

use super::oracle::{self, Lane};
use super::vector::{plain, two};
use super::{half, tensor};

#[test]
fn c64_narrows_each_component_independently() {
    // (real, imaginary) F64 values and the binary32 patterns each narrows to, with the quiet
    // bit of a NaN forced on both sides. Every row varies the two components differently, so a
    // swapped, shared or dropped component changes a result.
    let pair = |re: f64, im: f64| (re.to_bits(), im.to_bits());
    let table: [((u64, u64), (u32, u32)); 10] = [
        // A NaN keeps its sign and its top 23 payload bits, per component.
        (
            (0xfff8_2468_a000_0000, 0x7ff8_0000_2000_0000),
            (0xffc1_2345, 0x7fc0_0001),
        ),
        (
            (0x7ff0_0000_0000_0001, 0xfff0_0000_0000_0000),
            (0x7fc0_0000, 0xff80_0000),
        ),
        // Overflow decides per component at 2^128 - 2^103, the midpoint to infinity.
        (
            pair(two(128) - two(103), two(128) - two(103) - two(75)),
            (0x7f80_0000, 0x7f7f_ffff),
        ),
        (pair(f64::MAX, -f64::MAX), (0x7f80_0000, 0xff80_0000)),
        // 2^-150 is half the smallest subnormal and ties to even (zero); one F64 step above
        // rounds up; the sign of a zero result is kept.
        (pair(two(-150), -two(-150)), (0x0000_0000, 0x8000_0000)),
        (
            pair(two(-150) + two(-202), -two(-150) - two(-202)),
            (0x0000_0001, 0x8000_0001),
        ),
        // 1.5 and 2.5 smallest subnormals both tie to two units (even).
        (
            pair(1.5 * two(-149), 2.5 * two(-149)),
            (0x0000_0002, 0x0000_0002),
        ),
        // F64 subnormals underflow to zero, keeping the sign.
        (
            pair(two(-1074), -(two(-1022) - two(-1074))),
            (0x0000_0000, 0x8000_0000),
        ),
        // 1 + 2^-24 is the tie between 1 and 1 + 2^-23 (even: 1); one F64 step above rounds up.
        (
            pair(1.0 + two(-24) + two(-52), 1.0 + two(-24)),
            (0x3f80_0001, 0x3f80_0000),
        ),
        // The tie between the largest subnormal and the smallest normal rounds to the normal
        // (even); one F64 step below it is the largest subnormal.
        (
            pair(-(two(-126) - two(-150)), two(-126) - two(-150) - two(-179)),
            (0x8080_0000, 0x007f_ffff),
        ),
    ];

    let lanes: Vec<Lane> = table.iter().map(|&((re, im), _)| Lane { re, im }).collect();
    let output = tensor(&lanes, &[lanes.len()]).cast(&C64_DTYPE).unwrap();
    let got = output.to_vec::<C64>().unwrap();

    for (index, (got, &((lane_re, lane_im), (re, im)))) in got.iter().zip(&table).enumerate() {
        for (part, got, lane, want) in [
            ("re", got.re.to_bits(), lane_re, re),
            ("im", got.im.to_bits(), lane_im, im),
        ] {
            assert_eq!(
                oracle::quieted(got),
                oracle::quieted(want),
                "row {index} {part}"
            );
            // The independent oracle agrees with every pinned pattern.
            assert_eq!(
                oracle::quieted(oracle::narrow(lane)),
                oracle::quieted(want),
                "oracle row {index} {part}"
            );
        }
    }
}

/// Casts a one-lane C128 tensor to a half dtype and returns its stored pattern.
fn half_bits(value: f64, dtype: &'static Dtype) -> u16 {
    let output = tensor(&[plain(value, 0.0)], &[1]).cast(dtype).unwrap();
    if dtype.identity() == F16_DTYPE.identity() {
        output.to_vec::<F16>().unwrap()[0].to_bits()
    } else {
        output.to_vec::<Bf16>().unwrap()[0].to_bits()
    }
}

#[test]
fn a_half_target_rounds_once_from_the_f64_value_not_through_f32() {
    // Each F64 value sits one step off a tie that rounding to binary32 first would turn into an
    // exact tie (binary32 spacing there is far wider than the offset), so the first rounding
    // would pick the other neighbour. (value, pattern when rounded once from the F64 value.)
    let binary16: [(f64, u16); 4] = [
        // Below the overflow midpoint 65520: 65504, not infinity.
        (65_520.0 - two(-37), 0x7bff),
        // Above half the smallest subnormal: one unit, not the even zero.
        (two(-25) + two(-60), 0x0001),
        // Below the tie between one and two units: one unit, not the even two.
        (1.5 * two(-24) - two(-60), 0x0001),
        // Above the tie between two and three units: three units, not the even two.
        (2.5 * two(-24) + two(-60), 0x0003),
    ];

    for (value, want) in binary16 {
        assert_eq!(half_bits(value, &F16_DTYPE), want, "binary16 {value}");
        let oracle = half::BINARY16.round_f64(value);
        assert_eq!(half::BINARY16.encode_exact(oracle), want, "oracle {value}");
    }

    let bfloat16: [(f64, u16); 4] = [
        // Above the tie after one: 1 + 2^-7, not 1.
        (1.0 + two(-8) + two(-40), 0x3f81),
        // Below the tie under one: 1 - 2^-8, not 1.
        (1.0 - two(-9) - two(-40), 0x3f7f),
        // Above half the smallest subnormal: one unit, not the even zero.
        (two(-134) + two(-160), 0x0001),
        // Below the overflow midpoint 2^128 - 2^119: the largest finite value, not infinity.
        (two(128) - two(119) - two(75), 0x7f7f),
    ];

    for (value, want) in bfloat16 {
        assert_eq!(half_bits(value, &BF16_DTYPE), want, "bfloat16 {value}");
        let oracle = half::BFLOAT16.round_f64(value);
        assert_eq!(half::BFLOAT16.encode_exact(oracle), want, "oracle {value}");
    }

    // Both formats overflow to infinity at and above their midpoints.
    assert_eq!(half_bits(65_520.0, &F16_DTYPE), 0x7c00);
    assert_eq!(half_bits(two(128) - two(119), &BF16_DTYPE), 0x7f80);
}

#[test]
fn f32_rounds_once_from_the_f64_value_with_its_own_midpoint() {
    let single = |value: f64| {
        tensor(&[plain(value, 0.0)], &[1])
            .cast(&F32_DTYPE)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
            .to_bits()
    };

    // The largest finite binary32 value is 2^128 - 2^104; its midpoint to infinity is 2^128 -
    // 2^103, and a value one F64 step below it stays finite.
    assert_eq!(single(two(128) - two(104)), 0x7f7f_ffff);
    assert_eq!(single(two(128) - two(103) - two(75)), 0x7f7f_ffff);
    assert_eq!(single(two(128) - two(103)), 0x7f80_0000);
    assert_eq!(single(-(two(128) - two(103))), 0xff80_0000);
    assert_eq!(single(1e300), 0x7f80_0000);

    // 2^-150 ties to even (zero), one F64 step above rounds up, 1.5 and 2.5 units tie to two.
    assert_eq!(single(two(-150)), 0);
    assert_eq!(single(-two(-150)), 0x8000_0000);
    assert_eq!(single(two(-150) + two(-202)), 1);
    assert_eq!(single(1.5 * two(-149)), 2);
    assert_eq!(single(2.5 * two(-149)), 2);
    assert_eq!(single(1.0 + two(-24)), 0x3f80_0000);
    assert_eq!(single(1.0 + two(-24) + two(-52)), 0x3f80_0001);
}

/// The integer of a one-lane C128 tensor in `mode`, or `None` when the conversion is rejected.
fn integer<T: Element + Copy + Debug>(
    value: f64,
    dtype: &'static Dtype,
    mode: CastMode,
) -> Option<T> {
    let output = tensor(&[plain(value, 0.0)], &[1])
        .cast_with(dtype, CastOptions { mode })
        .unwrap();
    output.eval().ok()?;

    Some(output.to_vec::<T>().unwrap()[0])
}

#[test]
fn the_64_bit_edges_are_decided_by_the_f64_real_part() {
    let [exact, truncate, saturate] = [CastMode::Exact, CastMode::Truncate, CastMode::Saturate];

    // 2^63 - 2^10 is the largest F64 below 2^63: exact in I64. 2^63 is past it.
    let below = i64::MAX - 1023;
    for mode in [exact, truncate, saturate] {
        assert_eq!(
            integer::<i64>(two(63) - two(10), &I64_DTYPE, mode),
            Some(below)
        );
        assert_eq!(integer::<i64>(-two(63), &I64_DTYPE, mode), Some(i64::MIN));
    }

    assert_eq!(integer::<i64>(two(63), &I64_DTYPE, exact), None);
    assert_eq!(integer::<i64>(two(63), &I64_DTYPE, truncate), None);
    assert_eq!(
        integer::<i64>(two(63), &I64_DTYPE, saturate),
        Some(i64::MAX)
    );
    assert_eq!(integer::<i64>(-two(63) - two(11), &I64_DTYPE, exact), None);
    assert_eq!(
        integer::<i64>(-two(63) - two(11), &I64_DTYPE, saturate),
        Some(i64::MIN)
    );

    // 2^64 - 2^11 is exact in U64; 2^64 is past it.
    assert_eq!(
        integer::<u64>(two(64) - two(11), &U64_DTYPE, exact),
        Some(u64::MAX - 2047)
    );
    assert_eq!(integer::<u64>(two(64), &U64_DTYPE, truncate), None);
    assert_eq!(
        integer::<u64>(two(64), &U64_DTYPE, saturate),
        Some(u64::MAX)
    );

    // Below 2^52 a half is a fraction; from 2^52 every F64 is an integer.
    assert_eq!(integer::<i64>(two(52) - 0.5, &I64_DTYPE, exact), None);
    assert_eq!(
        integer::<i64>(two(52) - 0.5, &I64_DTYPE, truncate),
        Some((1 << 52) - 1)
    );
    assert_eq!(
        integer::<i64>(two(53) + 2.0, &I64_DTYPE, exact),
        Some((1 << 53) + 2)
    );
}

#[test]
fn the_128_bit_edges_are_decided_by_the_f64_real_part() {
    let [exact, truncate, saturate] = [CastMode::Exact, CastMode::Truncate, CastMode::Saturate];

    // 2^127 - 2^74 is the largest F64 below 2^127: exact in I128. 2^127 is past I128 and exact
    // in U128.
    let below = i128::MAX - ((1i128 << 74) - 1);
    assert_eq!(
        integer::<i128>(two(127) - two(74), &I128_DTYPE, exact),
        Some(below)
    );
    assert_eq!(integer::<i128>(two(127), &I128_DTYPE, exact), None);
    assert_eq!(integer::<i128>(two(127), &I128_DTYPE, truncate), None);
    assert_eq!(
        integer::<i128>(two(127), &I128_DTYPE, saturate),
        Some(i128::MAX)
    );
    assert_eq!(
        integer::<u128>(two(127), &U128_DTYPE, exact),
        Some(1u128 << 127)
    );
    assert_eq!(
        integer::<i128>(-two(127), &I128_DTYPE, exact),
        Some(i128::MIN)
    );
    assert_eq!(
        integer::<i128>(-two(127) - two(75), &I128_DTYPE, exact),
        None
    );
    assert_eq!(
        integer::<i128>(-two(127) - two(75), &I128_DTYPE, saturate),
        Some(i128::MIN)
    );

    // 2^128 - 2^75 is the largest F64 below 2^128: exact in U128. 2^128 and anything beyond it
    // (1e300, the largest finite F64) is past U128 and clamps under Saturate.
    let top = u128::MAX - ((1u128 << 75) - 1);
    assert_eq!(
        integer::<u128>(two(128) - two(75), &U128_DTYPE, exact),
        Some(top)
    );

    for beyond in [two(128), 1e300, f64::MAX] {
        assert_eq!(
            integer::<u128>(beyond, &U128_DTYPE, exact),
            None,
            "{beyond}"
        );
        assert_eq!(
            integer::<u128>(beyond, &U128_DTYPE, truncate),
            None,
            "{beyond}"
        );
        assert_eq!(
            integer::<u128>(beyond, &U128_DTYPE, saturate),
            Some(u128::MAX),
            "{beyond}"
        );
        assert_eq!(
            integer::<i128>(-beyond, &I128_DTYPE, saturate),
            Some(i128::MIN),
            "{beyond}"
        );
        assert_eq!(
            integer::<u128>(-beyond, &U128_DTYPE, saturate),
            Some(0),
            "{beyond}"
        );
    }
}
