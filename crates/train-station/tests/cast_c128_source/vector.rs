//! The boundary vector of the C128 forward matrix: real components at every rounding and range
//! edge of every target, against imaginary components that must change nothing.
use super::oracle::Lane;

/// 2^`exponent` as an exact F64, built from its fields (a power-of-two `powi` underflows to
/// zero below 2^-1022).
pub(super) fn two(exponent: i32) -> f64 {
    assert!((-1074..=1023).contains(&exponent));
    if exponent >= -1022 {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        f64::from_bits(1 << (exponent + 1074))
    }
}

pub(super) fn plain(re: f64, im: f64) -> Lane {
    Lane {
        re: re.to_bits(),
        im: im.to_bits(),
    }
}

/// Real components. Offsets are one F64 step (or a small power of two) off a boundary, so each
/// value sits on a known side of its tie, midpoint or range edge.
fn real_values() -> Vec<f64> {
    let mut values = vec![
        // Signed zeros and the F64 extremes.
        0.0,
        -0.0,
        two(-1074),
        -two(-1074),
        two(-1022) - two(-1074),
        two(-1022),
        f64::MAX,
        -f64::MAX,
        1e300,
        -1e300,
        two(1023),
        // Binary32 subnormal ties (2^-150 is half the smallest subnormal) and the tie between
        // the largest subnormal and the smallest normal, one F64 step to each side.
        two(-149),
        two(-150),
        two(-150) + two(-202),
        two(-150) - two(-203),
        1.5 * two(-149),
        1.5 * two(-149) - two(-201),
        2.5 * two(-149),
        2.5 * two(-149) + two(-200),
        two(-126) - two(-149),
        two(-126) - two(-150),
        two(-126) - two(-150) + two(-179),
        two(-126) - two(-150) - two(-179),
        two(-126),
        // Binary16 subnormal ties and the smallest normal's neighbours, exact and one step off,
        // plus offsets of 2^-60 that rounding to binary32 first would lose.
        two(-25),
        two(-25) + two(-77),
        two(-25) - two(-78),
        two(-25) + two(-60),
        1.5 * two(-24),
        1.5 * two(-24) - two(-76),
        1.5 * two(-24) - two(-60),
        2.5 * two(-24),
        2.5 * two(-24) + two(-75),
        2.5 * two(-24) + two(-60),
        two(-24),
        two(-14) - two(-24),
        two(-14) - two(-25),
        two(-14),
        // Binary16 overflow: 65504 is the largest finite value, 65520 the midpoint to infinity.
        65504.0,
        65520.0 - two(-8),
        65520.0 - two(-30),
        65520.0 - two(-37),
        65520.0,
        65520.0 + two(-37),
        65520.0 + two(-8),
        65536.0,
        // The bfloat16 subnormal ties and the midpoints around one.
        two(-134),
        two(-134) + two(-186),
        two(-134) - two(-187),
        two(-134) + two(-160),
        3.0 * two(-134),
        two(-133),
        1.0 + two(-8),
        1.0 + two(-8) + two(-40),
        1.0 + two(-8) - two(-40),
        1.0 + 3.0 * two(-8),
        1.0 - two(-9),
        1.0 - two(-9) - two(-40),
        1.0 - two(-9) + two(-40),
        // The bfloat16 overflow edge and the binary32 one: the largest finite bfloat16 value
        // is 2^128 - 2^120 (midpoint 2^128 - 2^119), the largest finite binary32 value is
        // 2^128 - 2^104 (midpoint 2^128 - 2^103), one F64 step (2^75) to each side.
        two(128) - two(120),
        two(128) - two(119) - two(75),
        two(128) - two(119),
        two(128) - two(119) + two(75),
        two(128) - two(104),
        -(two(128) - two(104)),
        two(128) - two(103) - two(75),
        two(128) - two(103),
        two(128) - two(103) + two(75),
        // Fractions and the 8- and 16-bit integer edges.
        0.5,
        -0.5,
        0.9,
        -0.9,
        0.1,
        1.0,
        -1.0,
        1.5,
        2.5,
        -2.5,
        1.0 + two(-52),
        1.0 - two(-53),
        127.0,
        127.5,
        128.0,
        -128.0,
        -128.5,
        -129.0,
        255.0,
        255.5,
        256.0,
        32767.0,
        32767.5,
        32768.0,
        -32768.0,
        -32768.5,
        -32769.0,
        65535.0,
        65535.5,
        // The 32-bit edges.
        two(31) - 1.0,
        two(31) - 0.5,
        two(31),
        -two(31),
        -two(31) - 0.5,
        -two(31) - 1.0,
        two(32) - 1.0,
        two(32) - 0.5,
        two(32),
        // The 2^52 and 2^53 fraction boundary: below 2^52 a half is representable, from 2^52
        // every F64 is an integer.
        two(52) - 0.5,
        two(52),
        two(53) - 1.0,
        two(53),
        two(53) + 2.0,
        // The 64-bit edges, one F64 step (2^10 below 2^63, 2^11 above) to each side.
        two(63) - two(10),
        two(63),
        two(63) + two(11),
        -two(63) + two(10),
        -two(63),
        -two(63) - two(11),
        two(64) - two(11),
        two(64),
        two(64) + two(12),
        // The 128-bit edges (2^74 below 2^127, 2^75 around and below 2^128).
        two(127) - two(74),
        two(127),
        -two(127) + two(74),
        -two(127),
        -two(127) - two(75),
        two(128) - two(75),
        two(128),
        two(128) + two(76),
        -(two(128) - two(75)),
        -two(128),
    ];

    values.sort_unstable_by_key(|value| value.to_bits());
    values.dedup_by_key(|value| value.to_bits());

    values
}

/// Every real component, then infinities and NaNs of both signs, payloads and quiet bits.
fn reals() -> Vec<u64> {
    let mut patterns: Vec<u64> = real_values().into_iter().map(f64::to_bits).collect();
    patterns.extend([
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0xfff8_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0xfff8_2468_a000_0000,
        0x7ff0_0000_0000_0001,
        0x7ff4_0000_0000_0000,
        0xffff_ffff_ffff_ffff,
    ]);

    patterns
}

/// Imaginary components: zeros, ones, fractions, the smallest subnormal, huge finite values
/// (past every target's range), NaNs of both signs and payloads, and both infinities. None of
/// them may change a real, integer or half result.
fn imaginaries() -> Vec<u64> {
    let mut patterns: Vec<u64> = [
        0.0,
        -0.0,
        1.0,
        -2.5,
        two(-1074),
        two(100),
        -two(127),
        f64::MAX,
        -f64::MAX,
    ]
    .into_iter()
    .map(f64::to_bits)
    .collect();
    patterns.extend([
        0x7ff8_0000_0000_0000,
        0xfff8_0000_0abc_0000,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
    ]);

    patterns
}

/// Every real component against every imaginary one.
pub(super) fn cross() -> Vec<Lane> {
    let imaginaries = imaginaries();
    reals()
        .into_iter()
        .flat_map(|re| imaginaries.iter().map(move |&im| Lane { re, im }))
        .collect()
}
