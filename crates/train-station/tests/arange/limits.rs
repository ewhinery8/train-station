//! Representable limits of every integer output and real-to-integer conversion.
use train_station::{
    Arange, Bf16, ErrorKind, F16, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor,
    TensorError, TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

use super::read;

#[track_caller]
fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

fn signed(
    (start, end, step): (i128, i128, i128),
    target: &'static train_station::Dtype,
) -> Result<Tensor, TensorError> {
    Tensor::arange_with(Arange::new(start, end, step), TensorOptions::new(target))
}

fn unsigned_range(
    (start, end, step): (u128, u128, u128),
    target: &'static train_station::Dtype,
) -> Result<Tensor, TensorError> {
    Tensor::arange_with(Arange::new(start, end, step), TensorOptions::new(target))
}

/// The three values at one edge are exact and the first value beyond the edge is refused,
/// for each narrow integer output, from signed and unsigned 128-bit sources.
macro_rules! edge {
    ($ty:ty, $dtype:expr) => {{
        let (min, max) = (<$ty>::MIN as i128, <$ty>::MAX as i128);

        // Ascending to the maximum.
        let top = signed((max - 2, max + 1, 1), $dtype).unwrap();
        assert_eq!(
            top.to_vec::<$ty>().unwrap(),
            [<$ty>::MAX - 2, <$ty>::MAX - 1, <$ty>::MAX]
        );
        assert_eq!(
            kind(signed((max - 1, max + 2, 1), $dtype)),
            ErrorKind::Shape
        );

        // A stride that skips the maximum still lands on it, or one past it.
        assert_eq!(
            signed((max - 4, max + 1, 2), $dtype)
                .unwrap()
                .to_vec::<$ty>()
                .unwrap(),
            [<$ty>::MAX - 4, <$ty>::MAX - 2, <$ty>::MAX]
        );
        assert_eq!(
            kind(signed((max - 3, max + 2, 2), $dtype)),
            ErrorKind::Shape
        );

        // Descending to the minimum.
        let bottom = signed((min + 2, min - 1, -1), $dtype).unwrap();
        assert_eq!(
            bottom.to_vec::<$ty>().unwrap(),
            [<$ty>::MIN + 2, <$ty>::MIN + 1, <$ty>::MIN]
        );
        assert_eq!(
            kind(signed((min + 1, min - 2, -1), $dtype)),
            ErrorKind::Shape
        );

        // The same edge from an unsigned source (the maximum is nonnegative).
        let from_unsigned = unsigned_range((max as u128 - 2, max as u128 + 1, 1), $dtype).unwrap();
        assert_eq!(
            from_unsigned.to_vec::<$ty>().unwrap(),
            [<$ty>::MAX - 2, <$ty>::MAX - 1, <$ty>::MAX]
        );
        assert_eq!(
            kind(unsigned_range(
                (max as u128 - 1, max as u128 + 2, 1),
                $dtype
            )),
            ErrorKind::Shape
        );

        // The first value alone out of range is refused even when the last is in range.
        assert_eq!(
            kind(signed((max + 1, max - 1, -1), $dtype)),
            ErrorKind::Shape
        );
        assert_eq!(
            kind(signed((min - 1, min + 2, 1), $dtype)),
            ErrorKind::Shape
        );
    }};
}

#[test]
fn narrow_integer_outputs_accept_exactly_their_limits() {
    edge!(i8, &I8_DTYPE);
    edge!(i16, &I16_DTYPE);
    edge!(i32, &I32_DTYPE);
    edge!(i64, &I64_DTYPE);
    edge!(u8, &U8_DTYPE);
    edge!(u16, &U16_DTYPE);
    edge!(u32, &U32_DTYPE);
    edge!(u64, &U64_DTYPE);
}

#[test]
fn the_128_bit_outputs_accept_exactly_their_limits() {
    let top = signed((i128::MAX - 2, i128::MAX, 1), &I128_DTYPE).unwrap();
    assert_eq!(
        top.to_vec::<i128>().unwrap(),
        [i128::MAX - 2, i128::MAX - 1]
    );

    let single = signed((i128::MAX, i128::MAX - 1, -1), &I128_DTYPE).unwrap();
    assert_eq!(single.to_vec::<i128>().unwrap(), [i128::MAX]);

    let bottom = signed((i128::MIN + 2, i128::MIN, -1), &I128_DTYPE).unwrap();
    assert_eq!(
        bottom.to_vec::<i128>().unwrap(),
        [i128::MIN + 2, i128::MIN + 1]
    );
    assert_eq!(
        signed((i128::MIN, i128::MIN + 3, 1), &I128_DTYPE)
            .unwrap()
            .to_vec::<i128>()
            .unwrap(),
        [i128::MIN, i128::MIN + 1, i128::MIN + 2]
    );

    // The whole signed span in one step; the full-width distance does not overflow.
    assert_eq!(
        signed((i128::MIN, i128::MAX, i128::MAX), &I128_DTYPE)
            .unwrap()
            .to_vec::<i128>()
            .unwrap(),
        [i128::MIN, -1, i128::MAX - 1]
    );

    // An unsigned source beyond the signed maximum is refused by the signed 128-bit output.
    let beyond = i128::MAX as u128;
    assert_eq!(
        unsigned_range((beyond - 1, beyond + 2, 1), &I128_DTYPE)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        unsigned_range((beyond - 2, beyond + 1, 1), &I128_DTYPE)
            .unwrap()
            .to_vec::<i128>()
            .unwrap(),
        [i128::MAX - 2, i128::MAX - 1, i128::MAX]
    );

    // The unsigned 128-bit output holds its maximum and refuses a negative or signed-beyond value.
    assert_eq!(
        unsigned_range((u128::MAX - 2, u128::MAX, 1), &U128_DTYPE)
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [u128::MAX - 2, u128::MAX - 1]
    );
    assert_eq!(
        unsigned_range((u128::MAX - 1, u128::MAX, 5), &U128_DTYPE)
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [u128::MAX - 1]
    );
    assert_eq!(
        unsigned_range((0, 3, 1), &U128_DTYPE)
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [0, 1, 2]
    );
    assert_eq!(kind(signed((-1, 2, 1), &U128_DTYPE)), ErrorKind::Shape);
    assert_eq!(
        signed((2, -1, -1), &U128_DTYPE)
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [2, 1, 0]
    );
    assert_eq!(kind(signed((1, -2, -1), &U128_DTYPE)), ErrorKind::Shape);
    assert_eq!(
        signed((0, 3, 1), &U128_DTYPE)
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [0, 1, 2]
    );
}

#[test]
fn real_sources_into_integer_outputs_need_integral_start_last_and_step() {
    for target in [
        &I8_DTYPE,
        &I16_DTYPE,
        &I32_DTYPE,
        &I64_DTYPE,
        &I128_DTYPE,
        &U8_DTYPE,
        &U16_DTYPE,
        &U32_DTYPE,
        &U64_DTYPE,
        &U128_DTYPE,
    ] {
        let build = |start: f64, end: f64, step: f64| {
            Tensor::arange_with(Arange::new(start, end, step), TensorOptions::new(target))
        };

        assert_eq!(read(&build(0.0, 3.0, 1.0).unwrap()), [0.0, 1.0, 2.0]);

        // A fractional end only bounds the count: the last value 2 is integral.
        assert_eq!(read(&build(0.0, 2.5, 1.0).unwrap()), [0.0, 1.0, 2.0]);
        assert_eq!(read(&build(0.0, 3.0, 2.0).unwrap()), [0.0, 2.0]);

        // Fractional start, fractional step and a last value that is fractional are refused.
        assert_eq!(kind(build(0.5, 3.0, 1.0)), ErrorKind::Shape);
        assert_eq!(kind(build(0.0, 3.0, 0.5)), ErrorKind::Shape);
        assert_eq!(kind(build(0.0, 3.0, 1.5)), ErrorKind::Shape);
        assert_eq!(kind(build(1.5, 4.0, 1.0)), ErrorKind::Shape);

        // Integral start and last value with a fractional step: the interior is fractional.
        assert_eq!(kind(build(0.0, 1.5, 0.5)), ErrorKind::Shape);
        assert_eq!(kind(build(0.0, 4.5, 1.5)), ErrorKind::Shape);
        assert_eq!(kind(build(3.0, -0.5, -1.5)), ErrorKind::Shape);

        // A fractional start is refused even when the range has one value.
        assert_eq!(kind(build(0.5, 0.75, 1.0)), ErrorKind::Shape);

        // Negative zero is integral and converts to zero.
        assert_eq!(read(&build(-0.0, 2.0, 1.0).unwrap()), [0.0, 1.0]);

        // The same bound for the integer-valued half sources.
        let halves = Tensor::arange_with(
            Arange::new(F16::from_f32(0.0), F16::from_f32(2.5), F16::from_f32(1.0)),
            TensorOptions::new(target),
        )
        .unwrap();
        assert_eq!(read(&halves), [0.0, 1.0, 2.0]);
        assert_eq!(
            kind(Tensor::arange_with(
                Arange::new(F16::from_f32(0.0), F16::from_f32(2.0), F16::from_f32(0.5)),
                TensorOptions::new(target)
            )),
            ErrorKind::Shape
        );
        assert_eq!(
            kind(Tensor::arange_with(
                Arange::new(
                    Bf16::from_f32(0.25),
                    Bf16::from_f32(2.0),
                    Bf16::from_f32(1.0)
                ),
                TensorOptions::new(target)
            )),
            ErrorKind::Shape
        );
    }

    // Real values beyond a narrow integer limit.
    for (target, max) in [
        (&I8_DTYPE, 127.0f64),
        (&I16_DTYPE, 32767.0),
        (&I32_DTYPE, 2147483647.0),
        (&U8_DTYPE, 255.0),
        (&U16_DTYPE, 65535.0),
        (&U32_DTYPE, 4294967295.0),
    ] {
        let build = |start: f64, end: f64| {
            Tensor::arange_with(Arange::new(start, end, 1.0), TensorOptions::new(target))
        };

        assert_eq!(
            read(&build(max - 1.0, max + 1.0).unwrap()),
            [max - 1.0, max]
        );
        assert_eq!(kind(build(max, max + 2.0)), ErrorKind::Shape);
    }
    assert_eq!(
        kind(Tensor::arange_with(
            Arange::new(-1.0f64, 1.0, 1.0),
            TensorOptions::new(&U8_DTYPE)
        )),
        ErrorKind::Shape
    );

    // 2^63 is one past the signed 64-bit maximum and 2^64 one past the unsigned one; the F64
    // spacing there is 2^11 and 2^12, so each probe steps by one spacing.
    let edge = |start: f64, end: f64, step: f64, target| {
        Tensor::arange_with(Arange::new(start, end, step), TensorOptions::new(target))
    };

    let (p63, p64) = (9223372036854775808.0f64, 18446744073709551616.0f64);

    assert_eq!(
        kind(edge(p63 - 2048.0, p63 + 2048.0, 2048.0, &I64_DTYPE)),
        ErrorKind::Shape
    );
    assert_eq!(
        read(&edge(p63 - 4096.0, p63, 2048.0, &I64_DTYPE).unwrap()),
        [p63 - 4096.0, p63 - 2048.0]
    );
    assert!(edge(p63 - 2048.0, p63 + 2048.0, 2048.0, &U64_DTYPE).is_ok());
    assert_eq!(
        kind(edge(p64 - 4096.0, p64 + 4096.0, 4096.0, &U64_DTYPE)),
        ErrorKind::Shape
    );
    assert_eq!(
        read(&edge(p64 - 8192.0, p64, 4096.0, &U64_DTYPE).unwrap()),
        [p64 - 8192.0, p64 - 4096.0]
    );
    assert_eq!(
        kind(edge(-p63 - 4096.0, -p63 + 4096.0, 2048.0, &I64_DTYPE)),
        ErrorKind::Shape
    );
    assert_eq!(
        read(&edge(-p63, -p63 + 4096.0, 2048.0, &I64_DTYPE).unwrap()),
        [-p63, -p63 + 2048.0]
    );

    // A real value at the exact 128-bit boundary is refused (2^127 and 2^128 are one past).
    let (p127, p128) = (2.0f64.powi(127), 2.0f64.powi(128));

    assert_eq!(
        kind(edge(p127, p127 * 2.0, p127, &I128_DTYPE)),
        ErrorKind::Shape
    );
    assert!(edge(p127, p127 * 2.0, p127, &U128_DTYPE).is_ok());
    assert_eq!(
        kind(edge(p128, p128 * 2.0, p128, &U128_DTYPE)),
        ErrorKind::Shape
    );
    assert!(edge(-p127, 0.0, p127, &I128_DTYPE).is_ok());
}
