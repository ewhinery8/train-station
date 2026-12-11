//! Shift contracts: a count below zero or at or above the width gives the result ATen defines
//! (left 0, right 0 or the sign fill) at every width, lane and worker count; valid counts, the
//! pairwise promotion of both shifts (as PyTorch, with the pairs it cannot promote refused) and the
//! arithmetic and logical right shift.

use train_station::{
    Bool, ErrorKind, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorError, U8_DTYPE,
};

use super::{LONG, forced, schedules};

mod in_place;

/// `left << right` or `left >> right`.
fn shift(left_shift: bool, left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
    if left_shift {
        left.shift_left(right)
    } else {
        left.shift_right(right)
    }
}

/// The kernels a 4-byte shift can run on this host: the portable lane and, where the host has
/// it, the AVX2 lane.
fn kernels(left_shift: bool) -> Vec<&'static str> {
    let portable = if left_shift {
        "shift_left_int_cpu_portable"
    } else {
        "shift_right_int_cpu_portable"
    };

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        let avx2 = if left_shift {
            "shift_left_int_cpu_avx2"
        } else {
            "shift_right_int_cpu_avx2"
        };

        return vec![portable, avx2];
    }

    vec![portable]
}

/// ATen's `lshift_kernel` on `i32`, written out: the count is an amount when it is in `0..32`.
fn left_i32(value: i32, count: i32) -> i32 {
    if (0..32).contains(&count) {
        ((value as u32) << count) as i32
    } else {
        0
    }
}

/// ATen's `rshift_kernel` on `i32`: an amount in `0..31` shifts arithmetically, every other
/// count gives the shift by 31 (the sign fill).
fn right_i32(value: i32, count: i32) -> i32 {
    if (0..31).contains(&count) {
        value >> count
    } else {
        value >> 31
    }
}

#[test]
fn an_out_of_range_shift_count_gives_the_defined_result_at_every_lane_and_worker_count() {
    // Values of both signs; counts valid, negative, at, beyond and far beyond the width, with
    // the out-of-range ones in the first element, the vector tail and a later partition.
    let values: Vec<i32> = (0..LONG)
        .map(|index| match index % 5 {
            0 => -7,
            1 => 5,
            2 => i32::MIN,
            3 => i32::MAX,
            _ => 1,
        })
        .collect();
    let left = Tensor::from_slice(&values).unwrap();
    let mut counts: Vec<i32> = (0..LONG).map(|index| (index % 32) as i32).collect();

    for (position, invalid) in [
        (0, -1),
        (1, 32),
        (2, 33),
        (3, i32::MIN),
        (4, 100),
        (5, i32::MAX),
        (LONG - 3, -2),
        (LONG - 1, 32),
        (150_002, 64),
        (200_000, i32::MIN),
    ] {
        counts[position] = invalid;
    }

    let tensor = Tensor::from_slice(&counts).unwrap();
    for left_shift in [true, false] {
        let expected: Vec<i32> = values
            .iter()
            .zip(&counts)
            .map(|(&value, &count)| {
                if left_shift {
                    left_i32(value, count)
                } else {
                    right_i32(value, count)
                }
            })
            .collect();

        for kernel in kernels(left_shift) {
            for schedule in schedules() {
                let result = forced(kernel, schedule, || {
                    if left_shift {
                        left.shift_left(&tensor)?.to_vec::<i32>()
                    } else {
                        left.shift_right(&tensor)?.to_vec::<i32>()
                    }
                })
                .unwrap_or_else(|error| panic!("{kernel} {schedule:?}: {error}"));
                assert!(result == expected, "{kernel} {schedule:?}");
            }
        }
    }
}

#[test]
fn shift_counts_from_zero_to_the_width_minus_one_shift_and_every_other_count_is_defined() {
    macro_rules! shift_counts_for_each_type {
        ($($ty:ty),*) => {$({
            let bits = <$ty>::BITS as i64;
            let signed = <$ty>::MIN != 0;
            let value = Tensor::from_slice(&[1 as $ty; 2]).unwrap();
            let valid = Tensor::from_slice(&[0 as $ty, (bits - 1) as $ty]).unwrap();
            let shifted = value.shift_left(&valid).unwrap().to_vec::<$ty>().unwrap();
            assert_eq!(shifted, [1 as $ty, (1 as $ty) << (bits - 1)], "{}", stringify!($ty));

            // The top bit set: negative for a signed type.
            let top = Tensor::from_slice(&[(1 as $ty) << (bits - 1); 2]).unwrap();
            let top_filled: $ty = if signed { !0 } else { 0 };

            for bad in [-1i64, bits, bits + 1, 1000, i64::MIN] {
                // Both shifts promote the pair, so the count has the value's dtype here (the counts
                // a dtype cannot hold are the promotion tests' rows). The conversion cannot fail
                // for the widest dtypes.
                #[allow(irrefutable_let_patterns)]
                if let Ok(narrow) = <$ty>::try_from(bad) {
                    let counts = Tensor::from_slice(&[narrow, 0]).unwrap();
                    let left = value.shift_left(&counts).unwrap().to_vec::<$ty>().unwrap();
                    assert_eq!(left, [0 as $ty, 1], "{} left {bad}", stringify!($ty));
                    let right = value.shift_right(&counts).unwrap().to_vec::<$ty>().unwrap();
                    assert_eq!(right, [0 as $ty, 1], "{} right {bad}", stringify!($ty));
                    let right = top.shift_right(&counts).unwrap().to_vec::<$ty>().unwrap();
                    assert_eq!(
                        right,
                        [top_filled, (1 as $ty) << (bits - 1)],
                        "{} top right {bad}",
                        stringify!($ty)
                    );
                }
            }

            // A shift by the width minus one is a valid amount, not the fill.
            let last = Tensor::from_slice(&[(bits - 1) as $ty; 2]).unwrap();
            let right = top.shift_right(&last).unwrap().to_vec::<$ty>().unwrap();
            let expected_last: $ty = if signed { !0 } else { 1 };
            assert_eq!(right, [expected_last; 2]);
        })*};
    }
    shift_counts_for_each_type!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[test]
fn shift_right_shifts_by_the_signedness_of_the_promoted_dtype() {
    let signed = Tensor::from_slice(&[-8i32, 8, i32::MIN]).unwrap();
    let unsigned = Tensor::from_slice(&[0xF000_0000u32, 8, 1]).unwrap();
    let one = Tensor::from_slice(&[1i32, 1, 31]).unwrap();
    assert_eq!(
        signed.shift_right(&one).unwrap().to_vec::<i32>().unwrap(),
        [-4, 4, -1]
    );
    let count_u32 = Tensor::from_slice(&[4u32, 1, 0]).unwrap();
    assert_eq!(
        unsigned
            .shift_right(&count_u32)
            .unwrap()
            .to_vec::<u32>()
            .unwrap(),
        [0x0F00_0000, 4, 1]
    );

    // `u8` with its signed twin promotes to `i16`: the shift is the arithmetic shift of the
    // widened value, whose bit 7 is not a sign.
    let left = Tensor::from_slice(&[3u8, 200, 255]).unwrap();
    let twin = Tensor::from_slice(&[0i8, 1, 2]).unwrap();
    let result = left.shift_right(&twin).unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [3, 100, 63]);

    // A negative count gives the defined result in the promoted dtype, and a count beyond its
    // width is the sign fill: 0 for a non-negative value.
    let negative = Tensor::from_slice(&[0i8, -1, 2]).unwrap();
    assert_eq!(
        left.shift_right(&negative)
            .unwrap()
            .to_vec::<i16>()
            .unwrap(),
        [3, 0, 63]
    );
    let beyond = Tensor::from_slice(&[0i64, 64, 1 << 40]).unwrap();
    let result = left.shift_right(&beyond).unwrap();
    assert_eq!(result.dtype().identity(), I64_DTYPE.identity());
    assert_eq!(result.to_vec::<i64>().unwrap(), [3, 0, 0]);

    // A signed value is widened with its sign: `i8 >> i32` is an `i32` arithmetic shift, and `i8 >> u8`
    // is `i16`, so `-1 >> 200` is still the sign fill.
    let narrow = Tensor::from_slice(&[-100i8, -1, 100]).unwrap();
    let wide = Tensor::from_slice(&[1i32, 7, 40]).unwrap();
    let result = narrow.shift_right(&wide).unwrap();
    assert_eq!(result.dtype().identity(), I32_DTYPE.identity());
    assert_eq!(result.to_vec::<i32>().unwrap(), [-50, -1, 0]);
    let result = Tensor::from_slice(&[i8::MIN, -1, 64])
        .unwrap()
        .shift_right(&Tensor::from_slice(&[1u8, 200, 3]).unwrap())
        .unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [-64, -1, 8]);

    // A Bool count promotes to the shifted dtype: an unsigned result stays a logical shift.
    let flags = Tensor::from_slice(&[Bool(0), Bool(1), Bool(1)]).unwrap();
    let result = left.shift_right(&flags).unwrap();
    assert_eq!(result.dtype().identity(), U8_DTYPE.identity());
    assert_eq!(result.to_vec::<u8>().unwrap(), [3, 100, 127]);

    // A count only a wide dtype can hold: the pair promotes to `i128`, and a negative value shifted
    // right by a count beyond the width is the sign fill (-1).
    let beyond = Tensor::from_slice(&[0i128, 1, 1i128 << 100]).unwrap();
    let result = left.shift_right(&beyond).unwrap();
    assert_eq!(result.dtype().identity(), I128_DTYPE.identity());
    assert_eq!(result.to_vec::<i128>().unwrap(), [3, 100, 0]);
    let negative_left = Tensor::from_slice(&[-3i16, -3, 3]).unwrap();
    let beyond_i128 = Tensor::from_slice(&[16i128, i128::MIN, 1i128 << 100]).unwrap();
    assert_eq!(
        negative_left
            .shift_right(&beyond_i128)
            .unwrap()
            .to_vec::<i128>()
            .unwrap(),
        [-1, -1, 0]
    );

    // An unsigned 64-bit count beside `u8` is a pair PyTorch cannot promote, so it is refused.
    let huge = Tensor::from_slice(&[0u64, u64::MAX, 1]).unwrap();
    assert_eq!(
        left.shift_right(&huge).err().unwrap().kind(),
        ErrorKind::Dtype
    );

    // Two Bools and a float count are `Dtype` errors for both shifts.
    let flags = Tensor::from_slice(&[Bool(1)]).unwrap();
    let float = Tensor::from_slice(&[1.0f32, 1.0, 1.0]).unwrap();

    for left_shift in [true, false] {
        assert_eq!(
            shift(left_shift, &flags, &flags).err().unwrap().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(
            shift(left_shift, &left, &float).err().unwrap().kind(),
            ErrorKind::Dtype
        );
    }
}

/// `value << count` at `bits` bits as ATen's `lshift_kernel` defines it: a count outside
/// `0..bits` gives 0.
fn shifted_left(value: i128, count: i128, bits: u32) -> i128 {
    if (0..i128::from(bits)).contains(&count) {
        value << count
    } else {
        0
    }
}

#[test]
fn shift_left_promotes_a_pair_of_integer_dtypes_to_the_table_dtype() {
    // `i8 << i32` is `i32`: the wide count is not narrowed and the left value is widened first.
    let narrow = Tensor::from_slice(&[-100i8, 1, 3]).unwrap();
    let wide = Tensor::from_slice(&[1i32, 24, 31]).unwrap();
    let result = narrow.shift_left(&wide).unwrap();
    assert_eq!(result.dtype().identity(), I32_DTYPE.identity());
    assert_eq!(
        result.to_vec::<i32>().unwrap(),
        [-200, 1 << 24, i32::MIN],
        "i8 << i32"
    );

    // Either operand order and an unsigned value: it widens into `i64` without sign change.
    let value = Tensor::from_slice(&[200u8, 1, 255]).unwrap();
    let count = Tensor::from_slice(&[40i64, 63, 64]).unwrap();
    let result = value.shift_left(&count).unwrap();
    assert_eq!(result.dtype().identity(), I64_DTYPE.identity());
    assert_eq!(
        result.to_vec::<i64>().unwrap(),
        [200i64 << 40, i64::MIN, 0],
        "u8 << i64"
    );
    let result = count.shift_left(&value).unwrap();
    assert_eq!(result.dtype().identity(), I64_DTYPE.identity());

    // `u8` with its signed twin promotes to `i16`, not to the left dtype.
    let twin = Tensor::from_slice(&[0i8, 1, -1]).unwrap();
    let result = Tensor::from_slice(&[200u8, 200, 200])
        .unwrap()
        .shift_left(&twin)
        .unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [200, 400, 0]);

    // After promotion the width is the result's: `3 << 15` leaves the `i16` sign bit set, and a
    // count of 16 or a negative count is outside it.
    let counts = Tensor::from_slice(&[15i16, 16, -1]).unwrap();
    let result = Tensor::from_slice(&[3u8, 3, 3])
        .unwrap()
        .shift_left(&counts)
        .unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [i16::MIN, 0, 0]);

    // A Bool operand promotes to the other operand's dtype, so a Bool shifted value is shiftable.
    let flags = Tensor::from_slice(&[Bool(0), Bool(1), Bool(1)]).unwrap();
    let result = Tensor::from_slice(&[3u8, 3, 3])
        .unwrap()
        .shift_left(&flags)
        .unwrap();
    assert_eq!(result.dtype().identity(), U8_DTYPE.identity());
    assert_eq!(result.to_vec::<u8>().unwrap(), [3, 6, 6]);
    let result = flags
        .shift_left(&Tensor::from_slice(&[7i8, 7, -1]).unwrap())
        .unwrap();
    // The catalog table promotes Bool with `i8` to `i16` (a declared divergence from LibTorch,
    // which gives `i8`), as for the bitwise family.
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [0, 128, 0]);

    // The operator form and the same-dtype call are unchanged.
    let same = Tensor::from_slice(&[1i32, 2]).unwrap();
    assert_eq!(
        (&same << &Tensor::from_slice(&[4i32, 33]).unwrap())
            .to_vec::<i32>()
            .unwrap(),
        [16, 0]
    );

    // The written-out rule at the promoted width.
    let values = [-7i64, 5, 1, i64::from(i8::MIN)];
    let counts = [0i64, 3, 7, 9];
    let left = Tensor::from_slice(&values.map(|value| value as i8)).unwrap();
    let right = Tensor::from_slice(&counts.map(|count| count as i16)).unwrap();
    let result = left.shift_left(&right).unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    let want: Vec<i16> = values
        .iter()
        .zip(&counts)
        .map(|(&value, &count)| shifted_left(i128::from(value), i128::from(count), 16) as i16)
        .collect();
    assert_eq!(result.to_vec::<i16>().unwrap(), want);
}

#[test]
fn shifts_with_a_rank_zero_operand_keep_the_dimensioned_dtype_inside_the_category() {
    // The rank-zero count does not outrank the dimensioned `i32` value: the result is `i32` and
    // the count wraps into `i32` as ATen's type promotion converts it (2^32 + 3 is 3).
    let vector = Tensor::from_slice(&[1i32, 2, -3]).unwrap();
    let scalar = Tensor::scalar((1i64 << 32) + 3).unwrap();
    let result = vector.shift_left(&scalar).unwrap();
    assert_eq!(result.dtype().identity(), I32_DTYPE.identity());
    assert_eq!(result.to_vec::<i32>().unwrap(), [8, 16, -24]);
    let result = vector.shift_right(&scalar).unwrap();
    assert_eq!(result.dtype().identity(), I32_DTYPE.identity());
    assert_eq!(result.to_vec::<i32>().unwrap(), [0, 0, -1]);

    // A rank-zero value with a dimensioned count of the same category: the count's dtype wins.
    let scalar_value = Tensor::scalar(1i64).unwrap();
    let counts = Tensor::from_slice(&[0i16, 15, 16]).unwrap();
    let result = scalar_value.shift_left(&counts).unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [1, i16::MIN, 0]);
    let result = scalar_value.shift_right(&counts).unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [1, 0, 0]);

    // A negative rank-zero value wraps into `i16` and keeps its sign fill.
    let negative = Tensor::scalar(-8i64).unwrap();
    let counts = Tensor::from_slice(&[1i16, 2, 20]).unwrap();
    let result = negative.shift_right(&counts).unwrap();
    assert_eq!(result.dtype().identity(), I16_DTYPE.identity());
    assert_eq!(result.to_vec::<i16>().unwrap(), [-4, -2, -1]);

    // A rank-zero float count is still a `Dtype` error.
    let float = Tensor::scalar(1.0f32).unwrap();
    for left_shift in [true, false] {
        assert_eq!(
            shift(left_shift, &vector, &float).err().unwrap().kind(),
            ErrorKind::Dtype
        );
    }
}

#[test]
fn shifts_refuse_a_pair_without_a_table_dtype_and_a_float_operand() {
    for left_shift in [true, false] {
        refuses_pairs(left_shift);
    }
}

fn refuses_pairs(left_shift: bool) {
    let left = Tensor::from_slice(&[1u128, 2]).unwrap();
    for right in [
        Tensor::from_slice(&[1i8, 2]).unwrap(),
        Tensor::from_slice(&[1i64, 2]).unwrap(),
        Tensor::from_slice(&[1i128, 2]).unwrap(),
    ] {
        let error = shift(left_shift, &left, &right).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Dtype);
        let error = shift(left_shift, &right, &left).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Dtype);
    }

    // PyTorch cannot promote an unsigned 16-, 32- or 64-bit integer with another dtype of its rank
    // class (`i32 << u16`): the pair is a `Dtype` error in both orders, with a dimensioned Bool
    // too; the same dtype is not a promotion.
    for (wide, narrow) in [
        (
            Tensor::from_slice(&[1i32, 2]).unwrap(),
            Tensor::from_slice(&[1u16, 2]).unwrap(),
        ),
        (
            Tensor::from_slice(&[1u8, 2]).unwrap(),
            Tensor::from_slice(&[1u64, 2]).unwrap(),
        ),
        (
            Tensor::from_slice(&[1i64, 2]).unwrap(),
            Tensor::from_slice(&[1u32, 2]).unwrap(),
        ),
        (
            Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap(),
            Tensor::from_slice(&[1u16, 2]).unwrap(),
        ),
    ] {
        assert_eq!(
            shift(left_shift, &wide, &narrow).err().unwrap().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(
            shift(left_shift, &narrow, &wide).err().unwrap().kind(),
            ErrorKind::Dtype
        );
    }

    assert_eq!(
        shift(
            left_shift,
            &Tensor::from_slice(&[3u16, 4]).unwrap(),
            &Tensor::from_slice(&[1u16, 2]).unwrap()
        )
        .unwrap()
        .to_vec::<u16>()
        .unwrap(),
        if left_shift { [6, 16] } else { [1, 1] }
    );

    // A rank-zero operand beside a dimensioned integer is not promoted by ATen: the dimensioned
    // dtype is the result, whatever the scalar's dtype.
    let by_scalar = shift(
        left_shift,
        &Tensor::from_slice(&[1i32, 2]).unwrap(),
        &Tensor::scalar(3u16).unwrap(),
    )
    .unwrap();
    assert_eq!(by_scalar.dtype().identity(), I32_DTYPE.identity());
    assert_eq!(
        by_scalar.to_vec::<i32>().unwrap(),
        if left_shift { [8, 16] } else { [0, 0] }
    );

    let float = Tensor::from_slice(&[1.0f64, 2.0]).unwrap();
    for integer in [
        Tensor::from_slice(&[1i32, 2]).unwrap(),
        Tensor::from_slice(&[1u8, 2]).unwrap(),
    ] {
        assert_eq!(
            shift(left_shift, &integer, &float).err().unwrap().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(
            shift(left_shift, &float, &integer).err().unwrap().kind(),
            ErrorKind::Dtype
        );
    }
}
