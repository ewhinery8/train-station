use super::{
    IntSpec, Wide, bitwise, floor_remainder, fmod, not, quotient, shift_amount, shift_left,
    shift_right,
};

const I8: IntSpec = IntSpec {
    bits: 8,
    signed: true,
};
const U8: IntSpec = IntSpec {
    bits: 8,
    signed: false,
};

#[test]
fn quotient_rejects_zero_and_the_overflowing_minimum() {
    let value = |integer: i128| Wide::from_i128(integer);
    assert_eq!(quotient(I8, value(-128), value(-1)), None);
    assert_eq!(quotient(I8, value(5), value(0)), None);
    assert_eq!(quotient(I8, value(-128), value(1)), Some(value(-128)));
    assert_eq!(quotient(U8, value(255), value(-1)), Some(value(-255)));
    assert_eq!(fmod(value(-128), value(-1)), Some(Wide::ZERO));
    assert_eq!(fmod(value(-7), value(3)), Some(value(-1)));
}

#[test]
fn floor_remainder_keeps_the_sign_of_the_divisor() {
    let value = |integer: i128| Wide::from_i128(integer);

    for (left, right, want) in [
        (7, 3, 1),
        (-7, 3, 2),
        (7, -3, -2),
        (-7, -3, -1),
        (6, 3, 0),
        (-6, 3, 0),
        (6, -3, 0),
        (0, -5, 0),
        (-1, 5, 4),
        (1, -5, -4),
        (-128, -1, 0),
        (-128, 1, 0),
        (-128, 127, 126),
        (127, -128, -1),
        (-128, 3, 1),
        (255, 7, 3),
    ] {
        assert_eq!(
            floor_remainder(value(left), value(right)),
            Some(value(want)),
            "{left} % {right}"
        );
    }

    assert_eq!(floor_remainder(value(5), Wide::ZERO), None);
}

#[test]
fn shifts_follow_floor_and_wrap() {
    let value = |integer: i128| Wide::from_i128(integer);
    assert_eq!(shift_right(value(-8), 1), value(-4));
    assert_eq!(shift_right(value(-7), 1), value(-4));
    assert_eq!(shift_right(value(-1), 7), value(-1));
    assert_eq!(shift_right(value(7), 1), value(3));
    assert_eq!(shift_left(I8, value(1), 7), value(-128));
    assert_eq!(shift_left(U8, value(3), 7), value(128));
    assert_eq!(shift_amount(I8, value(7)), Some(7));
    assert_eq!(shift_amount(I8, value(8)), None);
    assert_eq!(shift_amount(I8, value(-1)), None);

    // By the full width a right shift keeps the sign only: 0, or -1 for a negative value.
    assert_eq!(shift_right(value(-128), 8), value(-1));
    assert_eq!(shift_right(value(-1), 8), value(-1));
    assert_eq!(shift_right(value(127), 8), Wide::ZERO);
    assert_eq!(shift_right(value(255), 8), Wide::ZERO);
    assert_eq!(not(I8, false, value(0)), value(-1));
    assert_eq!(not(U8, false, value(0)), value(255));
    assert_eq!(not(U8, true, value(1)), value(0));

    assert_eq!(
        bitwise(I8, (value(-1), value(0x0F)), |left, right| left & right),
        value(15)
    );
}
