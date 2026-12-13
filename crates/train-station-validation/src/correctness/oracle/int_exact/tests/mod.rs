use super::{IntSpec, Wide};

const I8: IntSpec = IntSpec {
    bits: 8,
    signed: true,
};
const U8: IntSpec = IntSpec {
    bits: 8,
    signed: false,
};
const I128: IntSpec = IntSpec {
    bits: 128,
    signed: true,
};
const U128: IntSpec = IntSpec {
    bits: 128,
    signed: false,
};

#[test]
fn limits_and_wrap_follow_two_complement() {
    assert_eq!(Wide::max_of(I8), Wide::from_i128(127));
    assert_eq!(Wide::min_of(I8), Wide::from_i128(-128));
    assert_eq!(Wide::max_of(U128), Wide::from_u128(u128::MAX));
    assert_eq!(Wide::min_of(I128), Wide::from_i128(i128::MIN));
    assert_eq!(Wide::from_i128(300).wrapped(U8), Wide::from_i128(44));
    assert_eq!(Wide::from_i128(-1).wrapped(U8), Wide::from_i128(255));
    assert_eq!(Wide::from_i128(200).wrapped(I8), Wide::from_i128(-56));
    assert_eq!(Wide::from_i128(-129).wrapped(I8), Wide::from_i128(127));
    assert_eq!(
        Wide::from_i128(-1).wrapped(U128),
        Wide::from_u128(u128::MAX)
    );
    assert_eq!(Wide::from_i128(-1).to_bytes(U8), vec![255]);
    assert_eq!(Wide::from_bytes(&[0x80], true), Wide::from_i128(-128));
    assert_eq!(Wide::from_bytes(&[0x80], false), Wide::from_i128(128));
}

#[test]
fn division_truncates_toward_zero_and_the_fmod_follows_the_dividend() {
    let case = |left: i128, right: i128| Wide::from_i128(left).divmod(Wide::from_i128(right));
    assert_eq!(case(7, 2), (Wide::from_i128(3), Wide::from_i128(1)));
    assert_eq!(case(-7, 2), (Wide::from_i128(-3), Wide::from_i128(-1)));
    assert_eq!(case(7, -2), (Wide::from_i128(-3), Wide::from_i128(1)));
    assert_eq!(case(-7, -2), (Wide::from_i128(3), Wide::from_i128(-1)));
    assert_eq!(case(0, -5), (Wide::ZERO, Wide::ZERO));

    // MIN / -1 is the unreduced 2^127 with fmod 0.
    let (quotient, fmod) = case(i128::MIN, -1);
    assert_eq!(quotient, Wide::power_of_two(127));
    assert!(fmod.is_zero());

    let big = Wide::from_u128(u128::MAX);
    let (quotient, fmod) = big.mul(big).divmod(big);
    assert_eq!((quotient, fmod), (big, Wide::ZERO));
}

#[test]
fn arithmetic_is_exact_beyond_128_bits() {
    let max = Wide::from_u128(u128::MAX);
    let square = max.mul(max);
    assert_eq!(square.bit_length(), 256);

    // (2^128 - 1)^2 = 2^255 + (2^255 - 2^129) + 1
    let expected = Wide::power_of_two(255)
        .add(Wide::power_of_two(255).sub(Wide::power_of_two(129)))
        .add(Wide::from_u128(1));
    assert_eq!(square, expected);

    assert!(!Wide::from_u128(0b1011_0000).has_low_bits(4));
    assert!(Wide::from_u128(0b1011_0000).has_low_bits(5));
    assert!(Wide::from_i128(-5) < Wide::from_i128(3));
    assert!(Wide::from_i128(-5).mul(Wide::from_i128(-5)) == Wide::from_i128(25));
    assert!(!Wide::from_i128(0).negated().is_negative());
}
