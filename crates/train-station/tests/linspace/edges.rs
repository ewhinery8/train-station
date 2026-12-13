//! Signed zero, subnormal and `±MAX` endpoints: exact endpoint bits, one rounding of the F64
//! interpolation (ties to even), and no overflow even where `end - start` exceeds F32.
use train_station::Tensor;

use super::{bits, definition, of};

const ZERO: u32 = 0;
const NEG_ZERO: u32 = 0x8000_0000;

#[test]
fn signed_zero_endpoints_keep_their_bits_and_interior_zero_is_positive() {
    for (start, end) in [
        (ZERO, ZERO),
        (NEG_ZERO, NEG_ZERO),
        (NEG_ZERO, ZERO),
        (ZERO, NEG_ZERO),
    ] {
        let (first, last) = (f32::from_bits(start), f32::from_bits(end));
        // One lane is `start`, signed zero included.
        assert_eq!(bits(first, last, 1), vec![start]);
        // Two lanes are exactly both endpoint bit patterns.
        assert_eq!(bits(first, last, 2), vec![start, end]);
        // Interior lanes are F64 `start + (end - start) * r`: every zero combination sums to +0
        // (`x - x` and `-0 + +0` are +0 in round-to-nearest), the accepted policy recorded here.
        for steps in [3, 4, 5, 9] {
            let lanes = bits(first, last, steps);
            assert_eq!(lanes[0], start);
            assert_eq!(lanes[steps - 1], end);
            assert!(
                lanes[1..steps - 1].iter().all(|lane| *lane == ZERO),
                "{start:x} {end:x}"
            );
        }
    }

    // A zero endpoint against a nonzero one: the zero lane keeps its sign only at an endpoint.
    assert_eq!(bits(-0.0, 1.0, 3), of(&[-0.0, 0.5, 1.0]));
    assert_eq!(bits(1.0, -0.0, 3), of(&[1.0, 0.5, -0.0]));
    assert_eq!(bits(0.0, -1.0, 3), of(&[0.0, -0.5, -1.0]));
    assert_eq!(bits(-1.0, 0.0, 3), of(&[-1.0, -0.5, 0.0]));
    // The odd-count midpoint of a symmetric span is +0, not -0.
    assert_eq!(bits(-1.0, 1.0, 5)[2], ZERO);
    assert_eq!(bits(1.0, -1.0, 5)[2], ZERO);
}

#[test]
fn subnormal_endpoints_round_ties_to_even_once() {
    let sub = f32::from_bits;
    // Midpoint of 0 and k subnormal units is k/2 units: exact for even k, a tie for odd k.
    assert_eq!(bits(0.0, sub(2), 3), vec![0, 1, 2]);
    assert_eq!(bits(0.0, sub(1), 3), vec![0, 0, 1]); // 0.5 ties to 0 (even)
    assert_eq!(bits(0.0, sub(3), 3), vec![0, 2, 3]); // 1.5 ties to 2 (even)
    assert_eq!(bits(0.0, sub(5), 3), vec![0, 2, 5]); // 2.5 ties to 2 (even)
    assert_eq!(bits(0.0, sub(7), 3), vec![0, 4, 7]); // 3.5 ties to 4 (even)
    // The same ties from the other side and across zero.
    assert_eq!(bits(sub(3), 0.0, 3), vec![3, 2, 0]);
    assert_eq!(bits(sub(1), sub(3), 3), vec![1, 2, 3]);
    assert_eq!(
        bits(sub(0x8000_0001), sub(1), 3),
        vec![0x8000_0001, ZERO, 1]
    );
    // -0.5 unit rounds to -0 (sign kept), the exact zero is +0, +0.5 unit rounds to +0.
    assert_eq!(
        bits(sub(0x8000_0001), sub(1), 5),
        vec![0x8000_0001, NEG_ZERO, ZERO, ZERO, 1]
    );
    // The smallest normal is twice the largest-subnormal-plus-one boundary: its half is subnormal.
    assert_eq!(
        bits(0.0, f32::MIN_POSITIVE, 3),
        vec![0, 0x0040_0000, 0x0080_0000]
    );

    // Subnormal to normal rows follow the definition lane for lane.
    for (start, end, steps) in [
        (sub(1), 1.0e-37, 11),
        (-sub(5), sub(5), 8),
        (sub(0x007f_ffff), f32::MIN_POSITIVE, 6),
        (0.0, sub(1), 64),
    ] {
        assert_eq!(bits(start, end, steps), of(&definition(start, end, steps)));
    }
}

#[test]
fn extreme_finite_endpoints_never_overflow_and_pin_the_accepted_interpolation() {
    let max = f32::MAX;
    // `end - start` is 2 * MAX in F64 (not an F32 overflow): the accepted result is finite.
    assert_eq!(bits(-max, max, 3), of(&[-max, 0.0, max]));
    assert_eq!(bits(max, -max, 3), of(&[max, 0.0, -max]));
    assert_eq!(
        bits(-max, max, 5),
        of(&[-max, -max / 2.0, 0.0, max / 2.0, max])
    );
    assert_eq!(bits(0.0, max, 3), of(&[0.0, max / 2.0, max]));
    assert_eq!(bits(max, 0.0, 3), of(&[max, max / 2.0, 0.0]));
    assert_eq!(bits(max, max, 4), vec![max.to_bits(); 4]);
    assert_eq!(bits(-max, -max, 4), vec![(-max).to_bits(); 4]);

    // Long ranges stay finite and monotone, with exact endpoints.
    for (start, end) in [(-max, max), (max, -max), (-max, 0.0), (1.0e-45, max)] {
        let lanes = Tensor::linspace(start, end, 1001)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();

        assert_eq!(lanes[0].to_bits(), start.to_bits());
        assert_eq!(lanes[1000].to_bits(), end.to_bits());
        assert!(lanes.iter().all(|lane| lane.is_finite()), "{start} {end}");

        let ascending = start < end;
        assert!(
            lanes.windows(2).all(|pair| if ascending {
                pair[0] <= pair[1]
            } else {
                pair[0] >= pair[1]
            }),
            "{start} {end}"
        );

        assert_eq!(bits(start, end, 1001), of(&definition(start, end, 1001)));
    }
}
