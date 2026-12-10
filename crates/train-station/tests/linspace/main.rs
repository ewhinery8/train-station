//! `linspace` F32 core matrix on the public API: step counts, ascending/descending/equal
//! endpoints and interior values against the documented definition. The definition: the first
//! lane is `start` and the last lane is `end` bit for bit (one lane is `start`), and every
//! interior lane `i` of `n` is `f32(f64(start) + (f64(end) - f64(start)) * (i / (n - 1)))`, one
//! rounding to F32. Signed zeros, subnormal and `±MAX` endpoints are in `edges`; nonfinite
//! endpoints, the layout limit, output properties and worker-budget invariance are in `refusals`.
mod edges;
mod refusals;

use train_station::Tensor;

/// The definition above, written once per lane from the endpoint values.
pub(crate) fn definition(start: f32, end: f32, steps: usize) -> Vec<f32> {
    (0..steps)
        .map(|index| {
            if index == 0 {
                start
            } else if index + 1 == steps {
                end
            } else {
                let ratio = index as f64 / (steps - 1) as f64;
                (f64::from(start) + (f64::from(end) - f64::from(start)) * ratio) as f32
            }
        })
        .collect()
}

/// Builds the range and returns its F32 bit patterns.
pub(crate) fn bits(start: f32, end: f32, steps: usize) -> Vec<u32> {
    Tensor::linspace(start, end, steps)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// F32 bit patterns of a list of values.
pub(crate) fn of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn step_counts_zero_one_two_and_three_are_exact() {
    assert!(bits(-1.0, 1.0, 0).is_empty());
    assert_eq!(bits(2.5, 9.0, 0).len(), 0);
    // One lane is `start`, whatever `end` is.
    assert_eq!(bits(-1.0, 1.0, 1), of(&[-1.0]));
    assert_eq!(bits(7.25, -3.0, 1), of(&[7.25]));
    assert_eq!(bits(3.0, 3.0, 1), of(&[3.0]));
    // Two lanes are exactly both endpoints.
    assert_eq!(bits(-1.0, 1.0, 2), of(&[-1.0, 1.0]));
    assert_eq!(bits(0.1, 0.3, 2), of(&[0.1, 0.3]));
    assert_eq!(bits(5.0, -5.0, 2), of(&[5.0, -5.0]));
    // Three lanes put the midpoint at the interior.
    assert_eq!(bits(-1.0, 1.0, 3), of(&[-1.0, 0.0, 1.0]));
    assert_eq!(bits(0.0, 1.0, 3), of(&[0.0, 0.5, 1.0]));
    assert_eq!(bits(2.0, 4.0, 3), of(&[2.0, 3.0, 4.0]));
}

#[test]
fn dyadic_ratios_are_hand_written_exact_values() {
    assert_eq!(bits(-1.0, 1.0, 5), of(&[-1.0, -0.5, 0.0, 0.5, 1.0]));
    assert_eq!(bits(0.0, 1.0, 5), of(&[0.0, 0.25, 0.5, 0.75, 1.0]));
    assert_eq!(
        bits(0.0, 1.0, 9),
        of(&[0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])
    );
    // Integral steps from an even and an odd count.
    assert_eq!(
        bits(0.0, 10.0, 11),
        of(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    );
    assert_eq!(bits(1.0, 7.0, 4), of(&[1.0, 3.0, 5.0, 7.0]));
    assert_eq!(
        bits(-3.0, 3.0, 7),
        of(&[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    );
}

#[test]
fn descending_endpoints_negate_the_ascending_rows() {
    for steps in [2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 33] {
        let down = bits(1.0, -1.0, steps);
        let up = bits(-1.0, 1.0, steps);
        // lane `i` is `1 - 2r` against `-1 + 2r`: F64 subtraction is antisymmetric, so lanes are exact negations.
        let negated: Vec<u32> = up.iter().map(|bits| bits ^ 0x8000_0000).collect();

        for (index, (down_bits, up_bits)) in down.iter().zip(&negated).enumerate() {
            let lane = f32::from_bits(*down_bits);
            let mirror = f32::from_bits(*up_bits);
            // Zero compares equal in either sign: the interior zero of an odd count is +0.
            assert!(lane == mirror, "{steps} {index} {lane} {mirror}");
        }

        assert_eq!(down[0], 1.0f32.to_bits());
        assert_eq!(down[steps - 1], (-1.0f32).to_bits());
    }

    assert_eq!(bits(10.0, 0.0, 6), of(&[10.0, 8.0, 6.0, 4.0, 2.0, 0.0]));
}

#[test]
fn equal_endpoints_repeat_the_endpoint_bit_for_bit() {
    for value in [1.0f32, -1.0, 0.1, -7.5e-3, 123_456.79, f32::MAX, -f32::MAX] {
        for steps in [1, 2, 3, 4, 5, 64] {
            assert_eq!(bits(value, value, steps), vec![value.to_bits(); steps]);
        }
    }
}

#[test]
fn endpoints_are_exact_and_interior_follows_the_definition_with_one_rounding() {
    // Values chosen so that rounding the F64 interpolation once differs from an F32 step
    // evaluated lane by lane for at least some lanes (0.1 and 0.3 are not dyadic).
    let rows: [(f32, f32, usize); 16] = [
        (0.1, 0.3, 7),
        (0.3, 0.1, 7),
        (-0.1, 0.7, 10),
        (1.0e-3, 2.0e3, 33),
        (-5.5e8, 4.2e8, 101),
        (1.0, 1.000_000_1, 9),
        (1.0, 1.000_000_1, 64),
        (16_777_216.0, 16_777_220.0, 5),
        (-0.3, -0.7, 17),
        (3.0e-30, -9.0e-30, 12),
        (1.0e20, 1.0e-20, 13),
        (f32::MIN_POSITIVE, 1.0, 21),
        (123.456, -654.321, 1000),
        (0.0, 1.0, 1001),
        (-1.0, 1.0, 1000),
        (0.7, 0.7000001, 257),
    ];

    for (start, end, steps) in rows {
        let actual = bits(start, end, steps);
        let expected = of(&definition(start, end, steps));

        assert_eq!(actual.len(), steps);
        assert_eq!(actual[0], start.to_bits());
        assert_eq!(actual[steps - 1], end.to_bits());
        assert_eq!(actual, expected, "{start} {end} {steps}");
    }
}

#[test]
fn interior_lanes_are_within_half_an_ulp_of_the_exact_rational_value() {
    // Endpoints with exponents in [-20, 20] are integers in units of 2^-43, so the exact lane
    // `(start * (n - 1 - i) + end * i) / (n - 1)` is an `i128` quotient; the F64 rounding
    // inside the library plus one F32 rounding stays within half an F32 ulp plus 2^-29 of it.
    const UNIT_SHIFT: i32 = 43;
    fn scaled(value: f32) -> i128 {
        let scaled = f64::from(value) * 2f64.powi(UNIT_SHIFT);
        assert_eq!(scaled.fract(), 0.0);
        scaled as i128
    }

    let rows: [(f32, f32, usize); 8] = [
        (0.1, 0.3, 7),
        (-0.1, 0.7, 10),
        (1.0e-3, 2.0e3, 33),
        (-5.5e4, 4.2e4, 101),
        (1.0, 1.000_000_1, 64),
        (123.456, -654.321, 1000),
        (0.7, 0.700_000_1, 257),
        (-0.3, -0.7, 17),
    ];

    for (start, end, steps) in rows {
        let (from, to) = (scaled(start), scaled(end));
        let n1 = (steps - 1) as i128;
        let lanes = bits(start, end, steps);

        for (index, lane) in lanes.iter().enumerate().take(steps - 1).skip(1) {
            let numerator = from * (n1 - index as i128) + to * index as i128;
            // Quotient and remainder in units of 2^-43, then to F64 with one rounding.
            let (quotient, remainder) = (numerator / n1, numerator % n1);
            let exact = (quotient as f64 + remainder as f64 / n1 as f64) / 2f64.powi(UNIT_SHIFT);
            let lane = f32::from_bits(*lane);
            let ulp = f64::from(f32::from_bits(lane.abs().to_bits() + 1) - lane.abs());
            let error = (f64::from(lane) - exact).abs();

            assert!(
                error <= 0.5 * ulp * (1.0 + 2f64.powi(-20)),
                "{start} {end} {steps} lane {index}: {lane} vs {exact}"
            );
        }
    }
}
