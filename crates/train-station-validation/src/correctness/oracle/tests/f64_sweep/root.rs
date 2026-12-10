//! Correctly rounded reciprocal and reciprocal root from integer significands.

use std::cmp::Ordering;

/// `x = significand * 2^exponent`, with a 53-bit significand, for finite positive `x`.
fn normalized(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let exponent_field = (bits >> 52) as i32;
    let fraction = bits & ((1 << 52) - 1);

    if exponent_field == 0 {
        let shift = fraction.leading_zeros() - 11;
        (fraction << shift, -1074 - shift as i32)
    } else {
        (fraction | (1 << 52), exponent_field - 1075)
    }
}

pub(super) fn reciprocal(x: f64) -> f64 {
    let (significand, exponent) = normalized(x);
    let result_exponent = -(exponent + 52) - 1;

    if result_exponent > 1023 {
        return f64::INFINITY;
    }

    // In the subnormal range the output spacing is fixed at 2^-1074.
    let spacing_exponent = (result_exponent - 52).max(-1074);
    let numerator = 1u128 << (-exponent - spacing_exponent);
    let divisor = u128::from(significand);
    let mut quotient = numerator / divisor;
    let remainder = numerator % divisor;
    let rounds_up = 2 * remainder > divisor || (2 * remainder == divisor && quotient & 1 == 1);
    quotient += u128::from(rounds_up);

    // Construct the spacing without powi: its intermediate reciprocal can overflow at -1074.
    let spacing = if spacing_exponent < -1022 {
        f64::from_bits(1 << (spacing_exponent + 1074))
    } else {
        f64::from_bits(((spacing_exponent + 1023) as u64) << 52)
    };

    quotient as f64 * spacing
}

/// Compare the exact (at most 161-bit) `square * significand` to `2^power`.
fn compare_product(square: u128, significand: u64, power: i32) -> Ordering {
    let low_product = u128::from(square as u64) * u128::from(significand);
    let high_product = (square >> 64) * u128::from(significand) + (low_product >> 64);
    let product = [
        low_product as u64,
        high_product as u64,
        (high_product >> 64) as u64,
    ];
    let mut target = [0u64; 3];
    target[power as usize / 64] = 1 << (power % 64);

    product.into_iter().rev().cmp(target.into_iter().rev())
}

pub(super) fn reciprocal_root(x: f64) -> f64 {
    let (significand, exponent) = normalized(x);
    let result_exponent = -(exponent + 52).div_euclid(2) - 1;
    let power = -exponent + 104 - 2 * result_exponent;
    let mut lower = 1u64 << 52;
    let mut upper = 1u64 << 53;

    // Find floor(sqrt(2^power / significand)). All comparisons are exact integer products.
    while lower < upper {
        let middle = lower + (upper - lower).div_ceil(2);
        let square = u128::from(middle) * u128::from(middle);

        if compare_product(square, significand, power) == Ordering::Greater {
            upper = middle - 1;
        } else {
            lower = middle;
        }
    }

    // Compare the squared midpoint (lower + 1/2)^2 with the exact reciprocal radicand.
    let midpoint = u128::from(2 * lower + 1);
    let comparison = compare_product(midpoint * midpoint, significand, power + 2);
    let rounds_up =
        comparison == Ordering::Less || (comparison == Ordering::Equal && lower & 1 == 1);
    let rounded = lower + u64::from(rounds_up);

    // The reciprocal root of every finite positive F64 is normal.
    rounded as f64 * 2.0f64.powi(result_exponent - 52)
}
