//! Independent mathematical codecs and canonical F32 trees for half validation.
/// Mathematical binary encoding, deliberately independent of production bit manipulation.
pub(in crate::correctness) fn decode(bits: u16, brain: bool) -> f64 {
    let (fraction, bias, maximum) = if brain { (7, 127, 255) } else { (10, 15, 31) };
    let exponent = (bits & 0x7fff) >> fraction;
    let mantissa = bits & ((1 << fraction) - 1);

    let magnitude = if exponent == maximum {
        if mantissa == 0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exponent == 0 {
        f64::from(mantissa) * 2f64.powi(1 - bias - fraction)
    } else {
        (1.0 + f64::from(mantissa) / 2f64.powi(fraction)) * 2f64.powi(i32::from(exponent) - bias)
    };

    if bits & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Nearest representable magnitude, using a binary search over mathematical values.
pub(in crate::correctness) fn encode(value: f64, brain: bool) -> u16 {
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let infinity = if brain { 0x7f80 } else { 0x7c00 };
    let magnitude = value.abs();

    if magnitude.is_nan() {
        return sign | infinity | if brain { 0x40 } else { 0x200 };
    }

    let maximum = decode(infinity - 1, brain);
    let ulp = maximum - decode(infinity - 2, brain);

    if magnitude >= maximum + ulp * 0.5 {
        return sign | infinity;
    }

    let (mut lo, mut hi) = (0u16, infinity - 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if decode(mid, brain) <= magnitude {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    if lo == infinity - 1 {
        return sign | lo;
    }

    let lower = magnitude - decode(lo, brain);
    let upper = decode(lo + 1, brain) - magnitude;

    sign | (lo + u16::from(lower > upper || (lower == upper && lo & 1 != 0)))
}

pub(super) fn sum(values: &[f32]) -> f32 {
    canonical(values, false)
}

pub(super) fn product(values: &[f32]) -> f32 {
    canonical(values, true)
}

fn canonical(values: &[f32], product: bool) -> f32 {
    let combine = |left: f32, right: f32| {
        if product {
            (f64::from(left) * f64::from(right)) as f32
        } else {
            (f64::from(left) + f64::from(right)) as f32
        }
    };

    let mut blocks = Vec::new();
    for block in values.chunks(1024) {
        let mut lanes = [if product { 1.0f32 } else { 0.0 }; 64];
        for (index, &value) in block.iter().enumerate() {
            lanes[index % 64] = combine(lanes[index % 64], value);
        }
        for width in [32, 16, 8, 4, 2, 1] {
            for index in 0..width {
                lanes[index] = combine(lanes[index], lanes[index + width]);
            }
        }
        blocks.push(lanes[0]);
    }

    fn tree(blocks: &[f32], product: bool) -> f32 {
        if blocks.is_empty() {
            return if product { 1.0 } else { 0.0 };
        }

        if blocks.len() == 1 {
            return blocks[0];
        }

        let split = 1usize << (usize::BITS - 1 - (blocks.len() - 1).leading_zeros());
        let left = f64::from(tree(&blocks[..split], product));
        let right = f64::from(tree(&blocks[split..], product));

        if product {
            (left * right) as f32
        } else {
            (left + right) as f32
        }
    }

    tree(&blocks, product)
}
