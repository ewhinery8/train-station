//! Retained literal integer large-K regression, independent of the general native model.

/// Numerators and both full native forms derive only from the fixed source fixture.
pub(in crate::correctness::conv_edges) fn patterns() -> (Vec<i32>, [Vec<u16>; 2]) {
    let mut exact = Vec::with_capacity(1161);
    let mut forms = [Vec::with_capacity(1161), Vec::with_capacity(1161)];

    for channel in 0..129 {
        for position in 0..9 {
            let partials: [i32; 3] = std::array::from_fn(|kernel| {
                let output = position as isize - kernel as isize;
                if !(0..7).contains(&output) {
                    return 0;
                }
                (0..35)
                    .map(|row| {
                        value((row * 129 + channel) * 3 + kernel) * value(row * 7 + output as usize)
                    })
                    .sum()
            });

            exact.push(partials.iter().sum());

            for (form, order) in forms.iter_mut().zip([[0, 1, 2], [2, 1, 0]]) {
                let mut carry = 0;
                for kernel in order {
                    carry = round(carry + round(partials[kernel]));
                }
                form.push(word(carry));
            }
        }
    }

    (exact, forms)
}

fn value(index: usize) -> i32 {
    (index * 11 % 29) as i32 - 14
}

// All products are integer/256. These exact sums fit F32; only BF16 stores round.
// Keep eight significant bits, with ties selecting an even retained significand.
fn round(numerator: i32) -> i32 {
    let magnitude = numerator.unsigned_abs();
    let shift = (32 - magnitude.leading_zeros()).saturating_sub(8);
    if shift == 0 {
        return numerator;
    }

    let quotient = magnitude >> shift;
    let remainder = magnitude & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    let increment = remainder > half || (remainder == half && quotient & 1 != 0);
    let rounded = ((quotient + u32::from(increment)) << shift) as i32;

    if numerator < 0 { -rounded } else { rounded }
}

fn word(numerator: i32) -> u16 {
    if numerator == 0 {
        return 0;
    }

    let magnitude = numerator.unsigned_abs();
    let highest = 31 - magnitude.leading_zeros();
    let significand = if highest >= 7 {
        magnitude >> (highest - 7)
    } else {
        magnitude << (7 - highest)
    };

    let sign = if numerator < 0 { 0x8000 } else { 0 };
    sign | (((highest as i32 - 8 + 127) as u16) << 7) | (significand - 128) as u16
}
