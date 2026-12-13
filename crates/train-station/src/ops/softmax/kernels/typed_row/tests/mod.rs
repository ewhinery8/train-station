//! F64 softmax rows that keep their exponentials against the two-pass row they replace,
//! bit for bit, at every ISA: every length to 70 and around each vector width and block,
//! NaNs of several payloads, infinities, masked rows, signed zeros and maximum ties.

use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::simd::Isa;

use super::{packed, run, statistics_avx2, statistics_avx512, statistics_sse};

macro_rules! two_pass {
    ($name:ident, $feature:literal, $lanes:ident, $statistics:ident) => {
        /// The row as it was formed before terms were kept: statistics, then a second
        /// exponential per element in the normalization.
        ///
        /// # Safety
        /// The host supports the features; the spans cover `count` disjoint F64 slots.
        #[target_feature(enable = $feature)]
        unsafe fn $name(pointers: (*const u8, *mut u8), count: usize) {
            // SAFETY: the caller proves the spans and the features.
            unsafe {
                let statistics = $statistics::<f64>(pointers.0.cast::<f64>(), count);
                packed::<f64, <f64 as LaneElement>::$lanes, false>(pointers, count, statistics);
            }
        }
    };
}
two_pass!(two_pass_sse, "sse2", Sse, statistics_sse);
two_pass!(two_pass_avx2, "avx2,fma", Avx2, statistics_avx2);
two_pass!(two_pass_avx512, "avx512f", Avx512, statistics_avx512);

const CANARY: u64 = 0x7ff8_dead_beef_0001;

/// `values` through `body` into an offset destination between two canaries.
fn row(values: &[f64], body: impl FnOnce((*const u8, *mut u8))) -> Vec<u64> {
    let mut output = vec![f64::from_bits(CANARY); values.len() + 2];
    // SAFETY: the destination starts one slot in and holds `values.len()` slots.
    let destination = unsafe { output.as_mut_ptr().add(1) };
    body((values.as_ptr().cast(), destination.cast()));
    assert_eq!(output[0].to_bits(), CANARY);
    assert_eq!(output[values.len() + 1].to_bits(), CANARY);
    output[1..=values.len()]
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn compare(values: &[f64], isa: Option<Isa>) {
    let count = values.len();
    let strides = (8, 8);
    // SAFETY: disjoint spans of `count` slots; `isa` is host-available.
    let actual = row(values, |pointers| unsafe {
        run::<f64, false>(isa, pointers, strides, count)
    });
    // SAFETY: as above, through the two-pass row of the same ISA.
    let expected = row(values, |pointers| unsafe {
        match isa {
            Some(Isa::Sse) => two_pass_sse(pointers, count),
            Some(Isa::Avx2) => two_pass_avx2(pointers, count),
            Some(Isa::Avx512) => two_pass_avx512(pointers, count),
            None => run::<f64, false>(None, pointers, strides, count),
        }
    });

    assert_eq!(actual, expected, "{isa:?}, length {count}, row {values:?}");
}

fn rows(count: usize) -> Vec<Vec<f64>> {
    let mut seed = 0x2545_f491u32 ^ count as u32;
    let base: Vec<f64> = (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(seed as i32) / f64::from(1u32 << 25)
        })
        .collect();
    let positions: Vec<usize> = [0, 1, count / 2, count.saturating_sub(2), count - 1]
        .into_iter()
        .filter(|&position| position < count)
        .collect();
    let mut rows = vec![
        base.clone(),
        vec![f64::NEG_INFINITY; count],
        vec![-0.0; count],
        vec![0.0; count],
        vec![-3.5; count],
    ];

    for &position in &positions {
        let mirror = count - 1 - position.min(count - 1);
        for special in [
            f64::from_bits(0x7ff8_0000_0000_1234),
            f64::from_bits(0xfff8_0000_0000_4321),
            f64::from_bits(0x7ff0_0000_0000_1234),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
        ] {
            let mut row = base.clone();
            row[position] = special;
            rows.push(row);
        }

        let mut row = base.clone();
        row[position] = f64::from_bits(0x7ff8_0000_0000_0001);
        row[mirror] = f64::from_bits(0xfff8_0000_0000_0002);
        rows.push(row);

        let mut masked = vec![f64::NEG_INFINITY; count];
        masked[position] = -2.0;
        rows.push(masked);
        let mut zeros = vec![-1.0; count];
        zeros[position] = 0.0;
        zeros[mirror] = -0.0;
        rows.push(zeros);
    }

    let mut ties: Vec<f64> = base.iter().map(|value| value.min(60.0)).collect();
    for &position in &positions {
        ties[position] = 64.0;
    }
    rows.push(ties);

    rows
}

#[test]
fn kept_f64_terms_divide_to_the_two_pass_row_at_every_length_and_isa() {
    for count in (1..=70).chain([255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4097]) {
        for values in rows(count) {
            for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
                if Isa::optional_available(isa) {
                    compare(&values, isa);
                }
            }
        }
    }
}
