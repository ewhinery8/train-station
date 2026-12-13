//! Bitwise comparisons with the original ordered max-sum and row formulas.

use crate::ops::shared::canonical::maxsum::{canonical_max_sum, packed_max_sum, stored_max_sum};
use crate::ops::shared::canonical::{BLOCK, LANES};
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::exp_lanes;
use crate::ops::shared::simd::Isa;

fn check<const LOG: bool>(values: &[f32], isa: Option<Isa>) {
    let expected = canonical_max_sum(values.len(), |index| values[index]);
    // SAFETY: values is initialized and callers select only host-available ISAs.
    let actual = unsafe { packed_max_sum(values.as_ptr(), values.len(), isa) };

    assert_eq!(actual.max.to_bits(), expected.max.to_bits());
    assert_sum(actual.sum, expected.sum, values);
    let shift = expected.sum.ln();

    let canary = f32::from_bits(0x7fc1_2345);
    let mut output = vec![canary; values.len() + 2];
    // SAFETY: the input and output spans are disjoint, initialized and in bounds;
    // output[1..] deliberately has an offset, and isa is host-available.
    unsafe {
        super::normalize::<LOG>(
            isa,
            (values.as_ptr(), output.as_mut_ptr().add(1)),
            values.len(),
            actual,
            shift,
        );
    }

    assert_eq!(output[0].to_bits(), canary.to_bits());
    assert_eq!(output[values.len() + 1].to_bits(), canary.to_bits());

    if !LOG {
        kept_terms_divide_to_the_same_row(values, isa, &output);
    }

    for (index, &value) in values.iter().enumerate() {
        let expected_value = if LOG {
            if expected.max.is_finite() {
                value - expected.max - shift
            } else {
                f32::NAN
            }
        } else {
            let mut numerator = 0.0;
            // SAFETY: numerator is one exclusive F32 slot.
            unsafe { exp_lanes(F32x1::splat(value - expected.max)).store(&mut numerator) };
            numerator / expected.sum
        };

        assert_eq!(
            output[index + 1].to_bits(),
            expected_value.to_bits(),
            "{isa:?}, length {}, index {index}, log {LOG}",
            values.len(),
        );
    }
}

/// The row sum keeps the ordered walk's bits, except its NaN payload when the row holds two:
/// the first NaN is the maximum, every term is then a NaN, and the terms of another payload
/// meet it in the canonical sum, where IEEE 754 and Rust leave the surviving payload to the
/// compiled operand order (as in `canonical_sum_row`). The maximum and every published
/// element still keep exact bits; the row's NaN sum is never published.
fn assert_sum(actual: f32, expected: f32, values: &[f32]) {
    if actual.to_bits() == expected.to_bits() {
        return;
    }

    let mut payloads: Vec<u32> = values
        .iter()
        .filter(|value| value.is_nan())
        .map(|value| value.to_bits() | 0x0040_0000)
        .collect();
    payloads.sort_unstable();
    payloads.dedup();

    assert!(
        payloads.len() > 1 && actual.is_nan() && expected.is_nan(),
        "sum {:#010x}, expected {:#010x}, length {}",
        actual.to_bits(),
        expected.to_bits(),
        values.len()
    );
}

/// The statistics pass that keeps its exponentials, then the in-place division, against
/// the two-pass row in `output` (canary, row, canary).
fn kept_terms_divide_to_the_same_row(values: &[f32], isa: Option<Isa>, output: &[f32]) {
    let expected = canonical_max_sum(values.len(), |index| values[index]);
    let canary = output[0];
    let mut kept_row = vec![canary; values.len() + 2];
    // SAFETY: the input and the offset output are disjoint, in bounds and as long as the
    // row; isa is host-available.
    let (statistics, kept) = unsafe {
        stored_max_sum(
            (values.as_ptr(), kept_row.as_mut_ptr().add(1)),
            values.len(),
            isa,
        )
    };

    assert_eq!(statistics.max.to_bits(), expected.max.to_bits());
    assert_sum(statistics.sum, expected.sum, values);
    // Kept exactly when one vector block took the lane path.
    assert_eq!(
        kept,
        isa.is_some()
            && !values.is_empty()
            && values.len() <= BLOCK
            && expected.max.is_finite()
            && expected.max != 0.0,
        "{isa:?}, length {}",
        values.len(),
    );

    if kept {
        // SAFETY: the kept terms fill the row's slots; isa is host-available.
        unsafe {
            super::scale(
                isa,
                (kept_row.as_mut_ptr().add(1), values.len()),
                statistics.sum,
            )
        };
    } else {
        // Nothing was written, so the two-pass row is the result.
        assert!(
            kept_row
                .iter()
                .all(|slot| slot.to_bits() == canary.to_bits())
        );
        return;
    }

    for (index, (kept, expected)) in kept_row.iter().zip(output).enumerate() {
        assert_eq!(
            kept.to_bits(),
            expected.to_bits(),
            "{isa:?}, length {}, slot {index}",
            values.len(),
        );
    }
}

#[test]
fn one_block_rows_with_masked_and_underflowing_entries_keep_their_terms() {
    for count in [1, 5, 8, 9, 63, 64, 65, 127, 500, BLOCK - 1, BLOCK] {
        for stride in [2, 3, 7] {
            let mut seed = 0x9e37_79b9u32;
            let values: Vec<f32> = (0..count)
                .map(|index| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    match index % stride {
                        0 => (seed as i32 % 16_384) as f32 / 512.0,
                        1 => f32::NEG_INFINITY,
                        2 => -230.0 - (seed % 97) as f32,
                        _ => (seed % 31) as f32 * -0.25,
                    }
                })
                .collect();

            each_isa(|isa| check::<false>(&values, isa));
        }
    }
}

fn each_isa(mut body: impl FnMut(Option<Isa>)) {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
        if Isa::optional_available(isa) {
            body(isa);
        }
    }
}

#[test]
fn packed_rows_preserve_seeded_canonical_trees_offsets_and_tails() {
    let lengths = (0..=17).chain([
        LANES - 1,
        LANES,
        LANES + 1,
        BLOCK - 1,
        BLOCK,
        BLOCK + 1,
        2 * BLOCK - 1,
        3 * BLOCK + 17,
        8 * BLOCK + 1,
        65 * BLOCK + 7,
    ]);

    for count in lengths {
        let mut seed = 0x1234_5678u32;
        let values: Vec<f32> = (0..count + 4)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 % 16_384) as f32 / 128.0
            })
            .collect();

        for offset in 0..4 {
            let row = &values[offset..offset + count];
            each_isa(|isa| {
                check::<false>(row, isa);
                check::<true>(row, isa);
            });
        }
    }
}

#[test]
fn packed_rows_preserve_special_blocks_and_first_winner_bits() {
    let mut fixtures = vec![
        vec![-0.0; BLOCK + 17],
        vec![f32::NEG_INFINITY; 3 * BLOCK + 7],
        vec![1.0e30; BLOCK + 1],
        vec![f32::MAX, -f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)],
    ];

    let mut masked = vec![f32::NEG_INFINITY; 3 * BLOCK + 7];
    masked[BLOCK + 5] = 3.0;
    masked[3 * BLOCK] = 1.0;
    fixtures.push(masked);

    for position in [0, 1, 7, 8, 15, 16, LANES - 1, BLOCK - 1, BLOCK, BLOCK + 8] {
        for special in [
            f32::INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0x7f80_1234),
        ] {
            let mut values = vec![-1.0; 2 * BLOCK + 17];
            values[position] = special;
            values[position + 1] = f32::from_bits(0xffc0_4321);
            fixtures.push(values);
        }

        let mut zeros = vec![-0.0; 2 * BLOCK + 17];
        zeros[position] = 0.0;
        fixtures.push(zeros);
    }

    for values in fixtures {
        each_isa(|isa| {
            check::<false>(&values, isa);
            check::<true>(&values, isa);
        });
    }
}

/// Rows of every length to 70 and around each vector width and block, with NaNs of
/// several payloads anywhere, infinities, all-masked rows, signed zeros and maximum ties
/// at several positions: the packed statistics (and the kept terms) at every ISA against
/// the ordered max-sum walk.
#[test]
fn every_length_and_special_row_keeps_the_ordered_bits() {
    for count in (1..=70).chain([255, 256, 257, 1023, 1024, 1025, 4097]) {
        for values in special_rows(count) {
            each_isa(|isa| {
                check::<false>(&values, isa);
                check::<true>(&values, isa);
            });
        }
    }
}

fn special_rows(count: usize) -> Vec<Vec<f32>> {
    let mut seed = 0x2545_f491u32 ^ count as u32;
    let base: Vec<f32> = (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 % 16_384) as f32 / 256.0
        })
        .collect();
    let positions: Vec<usize> = [0, 1, count / 2, count.saturating_sub(2), count - 1]
        .into_iter()
        .filter(|&position| position < count)
        .collect();
    let mut rows = vec![
        base.clone(),
        vec![f32::NEG_INFINITY; count],
        vec![-0.0; count],
        vec![0.0; count],
        vec![-3.5; count],
    ];

    for &position in &positions {
        for special in [
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_4321),
            f32::from_bits(0x7f80_1234),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
        ] {
            let mut row = base.clone();
            row[position] = special;
            rows.push(row);
        }

        // Two NaNs of different payloads: the first must win wherever it sits.
        let mut row = base.clone();
        row[position] = f32::from_bits(0x7fc0_0001);
        row[count - 1 - position.min(count - 1)] = f32::from_bits(0xffc0_0002);
        rows.push(row);

        // A masked row with one live entry, and a zero maximum of either sign.
        let mut masked = vec![f32::NEG_INFINITY; count];
        masked[position] = -2.0;
        rows.push(masked);
        let mut zeros = vec![-1.0; count];
        zeros[position] = 0.0;
        zeros[count - 1 - position.min(count - 1)] = -0.0;
        rows.push(zeros);
    }

    // Ties of the maximum at several positions, among smaller values.
    let mut ties = base.iter().map(|value| value.min(60.0)).collect::<Vec<_>>();
    for &position in &positions {
        ties[position] = 64.0;
    }
    rows.push(ties);

    rows
}
