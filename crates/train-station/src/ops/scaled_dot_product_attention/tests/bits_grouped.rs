//! Grouped-query heads on the fused kernel: each key and value head serves a run of
//! consecutive query heads and is read in place, and its gradient chains continue over
//! those heads in ascending order under every schedule. The calls reach the kernel
//! through its attributes; the public method keeps grouped heads on the composed path.

use crate::ops::scaled_dot_product_attention::tests::bits_cases::{
    Case, MaskShape, Masking, Shape, read,
};
use crate::ops::scaled_dot_product_attention::tests::bits_contract::{Runs, seed};
use crate::ops::scaled_dot_product_attention::tests::bits_operands::{Mix, Storage, differing};

#[test]
fn grouped_heads_match_the_reference_bits_and_gradients_under_every_schedule() {
    let runs = Runs::new();
    // The query, key and value prefixes; the head axis is the last of each.
    let prefixes: [[&[usize]; 3]; 5] = [
        [&[2, 8], &[2, 2], &[2, 2]],
        [&[8], &[2], &[4]],
        [&[6], &[3], &[1]],
        [&[2, 4], &[1, 2], &[2, 4]],
        [&[3, 4], &[4], &[1, 1]],
    ];
    let maskings = [
        Masking::Open,
        Masking::Causal,
        Masking::Bool(MaskShape::Padding),
        Masking::Float(MaskShape::Batched),
        Masking::CausalFloat(MaskShape::Full),
    ];
    let shapes = [
        ((33, 40, 16, 8), Storage::Dense, Mix::Plain),
        ((5, 1100, 8, 16), Storage::Spaced, Mix::Plain),
        ((17, 20, 64, 33), Storage::DepthMajor, Mix::Sparse),
    ];

    for prefixes in prefixes {
        for (extents, value, mix) in shapes {
            for masking in maskings {
                let shape = Shape {
                    extents,
                    prefixes,
                    storages: [Storage::Dense, Storage::Padded, value],
                };
                let mut case = Case::new(shape, (masking, mix, 163));
                case.grouped = true;
                assert_eq!(case.prefix, prefixes[0]);

                // Every gradient, and the demands whose jobs follow other classes.
                let label = format!("{shape:?} {masking:?} {mix:?}");
                runs.demands((&case, &seed(&case), &label), &[&[1], &[2], &[0, 2]]);
            }
        }
    }
}

#[test]
fn grouped_heads_give_the_bits_of_their_repeated_operands() {
    let runs = Runs::new();
    let shape = Shape {
        extents: (20, 24, 8, 6),
        prefixes: [&[2, 6], &[2, 3], &[2, 2]],
        storages: [Storage::Dense; 3],
    };
    let mut grouped = Case::new(shape, (Masking::Causal, Mix::Plain, 167));
    grouped.grouped = true;

    // The same call with every key and value head written out.
    let mut plain = Case::new(shape, (Masking::Causal, Mix::Plain, 167));
    for (operand, own) in [(&mut plain.key, [2, 3]), (&mut plain.value, [2, 2])] {
        let matrix = operand.values.len() / (own[0] * own[1]);
        let held = operand.values.clone();
        operand.values.clear();
        for batch in 0..12 {
            let source = read(&[2, 6], &own, batch);
            operand
                .values
                .extend_from_slice(&held[source * matrix..(source + 1) * matrix]);
        }
        operand.shape[..2].copy_from_slice(&[2, 6]);
    }

    let grouped = runs.forward((&grouped, false), "grouped heads");
    let plain = runs.forward((&plain, false), "repeated heads");
    assert_eq!(differing(&grouped.output, &plain.output), 0);
    assert_eq!(differing(&grouped.statistics, &plain.statistics), 0);
}
