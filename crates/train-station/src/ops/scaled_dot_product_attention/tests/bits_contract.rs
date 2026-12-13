//! Contract tests of exclusion, empty rows and signed zeros.
//!
//! A pair a mask excludes takes no part in its row: whatever its key, its value, its
//! query or its output gradient hold, no published bit that the pair cannot reach changes.
//! Each call here runs under every forward kernel and adjoint pass width, serially and in
//! teams, and is compared bit for bit with the scalar references, so two calls with equal
//! references are equal under every one of them.

use crate::ops::scaled_dot_product_attention::tests::bits_adjoint::{
    Forced as Passes, Seeded, forced as passes,
};
use crate::ops::scaled_dot_product_attention::tests::bits_cases::{
    Case, MaskShape, Masking, Shape,
};
use crate::ops::scaled_dot_product_attention::tests::bits_forward::{
    Forced, assert_bits, forced, run,
};
use crate::ops::scaled_dot_product_attention::tests::bits_operands::{
    Mix, Operand, Storage, Stream, differing,
};
use crate::ops::scaled_dot_product_attention::tests::bits_reference::Solved;

/// What an excluded element may hold: nothing of it may be read.
const POISON: [f32; 5] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.0e38, -3.0e38];

/// Every forward kernel and adjoint pass width, each under its serial schedule and teams.
pub(in super::super) struct Runs {
    forward: Vec<Forced>,
    passes: Vec<Passes>,
}

/// The references' results of one call, which every run reproduced bit for bit.
pub(in super::super) struct Outcome {
    pub(in super::super) output: Vec<f32>,
    pub(in super::super) statistics: Vec<f32>,
    /// The query, key, value and float-mask gradients.
    pub(in super::super) gradients: Vec<Option<Vec<f32>>>,
}

impl Runs {
    pub(in super::super) fn new() -> Self {
        Self {
            forward: forced(),
            passes: passes(),
        }
    }

    /// The reference output and statistics, after every forward kernel and schedule with
    /// a job for each worker gave their bits. `serial` skips the teams.
    pub(in super::super) fn forward(&self, call: (&Case, bool), label: &str) -> Solved {
        let (case, serial) = call;
        let want = case.solve();
        let jobs = case.batches() * case.extents().0.div_ceil(16);
        for forced in &self.forward {
            if forced.team <= jobs && !(serial && forced.team > 1) {
                assert_bits(&run(case, &forced.runtime), &want, &|| {
                    format!("{label} under {}", forced.label)
                });
            }
        }

        want
    }

    /// The references' results for the call and the output gradient `seed`, after every
    /// kernel, pass width and schedule gave their bits.
    pub(in super::super) fn check(&self, call: (&Case, &[f32]), label: &str) -> Outcome {
        self.demands((call.0, call.1, label), &[])
    }

    /// As [`Runs::check`] for the call, its output gradient and its label, and each of the
    /// narrower `demands` under every pass width and schedule as well.
    pub(in super::super) fn demands(
        &self,
        call: (&Case, &[f32], &str),
        demands: &[&[usize]],
    ) -> Outcome {
        let (case, seed, label) = call;
        let solved = self.forward((case, false), label);
        let (queries, _, _, values) = case.extents();
        let seeded = Seeded {
            case,
            statistics: solved.statistics.clone(),
            seed: Operand {
                shape: [&case.prefix[..], &[queries, values]].concat(),
                values: seed.to_vec(),
                storage: Storage::Dense,
            },
        };

        let gradients = seeded.solve();
        let every: Vec<usize> = (0..4)
            .filter(|&ordinal| gradients[ordinal].is_some())
            .collect();
        for forced in &self.passes {
            for ordinals in [&every[..]].into_iter().chain(demands.iter().copied()) {
                if !seeded.admits(forced.team, ordinals) {
                    continue;
                }
                let got = seeded.run(&forced.runtime, ordinals);
                for (gradient, &ordinal) in got.iter().zip(ordinals) {
                    let wrong = differing(gradient, gradients[ordinal].as_ref().unwrap());
                    assert_eq!(
                        wrong, 0,
                        "{label}: gradient {ordinal} of {ordinals:?} under {}",
                        forced.label
                    );
                }
            }
        }
        Outcome {
            output: solved.output,
            statistics: solved.statistics,
            gradients,
        }
    }
}

/// Plain output-gradient elements for the call.
pub(in super::super) fn seed(case: &Case) -> Vec<f32> {
    let (queries, _, _, values) = case.extents();
    Mix::Plain.fill(case.batches() * queries * values, &mut Stream::new(613))
}

/// Overwrites row `at.1` of matrix `at.0` of the operand with poison, or with zeros.
pub(in super::super) fn overwrite(operand: &mut Operand, at: (usize, usize), poison: bool) {
    let (rows, columns) = operand.matrix_shape();
    let start = (at.0 * rows + at.1) * columns;
    for (index, element) in operand.values[start..start + columns]
        .iter_mut()
        .enumerate()
    {
        *element = if poison {
            POISON[(at.1 + index) % POISON.len()]
        } else {
            0.0
        };
    }
}

/// Whether two results have the same bits everywhere.
fn same(left: &Outcome, right: &Outcome) -> bool {
    let gradients = left.gradients.iter().zip(&right.gradients);
    differing(&left.output, &right.output) == 0
        && differing(&left.statistics, &right.statistics) == 0
        && gradients.into_iter().all(|pair| match pair {
            (Some(left), Some(right)) => differing(left, right) == 0,
            (None, None) => true,
            _ => false,
        })
}

fn positive_zeros(values: &[f32]) -> bool {
    values.iter().all(|value| value.to_bits() == 0)
}

/// Two matrices of each operand, so a padding mask has a sequence axis.
fn batched(extents: (usize, usize, usize, usize)) -> Shape {
    Shape {
        extents,
        prefixes: [&[2]; 3],
        storages: [Storage::Dense; 3],
    }
}

/// Closes mask elements: every element whose `(row, key)` inside the mask's own last two
/// axes satisfies `closes`.
fn close(case: &mut Case, closes: impl Fn(usize, usize) -> bool) {
    let (_, mask) = case.mask.as_mut().expect("the call has a mask");
    let keys = *mask.shape.last().unwrap();
    let rows = if mask.shape.len() > 1 {
        mask.shape[mask.shape.len() - 2]
    } else {
        1
    };
    for (index, element) in mask.values.iter_mut().enumerate() {
        if closes(index / keys % rows, index % keys) {
            *element = f32::NEG_INFINITY;
        }
    }
}

/// The `(batch matrix, key)` pairs no query row of the matrix reads.
fn unread_keys(case: &Case) -> Vec<(usize, usize)> {
    let masks = case.masks();
    let (queries, keys, ..) = case.extents();
    let mut unread = Vec::new();
    for batch in 0..case.batches() {
        let problem = case.problem(&masks, batch);
        for key in 0..keys {
            if (0..queries).all(|query| !problem.participates((query, key))) {
                unread.push((batch, key));
            }
        }
    }

    unread
}

const EXCLUSIONS: [Masking; 8] = [
    Masking::Causal,
    Masking::Bool(MaskShape::Full),
    Masking::Float(MaskShape::Full),
    Masking::Bool(MaskShape::Padding),
    Masking::Float(MaskShape::Padding),
    Masking::CausalBool(MaskShape::Full),
    Masking::CausalFloat(MaskShape::Full),
    Masking::CausalBool(MaskShape::Padding),
];

#[test]
fn keys_and_values_no_row_reads_change_no_published_bit() {
    let runs = Runs::new();

    for extents in [(20, 40, 8, 12), (18, 1100, 4, 5)] {
        for masking in EXCLUSIONS {
            let label = format!("{extents:?} {masking:?}");
            let mut case = Case::new(batched(extents), (masking, Mix::Plain, 101));
            if let Some((_, mask)) = case.mask.as_mut() {
                // One key stays open to every row, so no sequence is closed entirely.
                for element in mask.values.iter_mut().skip(2).step_by(extents.1) {
                    *element = 0.0;
                }
                // A few keys on both sides of a group and of a leaf are closed to every row.
                close(&mut case, |_, key| {
                    [1, 5, 17, 31, 1023, 1024].contains(&key) || key + 1 == extents.1
                });
            }

            let unread = unread_keys(&case);
            assert!(unread.len() >= 4, "{label}: some keys are unread");
            assert!(unread.len() < 2 * extents.1, "{label}: some keys are read");

            let seed = seed(&case);
            let results = [true, false].map(|poison| {
                for &at in &unread {
                    overwrite(&mut case.key, at, poison);
                    overwrite(&mut case.value, at, poison);
                }
                runs.check((&case, &seed), &format!("{label} poison {poison}"))
            });
            assert!(same(&results[0], &results[1]), "{label}");

            // An unread key takes nothing from any row.
            let (_, keys, depth, values) = extents;
            for &(batch, key) in &unread {
                let row = batch * keys + key;
                let gradients = &results[0].gradients;
                let key_row = &gradients[1].as_ref().unwrap()[row * depth..(row + 1) * depth];
                let value_row = &gradients[2].as_ref().unwrap()[row * values..(row + 1) * values];
                assert!(
                    positive_zeros(key_row) && positive_zeros(value_row),
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn queries_and_output_gradients_of_rows_without_a_key_change_no_published_bit() {
    let runs = Runs::new();
    let extents = (20, 40, 8, 12);
    let closed = [0, 7, 16, 19];

    for masking in [
        Masking::Bool(MaskShape::Full),
        Masking::Float(MaskShape::Full),
        Masking::CausalBool(MaskShape::Full),
        Masking::CausalFloat(MaskShape::Full),
    ] {
        let label = format!("{masking:?}");
        let mut case = Case::new(batched(extents), (masking, Mix::Plain, 103));
        close(&mut case, |row, _| closed.contains(&row));
        let (queries, keys, depth, values) = extents;
        let mut seed = Operand {
            shape: vec![2, queries, values],
            values: seed(&case),
            storage: Storage::Dense,
        };

        let results = [true, false].map(|poison| {
            for batch in 0..2 {
                for row in closed {
                    overwrite(&mut case.query, (batch, row), poison);
                    overwrite(&mut seed, (batch, row), poison);
                }
            }
            runs.check((&case, &seed.values), &format!("{label} poison {poison}"))
        });
        assert!(same(&results[0], &results[1]), "{label}");

        // A row without a key is the empty sum, forward and backward, beside ordinary
        // rows of its group.
        let result = &results[0];
        for batch in 0..2 {
            for row in closed {
                let at = batch * queries + row;
                assert!(positive_zeros(
                    &result.output[at * values..(at + 1) * values]
                ));
                assert_eq!(result.statistics[2 * at], f32::NEG_INFINITY, "{label}");
                assert_eq!(result.statistics[2 * at + 1].to_bits(), 0, "{label}");
                let query = result.gradients[0].as_ref().unwrap();
                assert!(
                    positive_zeros(&query[at * depth..(at + 1) * depth]),
                    "{label}"
                );
                if let Some(mask) = &result.gradients[3] {
                    assert!(
                        positive_zeros(&mask[row * keys..(row + 1) * keys]),
                        "{label}"
                    );
                }
            }
        }
        let numbers = result.output.iter().filter(|value| **value != 0.0).count();
        assert!(
            numbers > result.output.len() / 4,
            "{label}: other rows are ordinary"
        );
    }
}

#[test]
fn a_sequence_with_every_key_padded_is_the_empty_sum_whatever_it_holds() {
    let runs = Runs::new();
    let extents = (20, 40, 8, 12);
    let (queries, keys, depth, values) = extents;

    for masking in [
        Masking::Bool(MaskShape::Padding),
        Masking::Float(MaskShape::Padding),
        Masking::CausalBool(MaskShape::Padding),
    ] {
        let label = format!("{masking:?}");
        let mut case = Case::new(batched(extents), (masking, Mix::Plain, 107));
        {
            // The padding mask is `[2, 1, S]`: its first sequence closes every key, and
            // its second keeps every third.
            let (_, mask) = case.mask.as_mut().unwrap();
            mask.values[..keys].fill(f32::NEG_INFINITY);
            for element in mask.values[keys..].iter_mut().step_by(3) {
                *element = 0.0;
            }
        }
        let mut seed = Operand {
            shape: vec![2, queries, values],
            values: seed(&case),
            storage: Storage::Dense,
        };

        let results = [true, false].map(|poison| {
            for row in 0..queries {
                overwrite(&mut case.query, (0, row), poison);
                overwrite(&mut seed, (0, row), poison);
            }
            for key in 0..keys {
                overwrite(&mut case.key, (0, key), poison);
                overwrite(&mut case.value, (0, key), poison);
            }
            runs.check((&case, &seed.values), &format!("{label} poison {poison}"))
        });
        assert!(same(&results[0], &results[1]), "{label}");

        let result = &results[0];
        assert!(
            positive_zeros(&result.output[..queries * values]),
            "{label}"
        );
        for (ordinal, width) in [(0, queries * depth), (1, keys * depth), (2, keys * values)] {
            let gradient = result.gradients[ordinal].as_ref().unwrap();
            assert!(
                positive_zeros(&gradient[..width]),
                "{label}: gradient {ordinal}"
            );
            assert!(
                !positive_zeros(&gradient[width..]),
                "{label}: gradient {ordinal}"
            );
        }
    }
}

#[test]
fn a_row_whose_scores_are_all_negative_infinity_is_the_empty_sum() {
    let runs = Runs::new();
    let (queries, keys, depth, values) = (20, 40, 4, 6);
    let empty = [1, 2, 18];

    let mut case = Case::new(
        Shape::plain((queries, keys, depth, values)),
        (Masking::Open, Mix::Plain, 109),
    );
    // Every key's first element is hugely negative: against a huge query element the
    // score overflows to `-inf` at every key, and against a tiny one it stays a number.
    for key in 0..keys {
        case.key.values[key * depth] = -3.0e38;
    }
    for row in 0..queries {
        case.query.values[row * depth] = if empty.contains(&row) {
            3.0e38
        } else {
            1.0e-30
        };
    }
    // One value is a NaN: a row with weights reads it, a row without any does not.
    case.value.values[7 * values + 3] = f32::NAN;

    let result = runs.check((&case, &seed(&case)), "overflowed rows");
    for row in 0..queries {
        let output = &result.output[row * values..(row + 1) * values];
        let query = &result.gradients[0].as_ref().unwrap()[row * depth..(row + 1) * depth];
        if empty.contains(&row) {
            assert!(positive_zeros(output) && positive_zeros(query), "row {row}");
            assert_eq!(result.statistics[2 * row], f32::NEG_INFINITY);
            assert_eq!(result.statistics[2 * row + 1].to_bits(), 0);
        } else {
            let unordered: Vec<bool> = output.iter().map(|value| value.is_nan()).collect();
            let want: Vec<bool> = (0..values).map(|column| column == 3).collect();
            assert_eq!(unordered, want, "row {row}");
        }
    }
}

#[test]
fn no_output_or_gradient_is_published_as_a_negative_zero() {
    let runs = Runs::new();

    // Three queries against six keys, wide enough for whole vectors: the first key has
    // all the weight worth a bit and a zero value, and the others' values and the output
    // gradients are the smallest negative numbers, so every product that reaches a chain
    // rounds to `-0.0`.
    let (queries, keys, depth, values) = (3, 6, 8, 16);
    let mut case = Case::new(
        Shape::plain((queries, keys, depth, values)),
        (Masking::Open, Mix::Plain, 113),
    );
    case.scale = Some(1.0);
    case.query.values.fill(0.0);
    case.key.values.fill(0.0);
    for query in 0..queries {
        case.query.values[query * depth] = 1.0;
    }
    for key in 1..keys {
        case.key.values[key * depth] = -2.0;
    }
    case.value.values[..values].fill(0.0);
    case.value.values[values..].fill(-1.0e-45);
    let mut chain = 0.0f32;
    for value in [0.0, -1.0e-45, -1.0e-45] {
        chain = (-2.0f32).exp().min(1.0).mul_add(value, chain);
    }
    assert!(
        chain == 0.0 && chain.is_sign_negative(),
        "the raw chain is -0.0"
    );

    let seed = vec![-1.0e-45; queries * values];
    let result = runs.check((&case, &seed), "underflowing chains");
    assert!(positive_zeros(&result.output));
    assert!(positive_zeros(
        &result.gradients[2].as_ref().unwrap()[values..]
    ));

    // A zero query gradient under a negative scale: `+0.0 · -1` before it is published.
    case.scale = Some(-1.0);
    let result = runs.check((&case, &vec![0.0; queries * values]), "a negative scale");
    assert!(positive_zeros(result.gradients[0].as_ref().unwrap()));

    // Tiny operands of both signs under every masking: products underflow to both zeros.
    let negative = |values: &[f32]| values.iter().any(|value| value.to_bits() == 1 << 31);
    let mut zeros = 0usize;
    for masking in crate::ops::scaled_dot_product_attention::tests::bits_forward::MASKINGS {
        for extents in [(17, 33, 3, 8), (9, 70, 8, 5)] {
            let case = Case::new(Shape::plain(extents), (masking, Mix::Zeros, 127));
            let seed = Mix::Zeros.fill(extents.0 * extents.3, &mut Stream::new(131));
            let result = runs.check((&case, &seed), &format!("{extents:?} {masking:?}"));

            assert!(!negative(&result.output));
            for gradient in result.gradients.iter().flatten() {
                assert!(!negative(gradient));
                zeros += gradient.iter().filter(|value| value.to_bits() == 0).count();
            }
        }
    }
    assert!(zeros > 100, "the gradients hold zeros");
}
