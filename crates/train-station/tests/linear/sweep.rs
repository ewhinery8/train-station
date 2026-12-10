//! `linear` across the shapes that choose its product, F32 and F64, at every kernel and
//! worker count: one input row (the matrix-vector tree of the weight), a few rows across
//! the weight where it lies, fewer rows than features (the transposed product and its
//! copy), rows against a packed weight with the bias added by the tile, and the per-tile
//! drivers below the pack floor. Each class is entered on both sides of its bounds and
//! with every band, tile, strip and copy tail.

use train_station::{CpuFeatures, Element, Tensor};

use super::contraction_support::{TreeFloat, contraction_tree};
use super::{Form, SPECIAL, runtimes};

/// An element the sweep runs.
trait Float: TreeFloat + Element + std::fmt::Debug {
    fn of(value: f32) -> Self;
    /// Bit equality, except that two NaNs agree: a propagated payload is not specified.
    fn same(self, other: Self) -> bool;
    /// `self * right` rounded, then added to `sum`: the chain of a host without FMA.
    fn unfused(self, right: Self, sum: Self) -> Self;
}

impl Float for f32 {
    fn of(value: f32) -> f32 {
        value
    }

    fn same(self, other: f32) -> bool {
        self.to_bits() == other.to_bits() || (self.is_nan() && other.is_nan())
    }

    fn unfused(self, right: f32, sum: f32) -> f32 {
        sum + self * right
    }
}

impl Float for f64 {
    fn of(value: f32) -> f64 {
        // Full F64 mantissas, so a rounding at F32 width would show.
        f64::from(value) * (1.0 + f64::from(value) * 2.0f64.powi(-40))
    }

    fn same(self, other: f64) -> bool {
        self.to_bits() == other.to_bits() || (self.is_nan() && other.is_nan())
    }

    fn unfused(self, right: f64, sum: f64) -> f64 {
        sum + self * right
    }
}

/// Forms of every product class: `(input shape, weight shape, bias)`.
const SWEEP: [Form; 67] = [
    // One input row of rank one to four: the tree over K around its lane rows and blocks.
    (&[7], &[9, 7], Some(false)),
    (&[1, 1], &[100, 1], Some(false)),
    (&[1, 8], &[2, 8], None),
    (&[1, 1, 9], &[7, 9], Some(true)),
    (&[1, 1, 1, 63], &[8, 63], Some(false)),
    (&[1, 64], &[16, 64], Some(false)),
    (&[1, 65], &[17, 65], None),
    (&[1, 257], &[33, 257], Some(true)),
    // A team shares the features of one row, and the terms of fewer features than workers.
    (&[1, 1025], &[100, 1025], Some(false)),
    (&[1, 1, 40961], &[3, 40961], Some(false)),
    (&[40961], &[2, 40961], Some(true)),
    // A few rows run across the weight at any size: bands of one, two and three vectors
    // of features with every tail, and squares that end early in K.
    (&[4, 1], &[25, 1], Some(false)),
    (&[2, 16], &[24, 16], Some(true)),
    (&[3, 17], &[47, 17], None),
    (&[4, 33], &[49, 33], Some(false)),
    (&[8, 9], &[2, 9], Some(false)),
    (&[2, 9], &[7, 9], Some(false)),
    (&[3, 63], &[9, 63], None),
    (&[5, 64], &[17, 64], Some(true)),
    (&[6, 65], &[33, 65], Some(false)),
    (&[7, 8], &[100, 8], Some(false)),
    (&[8, 7], &[16, 7], None),
    // More rows below the pack floor: the per-tile drivers.
    (&[15, 9], &[8, 9], Some(false)),
    (&[16, 1], &[9, 1], Some(false)),
    (&[17, 7], &[2, 7], Some(true)),
    (&[33, 8], &[7, 8], Some(false)),
    (&[64, 9], &[1, 9], Some(false)),
    (&[2, 1023], &[128, 1023], Some(false)),
    (&[520, 63], &[8, 63], Some(false)),
    // Fewer rows than features from the pack floor on: across the weight up to its row
    // bound, then the transposed product. Rows of one masked vector, of two, and past a
    // panel; features that end a six-row strip and a square of the copy early.
    (&[2, 1025], &[128, 1025], Some(false)),
    (&[3, 1025], &[100, 1025], Some(true)),
    (&[5, 257], &[205, 257], None),
    (&[6, 257], &[171, 257], Some(false)),
    (&[7, 1025], &[37, 1025], Some(false)),
    (&[8, 1025], &[33, 1025], Some(true)),
    (&[9, 257], &[114, 257], Some(false)),
    (&[15, 65], &[270, 65], None),
    (&[16, 1025], &[17, 1025], Some(false)),
    (&[17, 63], &[246, 63], Some(false)),
    (&[33, 64], &[125, 64], Some(true)),
    (&[64, 65], &[100, 65], Some(false)),
    (&[100, 9], &[300, 9], Some(false)),
    (&[300, 1], &[900, 1], Some(false)),
    // Leading axes of rank three and four that fold into those rows.
    (&[1, 2, 1025], &[128, 1025], Some(false)),
    (&[3, 1, 1025], &[100, 1025], None),
    (&[2, 1, 4, 257], &[131, 257], Some(true)),
    (&[1, 3, 3, 257], &[114, 257], Some(false)),
    // A team's shares of the transposed product and of its copy, and of a few rows.
    (&[66, 33], &[1001, 33], Some(false)),
    (&[4, 520], &[1030, 520], Some(true)),
    // As many rows as features and more, from the pack floor on: the weight is packed
    // and the tile adds the bias. Features of one masked vector, of two and past a panel.
    (&[17, 1025], &[16, 1025], Some(false)),
    (&[16, 1025], &[16, 1025], Some(true)),
    (&[33, 1025], &[9, 1025], Some(false)),
    (&[40, 1025], &[7, 1025], None),
    (&[64, 257], &[17, 257], Some(true)),
    (&[64, 257], &[33, 257], Some(false)),
    (&[300, 1025], &[2, 1025], Some(false)),
    (&[521, 63], &[8, 63], Some(false)),
    (&[4200, 8], &[8, 8], Some(true)),
    (&[2100, 7], &[18, 7], Some(false)),
    (&[1300, 9], &[100, 9], Some(false)),
    (&[700, 1], &[400, 1], Some(false)),
    // Leading axes that fold into those rows, and enough of them for a team.
    (&[3, 11, 1025], &[9, 1025], Some(false)),
    (&[2, 5, 4, 257], &[33, 257], Some(true)),
    (&[1, 64, 1, 257], &[17, 257], None),
    (&[2600, 33], &[31, 33], Some(false)),
    (&[40, 13, 64], &[65, 64], Some(true)),
    (&[1040, 16], &[64, 16], None),
];

/// Deterministic values of `count` elements with full mantissas; every `sparse`-th one,
/// when `sparse` is not zero, is the next of `specials`.
fn values<T: Float>(count: usize, seed: u32, (sparse, specials): (usize, &[u32])) -> Vec<T> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..count)
        .map(|index| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if sparse != 0 && index % sparse == sparse / 2 {
                T::of(f32::from_bits(specials[(index / sparse) % specials.len()]))
            } else {
                T::of(((state >> 8) as f32 / (1 << 23) as f32) * 4.0 - 2.0)
            }
        })
        .collect()
}

/// The outputs of one form from the definition: the ascending-K chain of each row and
/// feature, or the tree when the call holds one row or one feature, then the bias add.
fn expected<T: Float>(form: &Form, operands: (&[T], &[T], &[T])) -> Vec<T> {
    let &(input_shape, weight_shape, bias_form) = form;
    let (input, weight, bias) = operands;
    let k = *input_shape.last().unwrap();
    let n = if weight_shape.len() == 1 {
        1
    } else {
        weight_shape[0]
    };
    let rows: usize = input_shape[..input_shape.len() - 1].iter().product();
    let fused = CpuFeatures::detect().fma();
    let mut outputs = Vec::with_capacity(rows * n);

    for row in 0..rows {
        for column in 0..n {
            let terms: Vec<(T, T)> = (0..k)
                .map(|term| (input[row * k + term], weight[column * k + term]))
                .collect();
            let sum = if (rows == 1 || n == 1) && k != 0 {
                contraction_tree(&terms)
            } else {
                terms.iter().fold(T::ZERO, |sum, &(left, right)| {
                    if fused {
                        left.fused(right, sum)
                    } else {
                        left.unfused(right, sum)
                    }
                })
            };

            outputs.push(match bias_form {
                None => sum,
                Some(true) => sum + bias[0],
                Some(false) => sum + bias[column],
            });
        }
    }

    outputs
}

/// Runs every form of the sweep on the entered runtime and compares each output with the
/// definition. Every `sparse`-th input element, and sparser weight and denser bias
/// elements, are `specials`.
fn sweep<T: Float>(sparse: usize, specials: &[u32]) {
    for (index, form) in SWEEP.iter().enumerate() {
        let &(input_shape, weight_shape, bias_form) = form;
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let seed = index as u32 * 3 + sparse as u32;
        let input = values::<T>(count(input_shape), seed, (sparse, specials));
        let weight = values::<T>(count(weight_shape), seed + 1, (sparse * 3 / 2, specials));
        let bias = values::<T>(weight_shape[0].max(1), seed + 2, (sparse / 4, specials));
        let bias_tensor = bias_form.map(|scalar| {
            if scalar {
                Tensor::from_iter(bias[..1].iter().copied(), &[]).unwrap()
            } else {
                Tensor::from_iter(bias[..weight_shape[0]].iter().copied(), &[weight_shape[0]])
                    .unwrap()
            }
        });

        let output = Tensor::from_iter(input.iter().copied(), input_shape)
            .unwrap()
            .linear(
                &Tensor::from_iter(weight.iter().copied(), weight_shape).unwrap(),
                bias_tensor.as_ref(),
            )
            .unwrap()
            .to_vec::<T>()
            .unwrap();
        let want = expected(form, (&input, &weight, &bias));

        assert_eq!(output.len(), want.len(), "form {index}");
        for (element, (&got, &want)) in output.iter().zip(&want).enumerate() {
            assert!(
                got.same(want),
                "form {index} {form:?} element {element}: got {got:?}, expected {want:?}"
            );
        }
    }
}

#[test]
fn every_product_class_and_tail_matches_the_definition_in_f32() {
    for runtime in runtimes() {
        runtime.enter(|| sweep::<f32>(0, &[]));
    }
}

#[test]
fn every_product_class_and_tail_matches_the_definition_in_f64() {
    for runtime in runtimes() {
        runtime.enter(|| sweep::<f64>(0, &[]));
    }
}

/// NaNs and infinities among the operands and the bias reach every class's kernel, and
/// so do signed zeros, subnormals and the largest finite value alone, which leave most
/// outputs finite; every output is the definition's.
#[test]
fn special_values_pass_through_every_product_class() {
    for runtime in runtimes() {
        runtime.enter(|| {
            sweep::<f32>(97, &SPECIAL);
            sweep::<f64>(89, &SPECIAL);
            sweep::<f32>(61, &SPECIAL[4..]);
            sweep::<f64>(53, &SPECIAL[4..]);
        });
    }
}
