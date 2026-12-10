//! Shapes, refusals and the definition over every projection form, mask kind and dtype.

pub(super) mod cache_tests;
pub(super) mod contract;
pub(super) mod gradient;
pub(super) mod support;

use super::{InProjection, MultiHeadAttention, Projection};
use crate::ops::multi_head_attention::tests::support::{
    Weights, assert_close, bits, boolean, definition, floats, host, indices, tensor, values,
};
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

const BATCH: usize = 2;
const HEADS: usize = 2;
const ROWS: usize = 5;
const KEYS: usize = 7;

/// How far a dtype's result may sit from the `f64` definition.
fn tolerance(double: bool) -> f64 {
    if double { 1e-12 } else { 5e-5 }
}

/// One combination of masks. No row loses every key: key zero always takes part.
#[derive(Clone, Copy)]
struct Masks {
    /// 0 none. Boolean over 1 `[L, S]`, 2 `[B, 1, L, S]`, 3 `[B, H, L, S]`. Float over
    /// `[L, S]`: 4 finite, 5 with negative infinities.
    kind: usize,
    key: bool,
    causal: bool,
}

impl Masks {
    fn kept(self, pair: [usize; 4]) -> bool {
        let [batch, head, row, key] = pair;
        let (batch, head) = match self.kind {
            1 => (0, 0),
            2 => (batch, 0),
            _ => (batch, head),
        };
        key == 0 || (batch + head * 5 + row * 7 + key * 3) % 4 != 0
    }

    fn added(self, pair: [usize; 4]) -> f64 {
        let [_, _, row, key] = pair;
        if self.kind == 5 && key != 0 && (row + 2 * key) % 5 == 4 {
            f64::NEG_INFINITY
        } else {
            values(ROWS * KEYS, 9)[row * KEYS + key]
        }
    }

    /// What the masks add to a pair's score, or nothing when they exclude it.
    fn term(self, pair: [usize; 4]) -> Option<f64> {
        let [batch, _, row, key] = pair;
        let excluded = (self.key && !real(batch, key))
            || (self.causal && key > row)
            || ((1..=3).contains(&self.kind) && !self.kept(pair));
        let added = if self.kind >= 4 {
            self.added(pair)
        } else {
            0.0
        };
        (!excluded && added != f64::NEG_INFINITY).then_some(added)
    }

    /// The attention mask operand.
    fn mask(self, double: bool) -> Option<Tensor> {
        let shape: &[usize] = match self.kind {
            0 => return None,
            2 => &[BATCH, 1, ROWS, KEYS],
            3 => &[BATCH, HEADS, ROWS, KEYS],
            _ => &[ROWS, KEYS],
        };
        if self.kind >= 4 {
            let data: Vec<f64> = indices(shape)
                .iter()
                .map(|index| self.added([0, 0, index[0], index[1]]))
                .collect();
            return Some(host(&data, shape, double));
        }

        Some(boolean(shape, |index| {
            let mut pair = [0; 4];
            pair[4 - index.len()..].copy_from_slice(index);
            self.kept(pair)
        }))
    }
}

/// The last two keys of the second sequence are padding.
fn real(batch: usize, key: usize) -> bool {
    key + 2 * batch < KEYS
}

#[test]
fn every_projection_form_follows_the_definition() {
    for double in [false, true] {
        let open = |_: [usize; 4]| Some(0.0);
        let input = tensor(&[BATCH, ROWS, 8], 1, double);
        let memory = tensor(&[BATCH, KEYS, 8], 2, double);
        let other = tensor(&[BATCH, KEYS, 8], 3, double);

        let packed = Weights::packed(8, HEADS, double);
        let layer = packed.layer();
        let cases = [
            (layer.self_attention(&input), [&input, &input, &input]),
            (
                layer.cross_attention(&input, &memory),
                [&input, &memory, &memory],
            ),
            (
                layer.forward(&input, (&memory, &other)),
                [&input, &memory, &other],
            ),
        ];
        for (output, operands) in cases {
            let output = output.unwrap();
            assert_eq!(output.shape(), [BATCH, ROWS, 8]);
            let want = definition(&packed, operands, &open);
            assert_close(&floats(&output), &want, tolerance(double));
        }

        let narrow = tensor(&[BATCH, KEYS, 6], 4, double);
        let wide = tensor(&[BATCH, KEYS, 10], 5, double);
        for heads in [(2, 2), (4, 4), (4, 2), (4, 1), (8, 1)] {
            let separate = Weights::separate([8, 6, 10], heads, double);
            let output = separate.layer().forward(&input, (&narrow, &wide)).unwrap();
            assert_eq!(output.shape(), [BATCH, ROWS, 8]);
            let want = definition(&separate, [&input, &narrow, &wide], &open);
            assert_close(&floats(&output), &want, tolerance(double));
        }
    }
}

#[test]
fn every_mask_kind_and_combination_follows_the_definition() {
    for double in [false, true] {
        let weights = Weights::packed(8, HEADS, double);
        let input = tensor(&[BATCH, ROWS, 8], 1, double);
        let memory = tensor(&[BATCH, KEYS, 8], 2, double);
        let keys = boolean(&[BATCH, KEYS], |index| real(index[0], index[1]));

        for combination in 0..24 {
            let masks = Masks {
                kind: combination / 4,
                key: combination % 2 == 1,
                causal: combination / 2 % 2 == 1,
            };
            let mask = masks.mask(double);
            let layer = weights
                .layer()
                .with_mask(mask.as_ref())
                .with_key_mask(masks.key.then_some(&keys))
                .with_causal(masks.causal);
            let output = layer.cross_attention(&input, &memory).unwrap();
            let want = definition(&weights, [&input, &memory, &memory], &|pair| {
                masks.term(pair)
            });
            assert_close(&floats(&output), &want, tolerance(double));
        }
    }
}

#[test]
fn self_attention_masks_follow_the_definition() {
    for double in [false, true] {
        let weights = Weights::separate([8, 8, 8], (4, 2), double);
        let input = tensor(&[BATCH, KEYS, 8], 1, double);
        let keys = boolean(&[BATCH, KEYS], |index| real(index[0], index[1]));
        let layer = weights.layer().with_key_mask(Some(&keys)).with_causal(true);
        let output = layer.self_attention(&input).unwrap();
        let want = definition(&weights, [&input, &input, &input], &|pair| {
            (real(pair[0], pair[3]) && pair[3] <= pair[2]).then_some(0.0)
        });
        assert_close(&floats(&output), &want, tolerance(double));
    }
}

#[test]
fn shared_operands_keep_the_bits_of_separate_products() {
    let packed = Weights::packed(8, HEADS, false);
    let input = tensor(&[BATCH, ROWS, 8], 1, false);
    let copies = [
        tensor(&[BATCH, ROWS, 8], 1, false),
        tensor(&[BATCH, ROWS, 8], 1, false),
    ];
    let layer = packed.layer();
    let once = bits(&layer.self_attention(&input).unwrap());
    let twice = layer.forward(&input, (&copies[0], &copies[0])).unwrap();
    let thrice = layer.forward(&input, (&copies[0], &copies[1])).unwrap();
    assert_eq!(once, bits(&twice));
    assert_eq!(once, bits(&thrice));

    let run = |leaf: usize, part: i64| packed.leaves[leaf].narrow(0, part * 8, 8).unwrap();
    let runs: Vec<(Tensor, Tensor)> = (0..3).map(|part| (run(0, part), run(1, part))).collect();
    let pair = |part: usize| Projection::new(&runs[part].0, Some(&runs[part].1));
    let separate = MultiHeadAttention::new(
        HEADS,
        InProjection::Separate {
            query: pair(0),
            key: pair(1),
            value: pair(2),
        },
        layer.output(),
    );
    assert_eq!(once, bits(&separate.self_attention(&input).unwrap()));
}

/// Key/value heads shared by a run of query heads give the bits of the same heads
/// repeated: the projections of the repeated heads are the shared rows again.
#[test]
fn grouped_heads_give_the_bits_of_repeated_heads() {
    let input = tensor(&[BATCH, ROWS, 8], 1, false);
    let memory = tensor(&[BATCH, KEYS, 6], 2, false);
    for groups in [1usize, 2] {
        let grouped = Weights::separate([8, 6, 6], (4, groups), false);
        let shared = grouped.layer().cross_attention(&input, &memory).unwrap();

        // Head `h` of the repeated weight is head `h * groups / 4` of the grouped one.
        let repeated = |leaf: usize| {
            let parts: Vec<Tensor> = (0..4)
                .map(|head| {
                    let group = (head * groups / 4 * 2) as i64;
                    grouped.leaves[leaf].narrow(0, group, 2).unwrap()
                })
                .collect();
            let parts: Vec<&Tensor> = parts.iter().collect();
            Tensor::concatenate(&parts, 0).unwrap()
        };
        let wide: Vec<Tensor> = (2..6).map(repeated).collect();
        let layer = MultiHeadAttention::new(
            4,
            InProjection::Separate {
                query: Projection::new(&grouped.leaves[0], Some(&grouped.leaves[1])),
                key: Projection::new(&wide[0], Some(&wide[1])),
                value: Projection::new(&wide[2], Some(&wide[3])),
            },
            Projection::new(&grouped.leaves[6], Some(&grouped.leaves[7])),
        );
        let full = layer.cross_attention(&input, &memory).unwrap();
        assert_eq!(bits(&shared), bits(&full), "{groups} key/value heads");
    }
}

/// Packed self-attention is one input product, the kernel, one copy to merge the heads and
/// one output product; a shared memory adds one product for its keys and values.
#[test]
fn shared_operands_run_one_product_and_the_merge_is_the_only_copy() {
    let runtime = Runtime::builder()
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let packed = Weights::packed(8, HEADS, false);
        let input = tensor(&[BATCH, ROWS, 8], 1, false);
        let memory = tensor(&[BATCH, KEYS, 8], 2, false);
        let keys = boolean(&[BATCH, KEYS], |index| real(index[0], index[1]));
        let layer = packed.layer().with_causal(true);
        let counts = |call: &dyn Fn() -> Tensor| {
            let _guard = crate::no_grad();
            runtime.clear_selected_paths();
            call().eval().unwrap();
            let paths = runtime.selected_paths();
            let count = |prefix: &str| {
                let named = paths.iter().filter(|path| path.name.starts_with(prefix));
                named.count()
            };
            (
                [count("matmul"), count("attention"), count("copy")],
                paths.len(),
            )
        };

        let (kinds, total) = counts(&|| layer.self_attention(&input).unwrap());
        assert_eq!((kinds, total), ([2, 1, 1], 6), "self-attention");
        let padded = layer.with_causal(false).with_key_mask(Some(&keys));
        let (kinds, total) = counts(&|| padded.cross_attention(&input, &memory).unwrap());
        assert_eq!((kinds, total), ([3, 1, 1], 8), "cross-attention");
    });
}

#[test]
fn operands_weights_and_masks_that_do_not_fit_are_refused() {
    let packed = Weights::packed(8, HEADS, false);
    let input = tensor(&[BATCH, ROWS, 8], 1, false);
    let memory = tensor(&[BATCH, KEYS, 8], 2, false);
    let layer = packed.layer();
    let shape = |result: Result<Tensor, crate::TensorError>, label: &str| {
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Shape, "{label}");
    };

    shape(layer.self_attention(&tensor(&[8], 1, false)), "rank 1");
    let deep = tensor(&[1, BATCH, ROWS, 8], 1, false);
    shape(layer.self_attention(&deep), "rank 4");
    let flat = tensor(&[ROWS, 8], 1, false);
    shape(layer.cross_attention(&flat, &memory), "mixed ranks");
    shape(
        layer.self_attention(&tensor(&[BATCH, ROWS, 6], 1, false)),
        "width",
    );
    let other = tensor(&[3, KEYS, 8], 2, false);
    shape(layer.cross_attention(&input, &other), "batch");
    let longer = tensor(&[BATCH, KEYS + 1, 8], 3, false);
    shape(layer.forward(&input, (&memory, &longer)), "value length");
    shape(
        packed
            .layer()
            .with_key_value_heads(1)
            .self_attention(&input),
        "packed groups",
    );
    let three = MultiHeadAttention::new(3, layer.input(), layer.output());
    shape(three.self_attention(&input), "heads");
    let none = MultiHeadAttention::new(0, layer.input(), layer.output());
    shape(none.self_attention(&input), "no heads");

    let separate = Weights::separate([8, 8, 8], (4, 2), false);
    let uneven = separate.layer().with_key_value_heads(3);
    shape(uneven.self_attention(&input), "groups");
    let whole = separate.layer().with_key_value_heads(4);
    shape(whole.self_attention(&input), "key weight rows");

    let short = boolean(&[BATCH, KEYS - 1], |_| true);
    shape(
        layer
            .with_key_mask(Some(&short))
            .cross_attention(&input, &memory),
        "key mask length",
    );
    let cube = boolean(&[BATCH, 1, KEYS], |_| true);
    shape(
        layer
            .with_key_mask(Some(&cube))
            .cross_attention(&input, &memory),
        "key mask rank",
    );
    let float = tensor(&[BATCH, KEYS], 4, false);
    shape(
        layer
            .with_key_mask(Some(&float))
            .cross_attention(&input, &memory),
        "key mask dtype",
    );
    let mask = boolean(&[ROWS + 1, KEYS], |_| true);
    let refused = layer
        .with_mask(Some(&mask))
        .cross_attention(&input, &memory);
    assert!(refused.is_err(), "attention mask rows");
}

/// One shape class: batch (zero is unbatched), queries, keys, width, and the query and
/// key/value head counts.
type Class = ([usize; 4], (usize, usize));

/// The definition over the shape classes an entry accepts: unbatched, one and several
/// sequences, one query or one key, lengths around the kernel's row groups and key
/// leaves, head widths from one lane up, one head, and shared key/value heads.
#[test]
fn every_shape_class_follows_the_definition() {
    let classes: [Class; 12] = [
        ([0, 5, 7, 8], (2, 2)),
        ([0, 1, 1, 4], (1, 1)),
        ([1, 1, 9, 8], (2, 2)),
        ([3, 9, 1, 8], (4, 4)),
        ([1, 17, 33, 6], (6, 6)),
        ([2, 40, 70, 8], (2, 1)),
        ([2, 15, 15, 12], (4, 2)),
        ([4, 3, 5, 64], (1, 1)),
        ([2, 6, 4, 66], (2, 2)),
        ([1, 9, 1100, 8], (2, 2)),
        ([5, 2, 3, 16], (8, 2)),
        ([1, 12, 12, 256], (4, 4)),
    ];
    for (double, ([batch, rows, keys, width], heads)) in [false, true]
        .into_iter()
        .flat_map(|double| classes.map(|class| (double, class)))
    {
        let lead: &[usize] = if batch == 0 { &[] } else { &[batch] };
        let shape = |length: usize, width: usize| [lead, &[length, width]].concat();
        let input = tensor(&shape(rows, width), 1, double);
        let narrow = tensor(&shape(keys, 5), 2, double);
        let wide = tensor(&shape(keys, 9), 3, double);
        let weights = Weights::separate([width, 5, 9], heads, double);
        let output = weights.layer().forward(&input, (&narrow, &wide)).unwrap();
        assert_eq!(output.shape(), shape(rows, width));

        let lifted = |tensor: &Tensor| {
            if batch == 0 {
                tensor.unsqueeze(0).unwrap()
            } else {
                tensor.clone()
            }
        };
        let operands = [lifted(&input), lifted(&narrow), lifted(&wide)];
        let want = definition(&weights, operands.each_ref(), &|_| Some(0.0));
        assert_close(&floats(&output), &want, tolerance(double));
    }
}

/// Operands that are views: transposed from sequence-first storage, a window of a longer
/// sequence at an offset, and one sequence expanded over the batch.
#[test]
fn view_operands_follow_the_definition() {
    for double in [false, true] {
        let weights = Weights::packed(8, HEADS, double);
        let layer = weights.layer();
        let first = tensor(&[KEYS, BATCH, 8], 1, double)
            .transpose(0, 1)
            .unwrap();
        let long = tensor(&[BATCH, KEYS + 4, 8], 2, double);
        let window = long.narrow(1, 3, KEYS).unwrap();
        let one = tensor(&[1, KEYS, 8], 3, double);
        let spread = one.expand(&[BATCH, KEYS, 8]).unwrap();

        for (query, memory) in [(&first, &window), (&first, &spread), (&window, &first)] {
            let output = layer.cross_attention(query, memory).unwrap();
            let want = definition(&weights, [query, memory, memory], &|_| Some(0.0));
            assert_close(&floats(&output), &want, tolerance(double));
        }
        let output = layer.with_causal(true).self_attention(&window).unwrap();
        let want = definition(&weights, [&window; 3], &|pair| {
            (pair[3] <= pair[2]).then_some(0.0)
        });
        assert_close(&floats(&output), &want, tolerance(double));
    }
}
