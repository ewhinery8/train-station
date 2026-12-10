//! The masks as the kernel's exclusions, seen from the entry: forms of one exclusion set,
//! poison in excluded memory, causality, propagation, sequences without keys, and worker
//! counts. F32 only: the other dtypes take the composed path, whose masks are added.

use crate::Tensor;
use crate::ops::multi_head_attention::tests::support::{
    Weights, bits, boolean, floats, host, runtime, tensor, values,
};

const BATCH: usize = 2;
const LENGTH: usize = 6;
const WIDTH: usize = 8;

/// The bits of the output and of the gradient of `sum(output)` in every weight and operand,
/// in that order.
fn solved(weights: &Weights, operands: &[&Tensor], call: &dyn Fn() -> Tensor) -> Vec<Vec<u64>> {
    let leaves = || weights.leaves.iter().chain(operands.iter().copied());
    for leaf in leaves() {
        leaf.zero_grad().unwrap();
    }

    let output = call();
    output.sum().unwrap().backward().unwrap();
    let gradients = leaves().map(|leaf| leaf.grad().map_or_else(Vec::new, |found| bits(&found)));
    std::iter::once(bits(&output)).chain(gradients).collect()
}

fn leaf(shape: &[usize], seed: u64) -> Tensor {
    tensor(shape, seed, false).requires_grad(true).unwrap()
}

/// The first key and the last are padding in the second sequence.
fn real(batch: usize, key: usize) -> bool {
    batch == 0 || (key != 0 && key != LENGTH - 1)
}

fn rule(row: usize, key: usize) -> bool {
    (row + 2 * key) % 5 != 3
}

#[test]
fn forms_of_one_exclusion_set_give_the_same_bits() {
    let weights = Weights::packed(WIDTH, 2, false);
    let input = leaf(&[BATCH, LENGTH, WIDTH], 1);
    let keys = boolean(&[BATCH, LENGTH], |index| real(index[0], index[1]));
    let rows = boolean(&[LENGTH, LENGTH], |index| rule(index[0], index[1]));
    let takes = |index: &[usize]| {
        let (batch, row, key) = (index[0], index[index.len() - 2], index[index.len() - 1]);
        real(batch, key) && rule(row, key) && key <= row
    };
    let added = |shape: &[usize], keep: &dyn Fn(&[usize]) -> bool| {
        let data: Vec<f64> = crate::ops::multi_head_attention::tests::support::indices(shape)
            .iter()
            .map(|index| if keep(index) { 0.0 } else { f64::NEG_INFINITY })
            .collect();
        host(&data, shape, false)
    };
    let layer = weights.layer();
    let flags = layer.with_key_mask(Some(&keys)).with_causal(true);
    let want = solved(&weights, &[&input], &|| {
        flags.with_mask(Some(&rows)).self_attention(&input).unwrap()
    });

    let forms = [
        boolean(&[BATCH, 1, LENGTH, LENGTH], takes),
        boolean(&[BATCH, 2, LENGTH, LENGTH], takes),
        added(&[BATCH, 1, LENGTH, LENGTH], &takes),
    ];
    for (form, mask) in forms.iter().enumerate() {
        let got = solved(&weights, &[&input], &|| {
            layer.with_mask(Some(mask)).self_attention(&input).unwrap()
        });
        assert_eq!(got, want, "form {form}");
    }
    let float = added(&[LENGTH, LENGTH], &|index| rule(index[0], index[1]));
    let got = solved(&weights, &[&input], &|| {
        flags
            .with_mask(Some(&float))
            .self_attention(&input)
            .unwrap()
    });
    assert_eq!(got, want, "a float mask with the flags");
}

/// Whatever padded memory rows hold, the output, the query's gradient, the memory's and
/// every gradient that is not a product with the memory keep their bits. The gradient of
/// a key or value weight is such a product and follows IEEE arithmetic on what it reads.
#[test]
fn excluded_memory_is_never_read() {
    let weights = Weights::packed(WIDTH, 2, false);
    let input = leaf(&[BATCH, 4, WIDTH], 1);
    let keys = boolean(&[BATCH, LENGTH], |index| real(index[0], index[1]));
    let layer = weights.layer().with_key_mask(Some(&keys));
    let clean = values(BATCH * LENGTH * WIDTH, 2);
    let run = |data: &[f64]| {
        let memory = host(data, &[BATCH, LENGTH, WIDTH], false);
        let memory = memory.requires_grad(true).unwrap();
        solved(&weights, &[&input, &memory], &|| {
            layer.cross_attention(&input, &memory).unwrap()
        })
    };
    let want = run(&clean);

    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 3.0e38] {
        let mut data = clean.clone();
        for key in [0, LENGTH - 1] {
            let from = (LENGTH + key) * WIDTH;
            data[from..from + WIDTH].fill(poison);
        }
        let got = run(&data);
        // The output, the biases, the output weight, the query and the memory.
        for part in [0, 2, 3, 4, 5, 6] {
            assert_eq!(got[part], want[part], "part {part} with {poison}");
        }
        // The query rows of the packed weight.
        let rows = WIDTH * WIDTH;
        assert_eq!(
            got[1][..rows],
            want[1][..rows],
            "query weight with {poison}"
        );
    }
    let padded = &want[6][LENGTH * WIDTH..(LENGTH + 1) * WIDTH];
    assert!(
        padded.iter().all(|&bits| bits == 0),
        "a padded key has a +0.0 gradient"
    );
}

#[test]
fn causal_rows_do_not_change_with_later_tokens() {
    let weights = Weights::packed(WIDTH, 2, false);
    let layer = weights.layer().with_causal(true);
    let _guard = crate::no_grad();
    let early = values(BATCH * LENGTH * WIDTH, 1);
    let mut late = early.clone();
    for batch in 0..BATCH {
        let from = (batch * LENGTH + 4) * WIDTH;
        late[from..from + WIDTH].fill(f64::NAN);
        late[from + WIDTH..from + 2 * WIDTH].fill(7.0);
    }
    let run = |data: &[f64]| {
        let input = host(data, &[BATCH, LENGTH, WIDTH], false);
        layer.self_attention(&input).unwrap()
    };
    let (want, got) = (run(&early), run(&late));
    let head = |output: &Tensor| bits(&output.narrow(1, 0, 4).unwrap());
    assert_eq!(head(&got), head(&want));
    let after = floats(&got.narrow(1, 4, 1).unwrap());
    assert!(
        after.iter().all(|value| value.is_nan()),
        "a NaN query propagates"
    );
}

#[test]
fn a_key_that_takes_part_propagates_and_a_sequence_without_keys_publishes_the_bias() {
    let weights = Weights::packed(WIDTH, 2, false);
    let input = leaf(&[BATCH, 4, WIDTH], 1);
    let mut data = values(BATCH * LENGTH * WIDTH, 2);
    data[3 * WIDTH + 2] = f64::NAN;
    let memory = host(&data, &[BATCH, LENGTH, WIDTH], false);
    let layer = weights.layer();
    let output = layer.cross_attention(&input, &memory).unwrap();
    let rows = |batch: i64| floats(&output.narrow(0, batch, 1).unwrap());
    assert!(rows(0).iter().all(|value| value.is_nan()));
    assert!(rows(1).iter().all(|value| value.is_finite()));

    let memory = leaf(&[BATCH, LENGTH, WIDTH], 2);
    let keys = boolean(&[BATCH, LENGTH], |index| index[0] == 0);
    let layer = layer.with_key_mask(Some(&keys));
    let solved = solved(&weights, &[&input, &memory], &|| {
        layer.cross_attention(&input, &memory).unwrap()
    });
    let bias = bits(&weights.leaves[3]);
    for row in 0..4 {
        let from = (4 + row) * WIDTH;
        assert_eq!(
            solved[0][from..from + WIDTH],
            bias[..],
            "row {row} is the output bias"
        );
    }
    // The second sequence's queries and memory have +0.0 gradients.
    assert!(solved[5][4 * WIDTH..].iter().all(|&bits| bits == 0));
    assert!(solved[6][LENGTH * WIDTH..].iter().all(|&bits| bits == 0));
}

#[test]
fn worker_counts_give_identical_bits() {
    let run = |workers: u32| {
        runtime(workers).enter(|| {
            let weights = Weights::separate([64, 64, 64], (4, 2), false);
            let input = leaf(&[2, 40, 64], 1);
            let keys = boolean(&[2, 40], |index| index[0] == 0 || index[1] % 7 != 3);
            let layer = weights.layer().with_key_mask(Some(&keys)).with_causal(true);
            solved(&weights, &[&input], &|| {
                layer.self_attention(&input).unwrap()
            })
        })
    };
    assert_eq!(run(1), run(4));
}
