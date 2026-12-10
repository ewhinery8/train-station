//! Multi-head attention (masks, heads, cross lengths) and embeddings against independent f64
//! references, with finite-difference gradients and scatter-add accumulation.
mod support;

use train_station::{Arange, Tensor};
use train_station_examples::layers::attention::{AttentionMask, MultiheadAttention, causal_mask};
use train_station_examples::layers::embedding::Embedding;
use train_station_examples::store::{Builder, Initializer, Parameters};

use support::references::{Shape, attention_reference};
use support::{
    assert_close, assert_detected, assert_gradient, filled, leaf, numeric_gradient, tensor, values,
    wide,
};

fn attention_fixture(heads: usize) -> (MultiheadAttention, Parameters) {
    let mut builder = Builder::new(Initializer::random(1));
    let block = MultiheadAttention::new(&mut builder, "attn", (4, heads)).unwrap();
    let mut store = builder.finish();
    filled(&mut store, 100);

    (block, store)
}

#[test]
fn causal_attention_matches_f64_for_heads_and_explicit_mask_equals_the_fused_option() {
    for heads in [1, 2] {
        let (block, store) = attention_fixture(heads);
        let input = tensor(&[2, 3, 4], 7);
        let parameters: Vec<Vec<f64>> = store.parameters().iter().map(wide).collect();

        let shape = Shape {
            batch: 2,
            queries: 3,
            keys: 3,
            width: 4,
            heads,
        };

        let reference = attention_reference(
            (&wide(&input), &wide(&input)),
            (&parameters, &shape),
            &|i, j| j <= i,
        );

        let fused = block
            .forward(&store, (&input, AttentionMask::Causal))
            .unwrap();
        assert_close(&values(&fused), &reference, "causal attention");

        let mask = causal_mask(3).unwrap();
        assert_eq!(
            values(&mask.cast(&train_station::F32_DTYPE).unwrap()),
            vec![1., 0., 0., 1., 1., 0., 1., 1., 1.]
        );

        let explicit = block
            .forward(&store, (&input, AttentionMask::Explicit(&mask)))
            .unwrap();
        assert_close(
            &values(&explicit),
            &wide(&fused),
            "explicit equals fused causal",
        );
    }
}

#[test]
fn attention_input_gradient_matches_finite_differences() {
    let (block, store) = attention_fixture(2);
    let input = leaf(&[1, 3, 4], 9);

    block
        .forward(&store, (&input, AttentionMask::Causal))
        .unwrap()
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let parameters: Vec<Vec<f64>> = store.parameters().iter().map(wide).collect();
    let shape = Shape {
        batch: 1,
        queries: 3,
        keys: 3,
        width: 4,
        heads: 2,
    };

    let loss = |point: &[f64]| -> f64 {
        attention_reference((point, point), (&parameters, &shape), &|i, j| j <= i)
            .iter()
            .map(|value| value * value)
            .sum()
    };

    let actual = values(&input.grad().unwrap());
    assert_gradient(
        &actual,
        &numeric_gradient(&loss, &wide(&input)),
        "attention input gradient",
    );

    assert!(
        store.gradients().iter().all(Option::is_some),
        "all eight projection tensors received gradients"
    );
}

#[test]
fn mask_polarity_cross_lengths_and_fully_masked_rows() {
    let (block, store) = attention_fixture(2);
    let queries = tensor(&[1, 2, 4], 3);
    let context = tensor(&[1, 4, 4], 4);

    // True = participates: mask out the last key (a padding position) with a broadcast mask.
    let flags = Tensor::from_slice(&[1.0f32, 1.0, 1.0, 0.0])
        .unwrap()
        .reshape(&[1, 1, 1, 4])
        .unwrap();
    let mask = flags.gt(&Tensor::scalar(0.5f32).unwrap()).unwrap();

    let output = block
        .cross(&store, (&queries, &context, AttentionMask::Explicit(&mask)))
        .unwrap();

    assert_eq!(
        output.shape(),
        &[1, 2, 4],
        "queries and keys have different lengths"
    );

    let parameters: Vec<Vec<f64>> = store.parameters().iter().map(wide).collect();
    let shape = Shape {
        batch: 1,
        queries: 2,
        keys: 4,
        width: 4,
        heads: 2,
    };

    let reference = attention_reference(
        (&wide(&queries), &wide(&context)),
        (&parameters, &shape),
        &|_, j| j < 3,
    );
    assert_close(
        &values(&output),
        &reference,
        "padding-masked cross attention",
    );

    // The masked key (and its value) has no influence: replace its row and the bits agree.
    let mut altered = values(&context);
    for value in &mut altered[12..16] {
        *value += 5.0;
    }

    let altered = Tensor::from_slice(&altered)
        .unwrap()
        .reshape(&[1, 4, 4])
        .unwrap();

    let again = block
        .cross(&store, (&queries, &altered, AttentionMask::Explicit(&mask)))
        .unwrap();
    assert_close(&values(&again), &wide(&output), "masked key is ignored");

    // A query row with every key masked returns zeros before the output projection: the result
    // is exactly the output bias, not NaN.
    let rows = Tensor::from_slice(&[0.0f32, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        .unwrap()
        .reshape(&[2, 4])
        .unwrap();
    let blocked = rows.gt(&Tensor::scalar(0.5f32).unwrap()).unwrap();
    let result = block
        .cross(
            &store,
            (&queries, &context, AttentionMask::Explicit(&blocked)),
        )
        .unwrap();

    let row = &values(&result)[..4];
    assert_eq!(row, values(&store.parameters()[7]).as_slice());
    // The causal option and an explicit mask are mutually exclusive in the library; the block's
    // enum makes the combination unrepresentable.
}

#[test]
fn embedding_lookup_accumulates_repeated_indices_and_rejects_out_of_range() {
    let mut builder = Builder::new(Initializer::random(2));
    let embedding = Embedding::new(&mut builder, "tokens", (5, 3)).unwrap();
    let store = builder.finish();

    let ids = Tensor::from_slice(&[1i64, 3, 1, 1, 4, 3])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();

    let looked = embedding.forward(&store, &ids).unwrap();
    assert_eq!(looked.shape(), &[2, 3, 3]);
    let table = wide(&store.parameters()[0]);
    let want: Vec<f64> = [1usize, 3, 1, 1, 4, 3]
        .iter()
        .flat_map(|&id| table[id * 3..id * 3 + 3].to_vec())
        .collect();
    assert_close(&values(&looked), &want, "rows");

    // Gradient of sum(weights * rows): row 1 is selected three times, row 3 twice, row 4 once,
    // rows 0 and 2 never.
    let weights = tensor(&[2, 3, 3], 5);
    looked
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let gradient = values(&store.parameters()[0].grad().unwrap());
    let upstream = wide(&weights);
    let mut expected = vec![0.0; 15];

    for (position, &id) in [1usize, 3, 1, 1, 4, 3].iter().enumerate() {
        for offset in 0..3 {
            expected[id * 3 + offset] += upstream[position * 3 + offset];
        }
    }

    assert_gradient(&gradient, &expected, "scatter-add gradient");
    assert_eq!(&gradient[0..3], &[0.0; 3]);
    assert_eq!(&gradient[6..9], &[0.0; 3]);

    let bad = Tensor::from_slice(&[7i64]).unwrap();
    assert!(embedding.forward(&store, &bad).unwrap().eval().is_err());

    // Positional rows by arange are the same operation.
    let positions = Tensor::arange(Arange::new(0i64, 3, 1)).unwrap();
    assert_eq!(
        embedding.forward(&store, &positions).unwrap().shape(),
        &[3, 3]
    );
}

fn bool_rows(flags: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(flags)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .gt(&Tensor::scalar(0.5f32).unwrap())
        .unwrap()
}

/// Lengths of the flat packing `[queries, context, parameter 0, ..., parameter 7]`.
fn packed_lengths(store: &Parameters, query_len: usize, context_len: usize) -> Vec<usize> {
    [query_len, context_len]
        .into_iter()
        .chain(store.parameters().iter().map(Tensor::numel))
        .collect()
}

fn unpack<'a>(point: &'a [f64], lengths: &[usize]) -> (&'a [f64], &'a [f64], Vec<Vec<f64>>) {
    let (queries, rest) = point.split_at(lengths[0]);
    let (context, mut rest) = rest.split_at(lengths[1]);
    let mut parameters = Vec::new();

    for &length in &lengths[2..] {
        let (parameter, tail) = rest.split_at(length);
        parameters.push(parameter.to_vec());
        rest = tail;
    }

    (queries, context, parameters)
}

#[test]
fn a_fully_masked_row_is_the_output_bias_with_zero_gradient_and_no_nan_leakage() {
    // Policy: a query row whose every key is masked has attention output exactly zero before the
    // output projection (the library's defined result), so the block returns the output bias,
    // that query's gradient is exactly zero, and the other row's gradients are those of an
    // attention that never saw the blocked row.
    let (block, store) = attention_fixture(2);
    let queries = leaf(&[1, 2, 4], 31);
    let context = leaf(&[1, 4, 4], 32);
    // Row 0 sees nothing; row 1 sees keys 0, 2 and 3.
    let mask = bool_rows(&[0., 0., 0., 0., 1., 0., 1., 1.], &[2, 4]);

    let output = block
        .cross(&store, (&queries, &context, AttentionMask::Explicit(&mask)))
        .unwrap();

    let allowed = |i: usize, j: usize| i == 1 && j != 1;
    let lengths = packed_lengths(&store, 8, 16);

    let mut point = wide(&queries);
    point.extend(wide(&context));
    for parameter in store.parameters() {
        point.extend(wide(parameter));
    }

    let shape = Shape {
        batch: 1,
        queries: 2,
        keys: 4,
        width: 4,
        heads: 2,
    };

    let evaluate = |point: &[f64]| -> Vec<f64> {
        let (queries, context, parameters) = unpack(point, &lengths);
        attention_reference((queries, context), (&parameters, &shape), &allowed)
    };

    let reference = evaluate(&point);
    assert_close(&values(&output), &reference, "fully masked row policy");
    assert_eq!(
        &values(&output)[..4],
        values(&store.parameters()[7]).as_slice(),
        "the blocked row is exactly the output bias"
    );

    output.square().unwrap().sum().unwrap().backward().unwrap();
    let numeric = numeric_gradient(
        &|point| evaluate(point).iter().map(|value| value * value).sum(),
        &point,
    );

    let mut actual = values(&queries.grad().unwrap());
    actual.extend(values(&context.grad().unwrap()));
    for gradient in store.gradients() {
        actual.extend(values(&gradient.expect("every projection is used")));
    }

    assert!(
        actual.iter().all(|value| value.is_finite()),
        "no NaN or infinity anywhere"
    );
    assert_gradient(&actual, &numeric, "gradients with a blocked row");
    assert_eq!(
        &values(&queries.grad().unwrap())[..4],
        &[0.0; 4],
        "the blocked query receives exactly zero"
    );
    assert_eq!(
        values(&context.grad().unwrap())[4..8],
        [0.0; 4],
        "the masked key 1 receives exactly zero"
    );

    // Why the policy is explicit: masking scores with -inf before a softmax gives NaN for the
    // blocked row, which would reach every parameter's gradient through the shared projections.
    let scores = tensor(&[1, 1, 2, 4], 33);
    let blocked = bool_rows(&[0., 0., 0., 0., 1., 1., 1., 1.], &[1, 1, 2, 4]);
    let minus_infinity = Tensor::full(&[1, 1, 2, 4], f32::NEG_INFINITY).unwrap();

    let naive = scores
        .where_cond(&blocked, &minus_infinity)
        .unwrap()
        .softmax(-1)
        .unwrap();

    let fused_ok = values(&output)[..4].iter().all(|value| value.is_finite());
    let naive_ok = values(&naive)[..4].iter().all(|value| value.is_finite());
    assert_detected("softmax over a fully -inf row", (fused_ok, naive_ok));
}

#[test]
fn unequal_lengths_with_per_sample_and_rectangular_masks_match_f64_values_and_gradients() {
    // Two samples, 3 queries attending to 5 keys. Mask = padding (sample 0 has 5 valid keys,
    // sample 1 has 3, from an integer length comparison) AND a bottom-right aligned causal
    // window (query i sees keys j <= i + 2), both built from integer aranges and broadcast.
    let (block, store) = attention_fixture(2);
    let queries = leaf(&[2, 3, 4], 41);
    let context = leaf(&[2, 5, 4], 42);

    let positions = Tensor::arange(Arange::new(0i64, 5, 1)).unwrap();
    let lengths_i64 = Tensor::from_slice(&[5i64, 3]).unwrap();
    let padding = positions
        .unsqueeze(0)
        .unwrap()
        .lt(&lengths_i64.unsqueeze(1).unwrap())
        .unwrap()
        .reshape(&[2, 1, 1, 5])
        .unwrap();
    let rows = Tensor::arange(Arange::new(0i64, 3, 1)).unwrap();
    let window = positions
        .unsqueeze(0)
        .unwrap()
        .le(&rows
            .unsqueeze(1)
            .unwrap()
            .add(&Tensor::scalar(2i64).unwrap())
            .unwrap())
        .unwrap();

    let mask = padding.logical_and(&window).unwrap();
    assert_eq!(mask.shape(), &[2, 1, 3, 5]);

    let output = block
        .cross(&store, (&queries, &context, AttentionMask::Explicit(&mask)))
        .unwrap();
    assert_eq!(output.shape(), &[2, 3, 4]);

    let valid = [5usize, 3];
    let packed = packed_lengths(&store, 24, 40);

    let mut point = wide(&queries);
    point.extend(wide(&context));
    for parameter in store.parameters() {
        point.extend(wide(parameter));
    }

    let evaluate = |point: &[f64]| -> Vec<f64> {
        let (queries, context, parameters) = unpack(point, &packed);
        (0..2)
            .flat_map(|sample| {
                let shape = Shape {
                    batch: 1,
                    queries: 3,
                    keys: 5,
                    width: 4,
                    heads: 2,
                };

                attention_reference(
                    (
                        &queries[sample * 12..(sample + 1) * 12],
                        &context[sample * 20..(sample + 1) * 20],
                    ),
                    (&parameters, &shape),
                    &|i, j| j < valid[sample] && j <= i + 2,
                )
            })
            .collect()
    };

    assert_close(
        &values(&output),
        &evaluate(&point),
        "unequal lengths, broadcast masks",
    );

    output.square().unwrap().sum().unwrap().backward().unwrap();
    let numeric = numeric_gradient(
        &|point| evaluate(point).iter().map(|value| value * value).sum(),
        &point,
    );

    let mut actual = values(&queries.grad().unwrap());
    actual.extend(values(&context.grad().unwrap()));
    for gradient in store.gradients() {
        actual.extend(values(&gradient.unwrap()));
    }

    assert_gradient(&actual, &numeric, "unequal-length mask gradients");

    // Keys 3 and 4 of sample 1 are padding: they influence nothing, so their gradient is zero.
    assert_eq!(
        values(&context.grad().unwrap())[20 + 12..],
        [0.0; 8],
        "padded keys receive exactly zero"
    );
}
