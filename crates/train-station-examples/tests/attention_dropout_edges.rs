//! Edge and failure-state audit of composition rows 7-8 (attention, dropout): head
//! divisibility, batch, rank, mask dtype and shape classes, rectangular causal masks, empty
//! axes, and the rate, mode, key and dtype branches of dropout. A failed call must name its
//! kind, publish no gradient and leave every parameter as it was.
mod support;

use train_station::{ErrorKind, F64_DTYPE, GeneratorState, Tensor};
use train_station_examples::layers::Mode;
use train_station_examples::layers::attention::{AttentionMask, MultiheadAttention, causal_mask};
use train_station_examples::layers::dropout::Dropout;
use train_station_examples::store::{Builder, Initializer, Parameters};

use support::references::{Shape, attention_reference};
use support::{
    assert_close, bits, error_kind, filled, gradient_values, leaf, tensor, values, wide,
};

fn fixture(width: usize, heads: usize) -> (MultiheadAttention, Parameters) {
    let mut builder = Builder::new(Initializer::random(1));
    let block = MultiheadAttention::new(&mut builder, "attn", (width, heads)).unwrap();
    let mut store = builder.finish();
    filled(&mut store, 100);

    (block, store)
}

fn flags(count: usize, shape: &[usize]) -> Tensor {
    Tensor::from_slice(&vec![1.0f32; count])
        .unwrap()
        .reshape(shape)
        .unwrap()
        .gt(&Tensor::scalar(0.5f32).unwrap())
        .unwrap()
}

fn snapshot(store: &Parameters) -> Vec<Vec<u32>> {
    store.parameters().iter().map(bits).collect()
}

fn assert_untouched(store: &Parameters, before: &[Vec<u32>]) {
    assert!(
        store.gradients().iter().all(Option::is_none),
        "a failed call publishes no gradient"
    );
    assert_eq!(
        &snapshot(store),
        before,
        "a failed call changes no parameter"
    );
}

#[test]
fn head_divisibility_and_zero_widths_are_refused_with_no_slot_left() {
    for (width, heads) in [(4, 0), (4, 3), (4, 8), (0, 0), (0, 1), (6, 4)] {
        let mut builder = Builder::new(Initializer::random(1));
        assert!(
            MultiheadAttention::new(&mut builder, "attn", (width, heads)).is_err(),
            "width {width}, heads {heads}"
        );
        assert!(
            builder.finish().parameters().is_empty(),
            "a refused block registers no parameter"
        );
    }

    let (block, _) = fixture(6, 3);
    assert_eq!(block.heads, 3);
}

#[test]
fn input_rank_width_and_batch_failures_are_shape_and_leave_the_store_usable() {
    let (block, store) = fixture(4, 2);
    let before = snapshot(&store);
    let queries = leaf(&[2, 3, 4], 5);
    let context = tensor(&[2, 5, 4], 6);

    let bad: [(&str, Tensor, Tensor); 5] = [
        ("rank 2", tensor(&[3, 4], 6), context.clone()),
        ("rank 4", tensor(&[1, 2, 3, 4], 6), context.clone()),
        ("query width", tensor(&[2, 3, 6], 6), context.clone()),
        ("context width", queries.clone(), tensor(&[2, 5, 6], 6)),
        // One context batch against two query batches must not broadcast silently.
        ("batch of one", queries.clone(), tensor(&[1, 5, 4], 6)),
    ];

    for (name, left, right) in &bad {
        let result = block.cross(&store, (left, right, AttentionMask::Full));
        assert_eq!(error_kind(result), ErrorKind::Shape, "{name}");
        assert_untouched(&store, &before);
    }

    assert_eq!(
        error_kind(block.cross(
            &store,
            (&queries, &tensor(&[3, 5, 4], 6), AttentionMask::Full)
        )),
        ErrorKind::Shape,
        "batch mismatch"
    );

    let ok = block
        .cross(&store, (&queries, &context, AttentionMask::Full))
        .unwrap();
    ok.sum().unwrap().backward().unwrap();

    assert!(store.gradients().iter().all(Option::is_some));
}

#[test]
fn mask_shape_and_dtype_classes() {
    let (block, store) = fixture(4, 2);
    let before = snapshot(&store);
    let queries = tensor(&[2, 3, 4], 5);
    let context = tensor(&[2, 5, 4], 6);

    let run =
        |mask: &Tensor| block.cross(&store, (&queries, &context, AttentionMask::Explicit(mask)));

    let full = block
        .cross(&store, (&queries, &context, AttentionMask::Full))
        .unwrap();

    // Broadcasting masks of rank 2, 4 and the full score shape that allow everything equal
    // the unmasked result.
    for shape in [&[3, 5][..], &[1, 1, 3, 5], &[2, 2, 3, 5], &[5], &[1]] {
        let count = shape.iter().product();
        let output = run(&flags(count, shape)).unwrap();
        assert_close(
            &values(&output),
            &wide(&full),
            &format!("allow-all {shape:?}"),
        );
    }

    // A rank-3 mask is right-aligned: its first axis is the head axis, not the batch.
    let rank3 = run(&flags(30, &[2, 3, 5])).unwrap();
    assert_close(&values(&rank3), &wide(&full), "rank-3 allow-all");

    // Wrong query or key length, rank 5, or a batch of 3 do not broadcast.
    for shape in [
        &[3, 3][..],
        &[4, 5],
        &[3, 4],
        &[1, 1, 1, 3, 5],
        &[3, 2, 3, 5],
    ] {
        let count = shape.iter().product();
        assert_eq!(
            error_kind(run(&flags(count, shape))),
            ErrorKind::Shape,
            "{shape:?}"
        );
    }

    // An integer mask is neither Bool nor additive float.
    let ints = Tensor::from_slice(&[1i64; 15])
        .unwrap()
        .reshape(&[3, 5])
        .unwrap();
    assert_eq!(error_kind(run(&ints)), ErrorKind::Dtype);

    // A float mask is the library's additive form: zeros change nothing, -inf removes a key.
    let zeros = Tensor::zeros(&[3, 5]).unwrap();
    assert_close(
        &values(&run(&zeros).unwrap()),
        &wide(&full),
        "additive zeros",
    );

    let mut additive = vec![0.0f32; 15];
    for row in 0..3 {
        additive[row * 5 + 4] = f32::NEG_INFINITY;
    }
    let additive = Tensor::from_slice(&additive)
        .unwrap()
        .reshape(&[3, 5])
        .unwrap();

    let parameters: Vec<Vec<f64>> = store.parameters().iter().map(wide).collect();
    let shape = Shape {
        batch: 2,
        queries: 3,
        keys: 5,
        width: 4,
        heads: 2,
    };
    let reference = attention_reference(
        (&wide(&queries), &wide(&context)),
        (&parameters, &shape),
        &|_, key| key < 4,
    );

    assert_close(
        &values(&run(&additive).unwrap()),
        &reference,
        "additive -inf column",
    );
    assert_untouched(&store, &before);
}

#[test]
fn causal_with_unequal_lengths_is_top_left_aligned_and_matches_the_explicit_mask() {
    let (block, store) = fixture(4, 2);
    let parameters: Vec<Vec<f64>> = store.parameters().iter().map(wide).collect();

    for (queries_len, keys_len) in [(3usize, 5usize), (5, 3), (1, 4), (4, 1)] {
        let queries = tensor(&[2, queries_len, 4], 5);
        let context = tensor(&[2, keys_len, 4], 6);

        let shape = Shape {
            batch: 2,
            queries: queries_len,
            keys: keys_len,
            width: 4,
            heads: 2,
        };

        // Query i uses keys j <= i (not aligned to the bottom-right), as PyTorch's `is_causal`.
        let reference = attention_reference(
            (&wide(&queries), &wide(&context)),
            (&parameters, &shape),
            &|i, j| j <= i,
        );

        let fused = block
            .cross(&store, (&queries, &context, AttentionMask::Causal))
            .unwrap();

        assert_close(
            &values(&fused),
            &reference,
            &format!("causal {queries_len}x{keys_len}"),
        );

        let rows = (0..queries_len * keys_len)
            .map(|index| f32::from(index % keys_len <= index / keys_len))
            .collect::<Vec<_>>();
        let mask = Tensor::from_slice(&rows)
            .unwrap()
            .reshape(&[queries_len, keys_len])
            .unwrap()
            .gt(&Tensor::scalar(0.5f32).unwrap())
            .unwrap();

        let explicit = block
            .cross(&store, (&queries, &context, AttentionMask::Explicit(&mask)))
            .unwrap();

        assert_close(&values(&explicit), &wide(&fused), "explicit equals fused");
    }

    let empty = causal_mask(0).unwrap();
    assert_eq!(empty.shape(), &[0, 0]);
    assert_eq!(
        values(
            &causal_mask(1)
                .unwrap()
                .cast(&train_station::F32_DTYPE)
                .unwrap()
        ),
        vec![1.0]
    );
}

#[test]
fn empty_batch_queries_and_keys() {
    let (block, store) = fixture(4, 2);
    let bias = values(&store.parameters()[7]);
    let queries = leaf(&[2, 3, 4], 5);

    let no_batch = block
        .forward(&store, (&tensor(&[0, 3, 4], 6), AttentionMask::Full))
        .unwrap();
    assert_eq!(no_batch.shape(), &[0, 3, 4]);

    let no_queries = block
        .forward(&store, (&tensor(&[2, 0, 4], 6), AttentionMask::Causal))
        .unwrap();
    assert_eq!(no_queries.shape(), &[2, 0, 4]);

    // No key at all is a fully masked row: every query returns exactly the output bias, and
    // the gradient reaches the output projection only.
    for mask in [AttentionMask::Full, AttentionMask::Causal] {
        let output = block
            .cross(&store, (&queries, &tensor(&[2, 0, 4], 6), mask))
            .unwrap();
        assert_eq!(output.shape(), &[2, 3, 4]);
        let rows = values(&output);
        for row in rows.chunks(4) {
            assert_eq!(row, bias.as_slice());
        }
    }

    let output = block
        .cross(
            &store,
            (&queries, &tensor(&[2, 0, 4], 6), AttentionMask::Full),
        )
        .unwrap();
    output.sum().unwrap().backward().unwrap();
    assert!(gradient_values(&queries).iter().all(|&value| value == 0.0));
}

fn ones() -> Tensor {
    Tensor::ones(&[4, 4]).unwrap()
}

const KEY: GeneratorState = GeneratorState::new(3).with_counter(0);

#[test]
fn dropout_rates_outside_zero_one_or_nan_are_refused_in_both_modes() {
    for rate in [f32::NAN, -0.5, -f32::INFINITY, 1.5, f32::INFINITY] {
        for mode in [Mode::Train, Mode::Inference] {
            let error = (Dropout { rate })
                .forward(&ones(), (mode, KEY))
                .expect_err("the call must fail");
            assert_eq!(error.kind(), ErrorKind::Shape, "rate {rate}");
        }
    }

    // The closed range is accepted, including the smallest step below one.
    for rate in [
        0.0f32,
        f32::MIN_POSITIVE,
        0.5,
        1.0 - f32::EPSILON / 2.0,
        1.0,
    ] {
        let (output, _) = (Dropout { rate })
            .forward(&ones(), (Mode::Train, KEY))
            .unwrap();
        assert!(
            values(&output).iter().all(|value| value.is_finite()),
            "rate {rate}"
        );
    }
}

#[test]
fn dropout_key_advance_by_branch_and_counter_exhaustion() {
    let advanced = |rate: f32, mode: Mode, input: &Tensor, key: GeneratorState| {
        (Dropout { rate })
            .forward(input, (mode, key))
            .map(|(_, next)| next.counter())
    };

    assert_eq!(advanced(0.5, Mode::Train, &ones(), KEY).unwrap(), 16);
    assert_eq!(
        advanced(1.0, Mode::Train, &ones(), KEY).unwrap(),
        16,
        "rate one reserves too"
    );
    assert_eq!(
        advanced(0.0, Mode::Train, &ones(), KEY).unwrap(),
        0,
        "rate zero reserves none"
    );
    assert_eq!(advanced(0.5, Mode::Inference, &ones(), KEY).unwrap(), 0);

    let empty = Tensor::from_slice::<f32>(&[]).unwrap();
    let (output, next) = (Dropout { rate: 0.5 })
        .forward(&empty, (Mode::Train, KEY))
        .unwrap();
    assert_eq!((output.shape().to_vec(), next), (vec![0], KEY));

    // A strided view draws one value per element in logical order.
    let strided = tensor(&[3, 4], 2).transpose(0, 1).unwrap();
    let (output, next) = (Dropout { rate: 0.5 })
        .forward(&strided, (Mode::Train, KEY))
        .unwrap();
    assert_eq!((output.shape().to_vec(), next.counter()), (vec![4, 3], 12));

    // Exhausting the counter is an error, never a wrapped (replayed) mask; the inference and
    // rate-zero branches reserve nothing so they still pass at the end of the counter.
    let end = GeneratorState::new(3).with_counter(u64::MAX - 2);

    for rate in [0.5f32, 1.0] {
        assert_eq!(
            advanced(rate, Mode::Train, &ones(), end)
                .expect_err("the call must fail")
                .kind(),
            ErrorKind::Shape
        );
    }
    assert_eq!(
        advanced(0.0, Mode::Train, &ones(), end).unwrap(),
        u64::MAX - 2
    );
    assert_eq!(
        advanced(0.5, Mode::Inference, &ones(), end).unwrap(),
        u64::MAX - 2
    );
}

#[test]
fn dropout_dtype_branches_and_gradient() {
    // Integer input: unchanged when nothing is dropped, Dtype when dropping would promote it.
    let ints = Tensor::from_slice(&[1i32, 2, 3]).unwrap();

    for (rate, mode) in [(0.0, Mode::Train), (0.5, Mode::Inference)] {
        let (output, next) = (Dropout { rate }).forward(&ints, (mode, KEY)).unwrap();
        assert_eq!((output.dtype().identity().name, next), ("i32", KEY));
    }

    for rate in [0.5f32, 1.0] {
        let error = (Dropout { rate })
            .forward(&ints, (Mode::Train, KEY))
            .expect_err("the call must fail");
        assert_eq!(error.kind(), ErrorKind::Dtype, "rate {rate}");
    }

    // F64 input keeps its width and scales by the same factor.
    let wide_input = ones().cast(&F64_DTYPE).unwrap();
    let (output, _) = (Dropout { rate: 0.75 })
        .forward(&wide_input, (Mode::Train, KEY))
        .unwrap();
    assert_eq!(output.dtype().identity().name, "f64");
    let kept = output.to_vec::<f64>().unwrap();
    assert!(kept.iter().all(|&value| value == 0.0 || value == 4.0));

    // The mask is the gradient: every element receives 0 or 1 / (1 - rate), exactly where
    // the output kept it, and the same key replays the same gradient.
    let input = leaf(&[4, 4], 1);
    let (output, _) = (Dropout { rate: 0.5 })
        .forward(&input, (Mode::Train, KEY))
        .unwrap();
    output.sum().unwrap().backward().unwrap();
    let gradient = gradient_values(&input);

    for ((&grad, &out), &x) in gradient.iter().zip(&values(&output)).zip(&values(&input)) {
        assert!(grad == 0.0 || grad == 2.0, "gradient {grad}");
        assert_eq!(out, if grad == 0.0 { 0.0 } else { x * 2.0 });
    }
    assert!(gradient.contains(&0.0) && gradient.contains(&2.0));

    let replay = leaf(&[4, 4], 1);
    let (again, _) = (Dropout { rate: 0.5 })
        .forward(&replay, (Mode::Train, KEY))
        .unwrap();
    again.sum().unwrap().backward().unwrap();
    assert_eq!(gradient_values(&replay), gradient);

    // Rate one gives zero output and zero gradient; an infinite input gives NaN (inf * 0, as in
    // PyTorch's `dropout` with p = 1), while rate zero passes it through.
    let one = leaf(&[4, 4], 1);
    let (output, _) = (Dropout { rate: 1.0 })
        .forward(&one, (Mode::Train, KEY))
        .unwrap();
    output.sum().unwrap().backward().unwrap();
    assert!(gradient_values(&one).iter().all(|&value| value == 0.0));
    let infinite = Tensor::from_slice(&[f32::INFINITY, 1.0]).unwrap();
    let (output, _) = (Dropout { rate: 1.0 })
        .forward(&infinite, (Mode::Train, KEY))
        .unwrap();
    assert!(values(&output)[0].is_nan() && values(&output)[1] == 0.0);
    let (output, _) = (Dropout { rate: 0.0 })
        .forward(&infinite, (Mode::Train, KEY))
        .unwrap();
    assert_eq!(values(&output), vec![f32::INFINITY, 1.0]);
}
