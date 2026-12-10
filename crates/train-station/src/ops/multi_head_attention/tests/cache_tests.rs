//! The cache's storage policy, and cached decoding against the whole causal forward.

use super::super::{InProjection, KeyValueCache, MultiHeadAttention, Projection};
use crate::ops::multi_head_attention::tests::support::{
    Weights, assert_close, bits, boolean, floats, host, tensor, values,
};
use crate::{BOOL_DTYPE, ErrorKind, F64_DTYPE, Tensor, TensorOptions};

/// The cache options of a tensor's dtype.
fn options(tensor: &Tensor) -> TensorOptions {
    if tensor.dtype().identity() == F64_DTYPE.identity() {
        TensorOptions::new(&F64_DTYPE)
    } else {
        TensorOptions::new(&crate::F32_DTYPE)
    }
}

/// Where the key and value buffers live.
fn storage(cache: &KeyValueCache) -> [usize; 2] {
    let (keys, values) = cache.buffers();
    let address = |buffer: &Tensor| {
        if buffer.dtype().identity() == F64_DTYPE.identity() {
            buffer.host_read::<f64>().unwrap().as_slice().as_ptr() as usize
        } else {
            buffer.host_read::<f32>().unwrap().as_slice().as_ptr() as usize
        }
    };
    [address(keys), address(values)]
}

#[test]
fn appends_write_in_place_until_the_cache_is_full() {
    for double in [false, true] {
        let dtype = if double {
            &F64_DTYPE
        } else {
            &crate::F32_DTYPE
        };
        let mut cache =
            KeyValueCache::with_options([2, 3, 5, 4], TensorOptions::new(dtype)).unwrap();
        assert!(cache.is_empty());
        assert_eq!((cache.capacity(), cache.shape()), (5, [2, 3, 5, 4]));
        let home = storage(&cache);

        let keys = tensor(&[2, 3, 5, 4], 1, double);
        let stored = tensor(&[2, 5, 3, 4], 2, double).transpose(1, 2).unwrap();
        for (first, count) in [(0, 2), (2, 1), (3, 2)] {
            let part = |whole: &Tensor| whole.narrow(2, first, count).unwrap();
            cache.append(&part(&keys), &part(&stored)).unwrap();
        }
        assert_eq!((cache.len(), storage(&cache)), (5, home));
        assert_eq!(bits(&cache.keys().unwrap()), bits(&keys));
        assert_eq!(bits(&cache.values().unwrap()), bits(&stored));

        let more = tensor(&[2, 3, 1, 4], 3, double);
        let full = cache.append(&more, &more).unwrap_err();
        assert_eq!((full.kind(), cache.len()), (ErrorKind::Shape, 5));
        assert_eq!(bits(&cache.keys().unwrap()), bits(&keys));

        cache.grow(3).unwrap();
        assert_eq!((cache.capacity(), storage(&cache)), (5, home));
        cache.grow(8).unwrap();
        assert_eq!((cache.capacity(), cache.len()), (8, 5));
        assert_eq!(bits(&cache.values().unwrap()), bits(&stored));
        let grown = storage(&cache);
        cache.append(&more, &more).unwrap();
        assert_eq!((cache.len(), storage(&cache)), (6, grown));
        let last = cache.keys().unwrap().narrow(2, 5, 1).unwrap();
        assert_eq!(bits(&last), bits(&more));

        cache.reset();
        assert_eq!(
            (cache.len(), cache.capacity(), storage(&cache)),
            (0, 8, grown)
        );
        cache.append(&more, &more).unwrap();
        assert_eq!(bits(&cache.keys().unwrap()), bits(&more));
    }
}

/// Tensors are values: a view taken before an append keeps what it held.
#[test]
fn a_held_view_keeps_its_contents_across_an_append() {
    let mut cache = KeyValueCache::new([1, 2, 4, 3]).unwrap();
    let parts = [
        tensor(&[1, 2, 2, 3], 1, false),
        tensor(&[1, 2, 1, 3], 2, false),
    ];
    cache.append(&parts[0], &parts[0]).unwrap();
    let held = cache.keys().unwrap();
    cache.append(&parts[1], &parts[1]).unwrap();
    assert_eq!(bits(&held), bits(&parts[0]));
    let last = cache.keys().unwrap().narrow(2, 2, 1).unwrap();
    assert_eq!(bits(&last), bits(&parts[1]));
}

#[test]
fn operands_that_do_not_fit_the_cache_are_refused() {
    let mut cache = KeyValueCache::new([2, 3, 5, 4]).unwrap();
    let fits = tensor(&[2, 3, 1, 4], 1, false);
    for shape in [&[2, 3, 4][..], &[1, 3, 1, 4], &[2, 2, 1, 4], &[2, 3, 1, 5]] {
        let other = tensor(shape, 2, false);
        let refused = cache.append(&other, &other).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::Shape, "{shape:?}");
    }
    let longer = tensor(&[2, 3, 2, 4], 2, false);
    assert_eq!(
        cache.append(&fits, &longer).unwrap_err().kind(),
        ErrorKind::Shape
    );
    let double = tensor(&[2, 3, 1, 4], 2, true);
    assert_eq!(
        cache.append(&double, &double).unwrap_err().kind(),
        ErrorKind::Dtype
    );
    assert!(cache.is_empty());

    let boolean = KeyValueCache::with_options([1, 1, 1, 1], TensorOptions::new(&BOOL_DTYPE));
    assert_eq!(boolean.unwrap_err().kind(), ErrorKind::Dtype);
    let flat = tensor(&[2, 3, 4], 1, false);
    assert_eq!(
        KeyValueCache::from_heads(&flat, &flat).unwrap_err().kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        KeyValueCache::from_heads(&fits, &double)
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );

    let weights = Weights::packed(8, 2, false);
    let token = tensor(&[2, 1, 8], 1, false);
    let layer = weights.layer();
    for shape in [[2, 4, 5, 2], [2, 2, 5, 2], [1, 2, 5, 4]] {
        let mut other = KeyValueCache::new(shape).unwrap();
        let refused = layer.decode_step(&token, &mut other).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::Shape, "{shape:?}");
        let refused = layer.cross_step(&token, &other).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::Shape, "{shape:?} across");
    }
    let mut small = KeyValueCache::new([2, 2, 1, 4]).unwrap();
    layer.decode_step(&token, &mut small).unwrap();
    let full = layer.decode_step(&token, &mut small).unwrap_err();
    assert_eq!((full.kind(), small.len()), (ErrorKind::Shape, 1));
}

/// Decodes `tokens` `[B, N, E]` in steps of the given token counts and returns the rows.
fn decoded(
    layer: &MultiHeadAttention<'_>,
    tokens: &Tensor,
    steps: &[usize],
) -> (Vec<u64>, Vec<f64>) {
    let [batch, _, width] = <[usize; 3]>::try_from(tokens.shape()).unwrap();
    let depth = width / layer.heads();
    // A cache that starts too small and grows: each step still appends in place.
    let mut cache = KeyValueCache::with_options(
        [batch, layer.key_value_heads(), steps[0], depth],
        options(tokens),
    )
    .unwrap();
    let mut rows = Vec::new();
    let mut first = 0;
    for &count in steps {
        cache.grow(first + count).unwrap();
        let home = storage(&cache);
        let step = tokens.narrow(1, first as i64, count).unwrap();
        rows.push(layer.decode_step(&step, &mut cache).unwrap());
        assert_eq!(
            storage(&cache),
            home,
            "the step at {first} appends in place"
        );
        first += count;
    }

    let rows: Vec<&Tensor> = rows.iter().collect();
    let rows = Tensor::concatenate(&rows, 1).unwrap();
    (bits(&rows), floats(&rows))
}

#[test]
fn cached_decoding_is_the_causal_forward_to_rounding() {
    for (double, batch, grouped) in [
        (false, 1, false),
        (false, 3, true),
        (true, 1, true),
        (true, 3, false),
    ] {
        let weights = if grouped {
            Weights::separate([8, 8, 8], (4, 2), double)
        } else {
            Weights::packed(8, 2, double)
        };
        let tokens = tensor(&[batch, 9, 8], 1, double);
        // No row loses every key: the composed path of F64 has no empty rows.
        let keys = boolean(&[batch, 9], |index| index[0] != 1 || index[1] % 4 != 2);
        let mask = host(&values(81, 5), &[9, 9], double);
        let layer = weights
            .layer()
            .with_key_mask(Some(&keys))
            .with_mask(Some(&mask));
        let whole = floats(&layer.with_causal(true).self_attention(&tokens).unwrap());
        let tolerance = if double { 1e-12 } else { 2e-5 };

        for steps in [&[1usize; 9][..], &[2, 1, 3, 3], &[9]] {
            assert_close(&decoded(&layer, &tokens, steps).1, &whole, tolerance);
        }
        if batch == 1 {
            let flat = tokens.squeeze(Some(0)).unwrap();
            let mut cache = KeyValueCache::with_options(
                [1, layer.key_value_heads(), 9, 8 / layer.heads()],
                options(&tokens),
            )
            .unwrap();
            let rows = layer.decode_step(&flat, &mut cache).unwrap();
            assert_eq!(rows.shape(), [9, 8]);
            assert_close(&floats(&rows), &whole, tolerance);
        }
    }
}

/// Weights whose projections are exact in F32 whatever the order of their sums: eighths
/// in, a signed permutation out.
fn exact() -> Vec<Tensor> {
    let eighths = |count: usize, seed: u64| -> Vec<f64> {
        let rounded = |value: &f64| (value * 8.0).round() / 8.0;
        values(count, seed).iter().map(rounded).collect()
    };
    let mut output = vec![0.0; 64];
    for row in 0..8 {
        output[row * 8 + (row * 3 + 1) % 8] = if row % 2 == 0 { 1.0 } else { -1.0 };
    }
    vec![
        host(&eighths(192, 1), &[24, 8], false),
        host(&eighths(24, 2), &[24], false),
        host(&output, &[8, 8], false),
        host(&eighths(8, 3), &[8], false),
        host(&eighths(2 * 11 * 8, 4), &[2, 11, 8], false),
        host(&eighths(2 * 6 * 8, 5), &[2, 6, 8], false),
    ]
}

/// The kernel never reads a key behind a query's reach, so with projections that are
/// exact the cached steps are the rows of the whole forward bit for bit, whatever the
/// step sizes, with a sequence that starts on padding, self and across.
#[test]
fn exact_projections_make_cached_decoding_bit_identical() {
    let leaves = exact();
    let input = InProjection::Packed(Projection::new(&leaves[0], Some(&leaves[1])));
    let layer = MultiHeadAttention::new(2, input, Projection::new(&leaves[2], Some(&leaves[3])));
    let (tokens, memory) = (&leaves[4], &leaves[5]);
    let keys = boolean(&[2, 11], |index| {
        index[0] == 0 || !matches!(index[1], 0 | 1 | 6)
    });
    let padded = layer.with_key_mask(Some(&keys));
    let whole = bits(&padded.with_causal(true).self_attention(tokens).unwrap());
    for steps in [&[1usize; 11][..], &[3, 1, 2, 5], &[11]] {
        assert_eq!(decoded(&padded, tokens, steps).0, whole, "{steps:?}");
    }

    let real = boolean(&[2, 6], |index| index[0] == 0 || index[1] > 1);
    let across = layer.with_key_mask(Some(&real));
    let whole = across.cross_attention(tokens, memory).unwrap();
    let cache = across.memory_cache((memory, memory)).unwrap();
    assert_eq!((cache.len(), cache.shape()), (6, [2, 2, 6, 4]));
    let mut rows = Vec::new();
    for (first, count) in [(0, 1), (1, 1), (2, 4), (6, 5)] {
        let step = tokens.narrow(1, first, count).unwrap();
        rows.push(across.cross_step(&step, &cache).unwrap());
    }
    let rows: Vec<&Tensor> = rows.iter().collect();
    assert_eq!(bits(&Tensor::concatenate(&rows, 1).unwrap()), bits(&whole));
}

#[test]
fn cached_cross_attention_is_the_forward_to_rounding() {
    for double in [false, true] {
        let weights = Weights::separate([8, 6, 10], (4, 2), double);
        let query = tensor(&[3, 5, 8], 1, double);
        let memory = (
            tensor(&[3, 7, 6], 2, double),
            tensor(&[3, 7, 10], 3, double),
        );
        let keys = boolean(&[3, 7], |index| index[1] < 7 - index[0]);
        let layer = weights.layer().with_key_mask(Some(&keys));
        let whole = layer.forward(&query, (&memory.0, &memory.1)).unwrap();
        let cache = layer.memory_cache((&memory.0, &memory.1)).unwrap();
        let tolerance = if double { 1e-12 } else { 2e-5 };

        let all = layer.cross_step(&query, &cache).unwrap();
        assert_close(&floats(&all), &floats(&whole), tolerance);
        for row in 0..5 {
            let step = layer
                .cross_step(&query.narrow(1, row, 1).unwrap(), &cache)
                .unwrap();
            let want = floats(&whole.narrow(1, row, 1).unwrap());
            assert_close(&floats(&step), &want, tolerance);
        }

        let flat = (
            memory.0.narrow(0, 0, 1).unwrap(),
            memory.1.narrow(0, 0, 1).unwrap(),
        );
        let flat = (
            flat.0.squeeze(Some(0)).unwrap(),
            flat.1.squeeze(Some(0)).unwrap(),
        );
        let one = weights.layer().memory_cache((&flat.0, &flat.1)).unwrap();
        let first = query.narrow(0, 0, 1).unwrap().squeeze(Some(0)).unwrap();
        let rows = weights.layer().cross_step(&first, &one).unwrap();
        assert_eq!(rows.shape(), [5, 8]);
        let want = floats(&whole.narrow(0, 0, 1).unwrap());
        assert_close(&floats(&rows), &want, tolerance);
    }
}
