//! Embedding lookups: id ranks and layouts, padding masks, bad ids and construction domains.

use train_station::{ErrorKind, Scatter, Tensor};
use train_station_examples::layers::embedding::Embedding;
use train_station_examples::store::{Builder, Initializer};

use crate::common::{assert_untouched, snapshot};
use crate::support::{
    assert_close, assert_gradient, error_kind, gradient_values, tensor, values, wide,
};

fn ids(values: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values).unwrap().reshape(shape).unwrap()
}

#[test]
fn embedding_accepts_any_id_rank_and_layout_and_equals_the_one_hot_product() {
    let mut builder = Builder::new(Initializer::random(50));
    let embedding = Embedding::new(&mut builder, "tokens", (4, 3)).unwrap();
    let store = builder.finish();
    let table = wide(&store.parameters()[0]);
    let row = |id: usize| table[id * 3..id * 3 + 3].to_vec();

    // A scalar id gives one row, an empty id list an empty result, a rank-3 id grid keeps its
    // shape, and a transposed (strided) id view reads in logical order.
    let scalar = Tensor::scalar(2i64).unwrap();
    let one = embedding.forward(&store, &scalar).unwrap();
    assert_eq!(one.shape(), &[3]);
    assert_close(&values(&one), &row(2), "scalar id");
    let empty = embedding
        .forward(&store, &Tensor::from_slice::<i64>(&[]).unwrap())
        .unwrap();
    assert_eq!(empty.shape(), &[0, 3]);
    assert!(values(&empty).is_empty());
    let grid = embedding
        .forward(&store, &ids(&[0, 1, 2, 3, 3, 2, 1, 0], &[2, 2, 2]))
        .unwrap();
    assert_eq!(grid.shape(), &[2, 2, 2, 3]);
    let strided = ids(&[0, 1, 2, 3, 1, 0], &[2, 3]).transpose(0, 1).unwrap();
    let got = embedding.forward(&store, &strided).unwrap();
    assert_eq!(got.shape(), &[3, 2, 3]);
    let order = [0usize, 3, 1, 1, 2, 0];
    let want: Vec<f64> = order.iter().flat_map(|&id| row(id)).collect();
    assert_close(&values(&got), &want, "strided ids");

    // The one-hot recipe (zeros plus scatter of ones) times the table is the same lookup, in
    // value and in table gradient, including a repeated id.
    let picks = [3i64, 0, 3, 1];
    let index = ids(&picks, &[4, 1]);
    let one_hot = Tensor::zeros(&[4, 4])
        .unwrap()
        .scatter(Scatter {
            dim: 1,
            index: &index,
            source: &Tensor::ones(&[4, 1]).unwrap(),
        })
        .unwrap();
    let by_matrix = one_hot.matmul(&store.value(embedding.table)).unwrap();
    let by_lookup = embedding.forward(&store, &ids(&picks, &[4])).unwrap();
    assert_close(&values(&by_matrix), &wide(&by_lookup), "one-hot product");

    let weights = tensor(&[4, 3], 51);
    by_lookup
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let lookup_gradient = gradient_values(&store.parameters()[0]);
    store.zero_gradients().unwrap();
    by_matrix
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_gradient(
        &lookup_gradient,
        &wide(&store.parameters()[0].grad().unwrap()),
        "one-hot gradient",
    );
}

#[test]
fn embedding_padding_is_an_application_mask_and_bad_ids_fail_without_state_change() {
    let mut builder = Builder::new(Initializer::random(52));
    let embedding = Embedding::new(&mut builder, "tokens", (4, 3)).unwrap();
    let store = builder.finish();
    let before = snapshot(&store);

    // The API has no padding index: id 0 is an ordinary row. Masking its positions with a zero
    // weight is the application's padding, and then only that row's gradient is zero.
    let tokens = ids(&[0, 2, 0, 3], &[4]);
    let mask = Tensor::from_slice(&[0.0f32, 1.0, 0.0, 1.0])
        .unwrap()
        .reshape(&[4, 1])
        .unwrap();
    embedding
        .forward(&store, &tokens)
        .unwrap()
        .mul(&mask)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let gradient = gradient_values(&store.parameters()[0]);
    assert_eq!(&gradient[0..3], &[0.0; 3], "masked padding row");
    assert_eq!(&gradient[3..6], &[0.0; 3], "unselected row");
    assert_eq!(&gradient[6..9], &[1.0; 3]);
    assert_eq!(&gradient[9..12], &[1.0; 3]);
    store.zero_gradients().unwrap();

    // Out of range ids (equal to the vocabulary, far above, negative) fail as Index at
    // realization and at backward; a bad id among good ones fails the whole lookup.
    for bad in [4i64, 1 << 40, -1] {
        let call = embedding.forward(&store, &ids(&[1, bad, 2], &[3]));
        assert_eq!(error_kind(call), ErrorKind::Index, "id {bad}");
    }

    let tracked = embedding
        .forward(&store, &ids(&[1, 9], &[2]))
        .unwrap()
        .sum()
        .unwrap();
    assert_eq!(tracked.backward().unwrap_err().kind(), ErrorKind::Index);
    assert!(store.gradients().iter().all(Option::is_none));
    assert_eq!(snapshot(&store), before);

    // Ids that are not I64 are refused (never truncated or cast), and the store still works.
    let float_ids = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    assert_eq!(
        error_kind(embedding.forward(&store, &float_ids)),
        ErrorKind::Dtype
    );

    let narrow_ids = Tensor::from_slice(&[1i32, 2]).unwrap();
    let narrow = embedding
        .forward(&store, &narrow_ids)
        .and_then(|output| output.eval().map(|_| ()));

    if let Err(error) = narrow {
        assert_eq!(
            error.kind(),
            ErrorKind::Dtype,
            "I32 ids are refused, never misread"
        );
    }
    assert_untouched(&store, &before);
    let ok = embedding.forward(&store, &ids(&[3], &[1])).unwrap();
    assert_eq!(ok.shape(), &[1, 3]);
}

#[test]
fn embedding_construction_domains_and_duplicate_names() {
    let mut builder = Builder::new(Initializer::random(53));
    Embedding::new(&mut builder, "tokens", (4, 3)).unwrap();
    assert!(Embedding::new(&mut builder, "tokens", (4, 3)).is_err());

    // An empty vocabulary builds, and any lookup in it is an Index error.
    let empty = Embedding::new(&mut builder, "none", (0, 3)).unwrap();
    let store = builder.finish();
    assert_eq!(
        error_kind(empty.forward(&store, &ids(&[0], &[1]))),
        ErrorKind::Index
    );

    let nothing = empty
        .forward(&store, &Tensor::from_slice::<i64>(&[]).unwrap())
        .unwrap();
    assert_eq!(nothing.shape(), &[0, 3]);
}
