//! Typed tracked views and iteration preserve gradient and argument contracts.
use crate::common::*;

fn apply(operation: &str, source: &Tensor) -> Result<(), TensorError> {
    match operation {
        "slice" => source.slice(0, range(0, 2)).map(drop),
        "narrow" => source.narrow(1, 1, 2).map(drop),
        "select" => source.select(0, 1).map(drop),
        "index" => source
            .index(&[IndexSpec::Index(1), IndexSpec::Ellipsis])
            .map(drop),
        "iter_axis" => source.iter_axis(0).map(drop),
        "unfold" => source.unfold(Unfold::new(1, 2, 1)).map(drop),
        other => panic!("unknown operation {other}"),
    }
}

const OPERATIONS: [&str; 6] = ["slice", "narrow", "select", "index", "iter_axis", "unfold"];

#[test]
fn tracked_views_and_axis_iteration_admit_every_differentiable_dtype() {
    for dtype in NON_F32_DIFFERENTIABLE {
        let source = tracked(&[3, 4], dtype);
        for operation in OPERATIONS {
            let label = format!("{operation} {:?}", dtype.identity());
            apply(operation, &source).expect(&label);
        }
    }

    let f32_source = tracked(&[3, 4], &F32_DTYPE);
    for operation in OPERATIONS {
        apply(operation, &f32_source).expect(operation);
    }
}

#[test]
fn views_and_iteration_admit_plain_detached_and_no_grad_tensors() {
    for dtype in ALL {
        let label = format!("{:?}", dtype.identity());
        let plain = make(&[3, 4], dtype);
        for operation in OPERATIONS {
            apply(operation, &plain).unwrap_or_else(|error| panic!("{operation} {label}: {error}"));
        }
    }

    for dtype in NON_F32_DIFFERENTIABLE {
        let source = tracked(&[3, 4], dtype);
        let detached = source.detach();
        for operation in OPERATIONS {
            apply(operation, &detached).expect(operation);
            let _guard = no_grad();
            apply(operation, &source).expect(operation);
        }
    }
}

#[test]
fn axis_iteration_preserves_the_primal_and_can_be_repeated() {
    let source = tracked(&[3, 4], &F64_DTYPE);
    let before = source.to_vec::<f64>().unwrap();

    for _ in 0..2 {
        let items: Vec<_> = source.iter_axis(0).unwrap().collect();
        assert_eq!(items.len(), 3);
        assert_eq!(items[1].to_vec::<f64>().unwrap(), before[4..8]);
    }

    assert_eq!(source.to_vec::<f64>().unwrap(), before);
    assert_eq!(source.shape(), [3, 4]);

    source.sum().unwrap().backward().unwrap();
    assert_eq!(source.grad().unwrap().to_vec::<f64>().unwrap(), [1.0; 12]);
}

#[test]
fn typed_views_and_axis_iteration_report_argument_errors() {
    let source = tracked(&[3, 4], &F64_DTYPE);
    assert_eq!(kind(source.slice(9, range(0, 1))), ErrorKind::Index);
    assert_eq!(kind(source.slice(0, range(5, 1))), ErrorKind::Index);
    assert_eq!(kind(source.select(9, 0)), ErrorKind::Index);
    assert_eq!(kind(source.iter_axis(9)), ErrorKind::Index);
    assert_eq!(kind(source.unfold(Unfold::new(0, 9, 0))), ErrorKind::Index);
    assert_eq!(
        kind(source.index(&[IndexSpec::Ellipsis, IndexSpec::Ellipsis])),
        ErrorKind::Index
    );
    let scalar = Tensor::scalar(1.0f64).unwrap().requires_grad(true).unwrap();
    assert_eq!(kind(scalar.iter_axis(0)), ErrorKind::Index);

    // F32 reports the argument errors themselves.
    let good = tracked(&[3, 4], &F32_DTYPE);
    assert_eq!(kind(good.slice(9, range(0, 1))), ErrorKind::Index);
    assert_eq!(kind(good.select(9, 0)), ErrorKind::Index);
}

#[test]
fn metadata_views_and_iteration_of_tracked_tensors_are_not_guarded_at_record_time() {
    for dtype in NON_F32_DIFFERENTIABLE {
        let label = format!("{:?}", dtype.identity());
        let source = tracked(&[3, 4], dtype);
        source.transpose(0, 1).expect(&label);
        source.permute(&[1, 0]).expect(&label);
        source.unsqueeze(0).expect(&label);
        source.unsqueeze(0).unwrap().squeeze(Some(0)).expect(&label);
        source.reshape(&[2, 6]).expect(&label);
        source.flatten(0, -1).expect(&label);
        source
            .reshape(&[1, 12])
            .unwrap()
            .expand(&[2, 12])
            .expect(&label);
        assert_eq!(source.iter().count(), 12, "{label}");
    }
}

#[test]
fn a_tracked_f64_iterator_item_scatter_preserves_the_seed_bits() {
    let source = tracked(&[2, 2], &F64_DTYPE);
    let items: Vec<Tensor> = source.iter().collect();
    assert_eq!(items.len(), 4);

    let seed = 1.0 + f64::EPSILON;
    items[2]
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(Tensor::scalar(seed).unwrap())
                .with_retain(false),
        )
        .unwrap();

    assert_eq!(
        source
            .grad()
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>(),
        [0.0, 0.0, seed, 0.0].map(f64::to_bits)
    );
}

#[test]
fn f64_slice_backward_scatter_preserves_seed_bits_and_unselected_zeros() {
    let source = tracked(&[3, 4], &F64_DTYPE);
    let seed = [-0.0, f64::from_bits(1), 1.0 + f64::EPSILON, f64::MAX];

    source
        .slice(0, range(1, 2))
        .unwrap()
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(Tensor::from_iter(seed, &[1, 4]).unwrap())
                .with_retain(false),
        )
        .unwrap();

    let gradient = source.grad().unwrap().to_vec::<f64>().unwrap();
    let expected = [
        0.0, 0.0, 0.0, 0.0, seed[0], seed[1], seed[2], seed[3], 0.0, 0.0, 0.0, 0.0,
    ];

    assert_eq!(
        gradient
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected.map(f64::to_bits)
    );
}
