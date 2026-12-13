//! Any and all: truth values, empty identities, large all-zero inputs, bool bytes and the no-gradient edge.

use crate::dtype::{Bool, C128};
use crate::layout::SliceRange;
use crate::tensor::Tensor;

#[test]
fn f32_truth_and_empty_identities() {
    let mixed = Tensor::from_slice(&[0.0f32, -0.0, f32::NAN]).unwrap();
    assert_eq!(mixed.any().unwrap().to_vec::<Bool>().unwrap(), [Bool(1)]);
    let zeros = Tensor::from_slice(&[0.0f32, -0.0]).unwrap();
    assert_eq!(zeros.any().unwrap().to_vec::<Bool>().unwrap(), [Bool(0)]);
    assert_eq!(zeros.all().unwrap().to_vec::<Bool>().unwrap(), [Bool(0)]);
    let values = Tensor::from_slice(&[1.0f32, f32::NAN]).unwrap();
    assert_eq!(values.all().unwrap().to_vec::<Bool>().unwrap(), [Bool(1)]);
    let empty = Tensor::zeros(&[0, 3]).unwrap();
    assert_eq!(
        empty.any_dim(0, false).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0), Bool(0), Bool(0)]
    );
    assert_eq!(
        empty.all_dim(0, false).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(1), Bool(1)]
    );
    let vacant = Tensor::zeros(&[2, 0]).unwrap().any_dim(0, false).unwrap();
    assert_eq!(vacant.shape(), &[0]);
    let kept = Tensor::from_slice(&[0.0f32, 1.0])
        .unwrap()
        .any_dim(0, true)
        .unwrap();
    assert_eq!(kept.shape(), &[1]);
    assert_eq!(kept.to_vec::<Bool>().unwrap(), [Bool(1)]);
}

#[test]
fn large_zero_any_finishes() {
    let values = vec![0.0f32; 2_000_000];
    let out = Tensor::from_slice(&values)
        .unwrap()
        .any_dim(0, false)
        .unwrap();
    assert_eq!(out.to_vec::<Bool>().unwrap(), [Bool(0)]);
}

#[test]
fn bool_bytes_and_no_grad_edge() {
    let input = Tensor::from_slice(&[Bool(0), Bool(1), Bool(0)]).unwrap();
    assert_eq!(
        input.any_dim(0, false).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1)]
    );
    assert_eq!(
        input.all_dim(0, false).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(0)]
    );

    let tracked = Tensor::from_slice(&[0.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let reduced = tracked.any_dim(0, false).unwrap();
    assert!(reduced.track().is_none());
    assert!(reduced.retain_grad().is_err());
}

#[test]
fn multi_axis_views_follow_logical_elements() {
    let values: Vec<_> = (0..120)
        .map(|index| {
            C128::new(
                0.0,
                if index % 7 == 0 {
                    0.0
                } else {
                    f64::from_bits(1)
                },
            )
        })
        .collect();

    let input = Tensor::from_iter(values, &[2, 3, 20]).unwrap();
    let offset = input.slice(2, SliceRange::new(1, 18)).unwrap();
    let views = [offset.clone(), offset.transpose(0, 2).unwrap()];

    for view in views {
        let shape = view.shape();
        let values = view.to_vec::<C128>().unwrap();
        for every in [false, true] {
            let output = if every {
                view.all_dims(&crate::ReduceOptions::new([0, 2], false))
            } else {
                view.any_dims(&crate::ReduceOptions::new([0, 2], false))
            }
            .unwrap();

            let expected: Vec<_> = (0..shape[1])
                .map(|middle| {
                    let mut flags = (0..shape[0])
                        .flat_map(|outer| {
                            (0..shape[2])
                                .map(move |inner| (outer * shape[1] + middle) * shape[2] + inner)
                        })
                        .map(|index| values[index].re != 0.0 || values[index].im != 0.0);
                    Bool::from_bool(if every {
                        flags.all(|flag| flag)
                    } else {
                        flags.any(|flag| flag)
                    })
                })
                .collect();

            assert_eq!(output.shape(), &[shape[1]]);
            assert_eq!(output.to_vec::<Bool>().unwrap(), expected);
        }
    }

    let expanded = Tensor::from_iter([0i128, i128::MIN, 1 << 100], &[1, 3, 1])
        .unwrap()
        .expand(&[2, 3, 17])
        .unwrap();
    assert_eq!(
        expanded
            .all_dims(&crate::ReduceOptions::new([0, 2], false))
            .unwrap()
            .to_vec::<Bool>()
            .unwrap(),
        [Bool(0), Bool(1), Bool(1)]
    );
    assert_eq!(
        expanded
            .any_dims(&crate::ReduceOptions::new([0, 2], false))
            .unwrap()
            .to_vec::<Bool>()
            .unwrap(),
        [Bool(0), Bool(1), Bool(1)]
    );
}
