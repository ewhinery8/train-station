//! `norm` against `linalg.vector_norm`: orders, nonfinite and large rows, axes, keepdim, views,
//! empty extents and seeded gradients (the lane-level gradient table is `norm_libtorch_tests`).
use train_station::{ErrorKind, NormOptions, Tensor};

use super::{
    INF, SEEDS, assert_close, assert_tensor, backward, float_tensor, gradient, gradient_rows, leaf,
    matrix, p_options, refusal, rows, runtimes,
};

const ORDERS: [(&str, f32); 10] = [
    ("p0", 0.0),
    ("p0.5", 0.5),
    ("p1", 1.0),
    ("p1.5", 1.5),
    ("p2", 2.0),
    ("p3", 3.0),
    ("pinf", INF),
    ("pninf", -INF),
    ("pn1", -1.0),
    ("pn0.5", -0.5),
];

/// The printed order of the probe's matrix rows.
const MATRIX_ORDERS: [(&str, f32); 6] = [
    ("p0.000000", 0.0),
    ("p1.000000", 1.0),
    ("p2.000000", 2.0),
    ("p3.000000", 3.0),
    ("p0.500000", 0.5),
    ("pinf", INF),
];

#[test]
fn every_order_equals_aten_on_nonfinite_and_large_rows() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in rows() {
                let input = float_tensor(&values, &[values.len()]);
                for (order, power) in ORDERS {
                    // `|1e-30|^1.5` is subnormal and comes from the platform's `powf`. The probe
                    // was recorded with glibc, which keeps it; other libraries may flush it.
                    if name == "tiny"
                        && order == "p1.5"
                        && !cfg!(all(target_os = "linux", target_env = "gnu"))
                    {
                        continue;
                    }
                    let norm = input.norm_dims(&p_options(power, None, false)).unwrap();
                    assert_tensor(&format!("norm {name} {order}"), &norm, 8);
                }
            }
        });
    }
}

#[test]
fn axes_keepdim_and_views_equal_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let view = matrix().transpose(0, 1).unwrap();
            for (order, power) in MATRIX_ORDERS {
                let all = matrix().norm_dims(&p_options(power, None, false)).unwrap();
                assert_tensor(&format!("norm axes all {order}"), &all, 8);
                let kept = matrix().norm_dims(&p_options(power, None, true)).unwrap();
                assert_eq!(kept.shape(), &[1, 1]);
                assert_tensor(&format!("norm axes all keep {order}"), &kept, 8);

                for (dim, name) in [(0, "dim0"), (1, "dim1"), (-1, "dim-1"), (-2, "dim-2")] {
                    let reduced = matrix()
                        .norm_dims(&p_options(power, Some(&[dim]), false))
                        .unwrap();
                    assert_tensor(&format!("norm {name} {order}"), &reduced, 8);
                    let kept = matrix()
                        .norm_dims(&p_options(power, Some(&[dim]), true))
                        .unwrap();
                    assert_eq!(kept.numel(), reduced.numel());
                    assert_tensor(&format!("norm {name} keep {order}"), &kept, 8);
                }

                let both = matrix()
                    .norm_dims(&p_options(power, Some(&[0, 1]), false))
                    .unwrap();
                assert_tensor(&format!("norm dims01 {order}"), &both, 8);
                let both = matrix()
                    .norm_dims(&p_options(power, Some(&[0, 1]), true))
                    .unwrap();
                assert_tensor(&format!("norm dims01 keep {order}"), &both, 8);
                let first = view
                    .norm_dims(&p_options(power, Some(&[0]), false))
                    .unwrap();
                assert_tensor(&format!("norm view dim0 {order}"), &first, 8);
                let second = view
                    .norm_dims(&p_options(power, Some(&[1]), false))
                    .unwrap();
                assert_tensor(&format!("norm view dim1 {order}"), &second, 8);
            }

            let outside = matrix().norm_dims(&p_options(2.0, Some(&[2]), false));
            assert_eq!(refusal(outside), ErrorKind::Index);
            let repeated = matrix().norm_dims(&p_options(2.0, Some(&[0, -2]), false));
            assert!(repeated.is_err());
        });
    }
}

#[test]
fn rank_zero_and_empty_extents_follow_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let scalar = float_tensor(&[2.5], &[]);
            let rows = Tensor::zeros(&[2, 0]).unwrap();
            let cols = Tensor::zeros(&[0, 3]).unwrap();
            let single = Tensor::zeros(&[0]).unwrap();
            let both_empty = Tensor::zeros(&[0, 0]).unwrap();
            let empty_outer_and_inner = Tensor::zeros(&[0, 2, 0]).unwrap();

            for (order, power) in [
                ("p0.000000", 0.0),
                ("p1.000000", 1.0),
                ("p2.000000", 2.0),
                ("p3.000000", 3.0),
                ("pinf", INF),
                ("p-1.000000", -1.0),
            ] {
                let all = scalar.norm_dims(&p_options(power, None, false)).unwrap();
                assert!(all.shape().is_empty());
                assert_tensor(&format!("norm rank0 {order}"), &all, 0);
                let axis = scalar
                    .norm_dims(&p_options(power, Some(&[0]), false))
                    .unwrap();
                assert_tensor(&format!("norm rank0 dim0 {order}"), &axis, 0);

                let cases = [
                    ("empty1", &single, None, 1usize),
                    ("empty2 dim1", &rows, Some(&[1isize][..]), 2),
                    ("empty2 dim0", &rows, Some(&[0isize][..]), 0),
                    ("empty3 dim0", &cols, Some(&[0isize][..]), 3),
                    ("empty3 dim1", &cols, Some(&[1isize][..]), 0),
                    ("empty2 all", &rows, None, 1),
                    ("empty4 dim0", &both_empty, Some(&[0isize][..]), 0),
                    (
                        "empty5 dim0",
                        &empty_outer_and_inner,
                        Some(&[0isize][..]),
                        0,
                    ),
                ];
                for (name, input, dims, count) in cases {
                    let result = input.norm_dims(&p_options(power, dims, false));

                    // ATen refuses an empty reduced extent without an identity (`p < 0`, `+Inf`)
                    // even when the output is also empty.
                    let no_identity = power < 0.0 || power == INF;
                    let empty_reduction = dims.map_or(input.numel() == 0, |dims| {
                        dims.iter().any(|&dim| input.shape()[dim as usize] == 0)
                    });

                    if no_identity && empty_reduction {
                        assert_eq!(refusal(result), ErrorKind::Execution, "{name} {order}");
                    } else {
                        let norm = result.unwrap();
                        assert_eq!(norm.numel(), count, "{name} {order}");
                        let values = norm.to_vec::<f32>().unwrap();
                        if count == 0 {
                            assert!(values.is_empty());
                        } else {
                            assert_close(&format!("norm {name} {order}"), &values, 0);
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn seeded_gradients_equal_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in gradient_rows() {
                for (seed_name, seed) in SEEDS {
                    for (order, power) in [
                        ("p1.000000", 1.0),
                        ("p2.000000", 2.0),
                        ("p3.000000", 3.0),
                        ("p0.500000", 0.5),
                    ] {
                        let input = leaf(&values, &[4]);
                        backward(
                            &input.norm_dims(&p_options(power, None, false)).unwrap(),
                            &seed[..1],
                        );
                        assert_close(
                            &format!("norm grad {name} seed {seed_name} {order}"),
                            &gradient(&input),
                            8,
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn matrix_gradients_follow_the_reduced_axis() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for dim in [0isize, 1] {
                for (order, power) in MATRIX_ORDERS {
                    if power == 0.0 {
                        continue;
                    }

                    let input = leaf(&[1.0, -2.0, 0.0, 4.0, -5.0, 6.0], &[2, 3]);
                    let norm = input
                        .norm_dims(&p_options(power, Some(&[dim]), true))
                        .unwrap();
                    let seed = [1.5f32, -2.0, 0.5];
                    backward(&norm, &seed[..norm.numel()]);
                    assert_close(
                        &format!("norm grad matrix dim{dim} keep {order}"),
                        &gradient(&input),
                        8,
                    );
                }
            }
        });
    }
}

#[test]
fn norm_bare_and_axis_forms_use_euclidean_order_and_keep_options() {
    let input = Tensor::from_slice(&[3.0f32, 0.0, 4.0, 0.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();

    let full = input.norm().unwrap();
    assert_eq!(full.shape(), &[]);
    assert_eq!(full.to_vec::<f32>().unwrap(), [5.0]);

    let rows = input.norm_dim(-1, true).unwrap();
    assert_eq!(rows.shape(), &[2, 1]);
    assert_eq!(rows.to_vec::<f32>().unwrap(), [3.0, 4.0]);

    let options = NormOptions::new(1.0, None, false).with_dtype(&train_station::F64_DTYPE);
    assert_eq!(
        input.norm_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [7.0]
    );
}
