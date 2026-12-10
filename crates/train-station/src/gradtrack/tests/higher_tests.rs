use crate::{GradientOptions, Tensor};

#[test]
fn unbroadcast_rejects_invalid_targets_on_every_route() {
    for dtype in [
        &crate::F32_DTYPE,
        &crate::F64_DTYPE,
        &crate::C64_DTYPE,
        &crate::C128_DTYPE,
    ] {
        let source = Tensor::from_slice(&[1.0f32; 6])
            .unwrap()
            .reshape(&[2, 3])
            .unwrap()
            .cast(dtype)
            .unwrap();
        for target in [&[1, 2, 3][..], &[2, 2], &[3, 2]] {
            for result in [
                super::super::sum_to(&source, target),
                super::super::higher::sum_to(&source, target),
            ] {
                assert_eq!(
                    result.expect_err("invalid unbroadcast target").kind(),
                    crate::ErrorKind::Shape
                );
            }
            if dtype.caps().complex {
                assert_eq!(
                    crate::ops::shared::complex::map::sum_to(&source, target)
                        .expect_err("invalid complex unbroadcast target")
                        .kind(),
                    crate::ErrorKind::Shape
                );
            }
        }
    }
}

#[test]
fn functional_square_second_derivative_and_slots() {
    let x = Tensor::from_slice(&[2.0f32, 3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let y = x.square().unwrap().sum().unwrap();
    let first = Tensor::gradients(
        &[&y],
        &[&x],
        GradientOptions {
            create_graph: true,
            ..Default::default()
        },
    )
    .unwrap()
    .remove(0)
    .unwrap();
    assert_eq!(first.to_vec::<f32>().unwrap(), [4.0, 6.0]);
    let second = Tensor::gradients(&[&first.sum().unwrap()], &[&x], GradientOptions::default())
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(second.to_vec::<f32>().unwrap(), [2.0, 2.0]);
    assert!(x.grad().is_none());
    y.backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [4.0, 6.0]);
}

fn gradient(output: &Tensor, input: &Tensor, graph: bool) -> Tensor {
    Tensor::gradients(
        &[output],
        &[input],
        GradientOptions {
            create_graph: graph,
            ..Default::default()
        },
    )
    .unwrap()
    .remove(0)
    .unwrap()
}

#[test]
fn functional_training_example_and_one_sided_roots() {
    let x = Tensor::from_slice(&[2.0f32, -3.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let w = Tensor::from_slice(&[4.0f32, 5.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let z = x.mul(&w).unwrap().square().unwrap().sum().unwrap();
    let first = gradient(&z, &w, true);
    assert_eq!(first.to_vec::<f32>().unwrap(), [32.0, 90.0]);
    assert_eq!(
        gradient(&first.sum().unwrap(), &w, false)
            .to_vec::<f32>()
            .unwrap(),
        [8.0, 18.0]
    );
    assert_eq!(
        gradient(&z, &x, false).to_vec::<f32>().unwrap(),
        [64.0, -150.0]
    );
    assert!(x.grad().is_none() && w.grad().is_none());
}

#[test]
fn functional_broadcast_repeated_roots_inputs_and_unused() {
    let x = Tensor::scalar(3.0f32).unwrap().requires_grad(true).unwrap();
    let unused = Tensor::scalar(7.0f32).unwrap().requires_grad(true).unwrap();
    let z = x.expand(&[2, 3]).unwrap().square().unwrap().sum().unwrap();
    let seed = Tensor::scalar(1.0f32).unwrap();
    let parts = Tensor::gradients(
        &[&z, &z],
        &[&x, &unused, &x],
        GradientOptions {
            seeds: Some(vec![seed.clone(), seed]),
            create_graph: true,
        },
    )
    .unwrap();
    assert!(parts[1].is_none());
    for index in [0, 2] {
        let first = parts[index].as_ref().unwrap();
        assert_eq!(first.to_vec::<f32>().unwrap(), [72.0]);
        assert_eq!(gradient(first, &x, false).to_vec::<f32>().unwrap(), [24.0]);
    }
}

#[test]
fn functional_output_save_keeps_original_ordinal_and_releases() {
    let x = Tensor::scalar(0.0f32).unwrap().requires_grad(true).unwrap();
    let output = x.exp().unwrap();
    let value = std::rc::Rc::downgrade(output.value());
    let node = match output.track().unwrap() {
        super::super::TrackRef::Node { node, .. } => std::rc::Rc::downgrade(node),
        _ => unreachable!(),
    };
    let first = gradient(&output, &x, true);
    assert_eq!(first.to_vec::<f32>().unwrap(), [1.0]);
    drop(output);
    assert!(value.upgrade().is_some() && node.upgrade().is_some());
    let second = gradient(&first, &x, false);
    assert_eq!(second.to_vec::<f32>().unwrap(), [1.0]);
    drop(first);
    drop(second);
    assert!(value.upgrade().is_none() && node.upgrade().is_none());
}

#[test]
fn functional_slice_unfold_index_overlap() {
    for which in 0..4 {
        let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let viewed = match which {
            0 => x.slice(0, crate::SliceRange::new(1, 4)).unwrap(),
            1 => x.unfold(crate::Unfold::new(0, 3, 1)).unwrap(),
            2 => x
                .index(&[crate::IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: -1,
                }])
                .unwrap(),
            _ => x.iter().nth(2).unwrap(),
        };
        let z = viewed.square().unwrap().sum().unwrap();
        let first = gradient(&z, &x, true);
        let second = gradient(&first.sum().unwrap(), &x, false);
        let expected: &[f32] = match which {
            0 => &[0., 2., 2., 2., 0.],
            1 => &[2., 4., 6., 4., 2.],
            2 => &[2.; 5],
            _ => &[0., 0., 2., 0., 0.],
        };
        assert_eq!(second.to_vec::<f32>().unwrap(), expected);
    }
}

#[test]
fn functional_matmul_vector_batch_and_layout_second_derivatives() {
    for shape in [vec![3], vec![2, 3], vec![2, 2, 3]] {
        let n: usize = shape.iter().product();
        let x = Tensor::from_iter((0..n).map(|index| index as f32 + 1.), &shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let w = Tensor::from_iter([1.0f32, 2., 3., 4., 5., 6.], &[3, 2])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let z = x.matmul(&w).unwrap().square().unwrap().sum().unwrap();
        let first = gradient(&z, &x, true);
        let second = gradient(&first.sum().unwrap(), &x, false);
        let expected = [
            2. * (1. * 9. + 2. * 12.),
            2. * (3. * 9. + 4. * 12.),
            2. * (5. * 9. + 6. * 12.),
        ];
        for (index, actual) in second.to_vec::<f32>().unwrap().iter().enumerate() {
            assert_eq!(*actual, expected[index % 3]);
        }
    }
}

#[test]
fn functional_seed_preflight_and_unsupported_are_transactional() {
    let x = Tensor::from_slice(&[1.0f32, 2.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let y = x.square().unwrap();
    for options in [
        GradientOptions::default(),
        GradientOptions {
            seeds: Some(vec![]),
            create_graph: true,
        },
        GradientOptions {
            seeds: Some(vec![Tensor::scalar(1.0f32).unwrap()]),
            create_graph: true,
        },
        GradientOptions {
            seeds: Some(vec![Tensor::from_slice(&[1.0f64, 1.]).unwrap()]),
            create_graph: true,
        },
    ] {
        assert!(Tensor::gradients(&[&y], &[&x], options).is_err());
        assert!(x.grad().is_none());
    }
    x.backward_with(crate::BackwardOptions {
        seed: Some(Tensor::from_slice(&[7.0f32, 8.0]).unwrap()),
        retain: false,
    })
    .unwrap();
    let bad = x.sin().unwrap().square().unwrap().sum().unwrap();
    bad.retain_grad().unwrap();
    assert_eq!(
        Tensor::gradients(
            &[&bad],
            &[&x],
            GradientOptions {
                create_graph: true,
                ..Default::default()
            }
        )
        .err()
        .unwrap()
        .kind(),
        crate::ErrorKind::Gradient
    );
    assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [7., 8.]);
    assert!(bad.grad().is_none());
    y.sum().unwrap().backward().unwrap();
    assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [9., 12.]);
}

#[test]
fn functional_intermediate_request_and_tracked_seed() {
    let x = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
    let y = x.square().unwrap();
    let z = y.square().unwrap();
    let inputs = Tensor::gradients(
        &[&z],
        &[&y, &x],
        GradientOptions {
            create_graph: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(inputs[0].as_ref().unwrap().to_vec::<f32>().unwrap(), [8.]);
    assert_eq!(inputs[1].as_ref().unwrap().to_vec::<f32>().unwrap(), [32.]);
    let seed = Tensor::scalar(3.0f32).unwrap().requires_grad(true).unwrap();
    let first = Tensor::gradients(
        &[&y],
        &[&x],
        GradientOptions {
            seeds: Some(vec![seed.clone()]),
            create_graph: true,
        },
    )
    .unwrap()
    .remove(0)
    .unwrap();
    assert_eq!(
        gradient(&first, &seed, false).to_vec::<f32>().unwrap(),
        [4.]
    );
}

#[test]
fn functional_f64_division_and_detached_results() {
    let x = Tensor::scalar(2.0f64).unwrap().requires_grad(true).unwrap();
    let denominator = Tensor::scalar(3.0f64).unwrap().requires_grad(true).unwrap();
    let z = x.div(&denominator).unwrap();
    let first = gradient(&z, &denominator, true);
    let second = gradient(&first, &denominator, false);
    assert!((second.to_vec::<f64>().unwrap()[0] - 4.0 / 27.0).abs() < 1e-15);
    assert!(second.track().is_none());
}

#[test]
fn functional_long_chain_teardown_is_iterative() {
    let x = Tensor::scalar(0.0f32).unwrap().requires_grad(true).unwrap();
    let mut y = x.clone();
    let one = Tensor::scalar(1.0f32).unwrap();
    for _ in 0..4096 {
        y = y.add(&one).unwrap();
    }
    let z = y.square().unwrap();
    let first = gradient(&z, &x, true);
    assert_eq!(gradient(&first, &x, false).to_vec::<f32>().unwrap(), [2.]);
    drop(z);
    drop(y);
    drop(first);
}

#[test]
fn functional_empty_and_nonuniform_seed_preserve_domain() {
    let x = Tensor::from_slice::<f32>(&[])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let z = x.square().unwrap().sum().unwrap();
    let first = gradient(&z, &x, true);
    assert!(first.to_vec::<f32>().unwrap().is_empty());
    let x = Tensor::from_slice(&[2.0f32, -3.0, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let z = x.square().unwrap();
    let seed = Tensor::from_slice(&[-2.0f32, 0.5, 3.0]).unwrap();
    let first = Tensor::gradients(
        &[&z],
        &[&x],
        GradientOptions {
            seeds: Some(vec![seed]),
            create_graph: true,
        },
    )
    .unwrap()
    .remove(0)
    .unwrap();
    assert_eq!(
        gradient(&first.sum().unwrap(), &x, false)
            .to_vec::<f32>()
            .unwrap(),
        [-4., 1., 6.]
    );
}

#[test]
fn functional_complex_seeds_and_conjugation_keep_history() {
    let x = Tensor::scalar(crate::C64::new(1.0, 2.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let y = x.square().unwrap();
    assert!(Tensor::gradients(&[&y], &[&x], GradientOptions::default()).is_err());
    let first = Tensor::gradients(
        &[&y],
        &[&x],
        GradientOptions {
            seeds: Some(vec![Tensor::scalar(crate::C64::new(1.0, 1.0)).unwrap()]),
            create_graph: true,
        },
    )
    .unwrap()
    .remove(0)
    .unwrap();
    assert_eq!(
        first.to_vec::<crate::C64>().unwrap(),
        [crate::C64::new(6.0, -2.0)]
    );
    for create_graph in [false, true] {
        let second = Tensor::gradients(
            &[&first],
            &[&x],
            GradientOptions {
                seeds: Some(vec![Tensor::scalar(crate::C64::new(2.0, 3.0)).unwrap()]),
                create_graph,
            },
        )
        .unwrap()
        .remove(0)
        .unwrap();
        assert_eq!(
            second.to_vec::<crate::C64>().unwrap(),
            [crate::C64::new(10.0, -2.0)]
        );
        assert!(x.grad().is_none());
    }
    first
        .backward_with(crate::BackwardOptions {
            seed: Some(Tensor::scalar(crate::C64::new(2.0, 3.0)).unwrap()),
            retain: false,
        })
        .unwrap();
    assert_eq!(
        x.grad().unwrap().to_vec::<crate::C64>().unwrap(),
        [crate::C64::new(10.0, -2.0)]
    );
}

#[test]
fn functional_configuration_invariance() {
    let host = crate::CpuFeatures::detect();
    let mut baseline = None;
    for features in [
        crate::CpuFeatures::none(),
        host.with_avx2(false).with_avx512f(false),
        host.with_avx512f(false),
        host,
    ] {
        for workers in [1, 2] {
            let options = crate::CpuExecutionOptions::new().with_max_workers(workers);
            let runtime = crate::Runtime::builder()
                .cpu_features(features)
                .dispatch_trace_limit(256)
                .cpu_execution(options)
                .install(crate::BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();
            runtime.enter(|| {
                let x =
                    Tensor::from_iter((0..65537).map(|index| (index % 7) as f32 * 0.125), &[65537])
                        .unwrap()
                        .requires_grad(true)
                        .unwrap();
                let w = Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap();
                let z = x.mul(&w).unwrap().square().unwrap().sum().unwrap();
                let first = gradient(&z, &w, true);
                let second = gradient(&first, &w, false);
                let bits: Vec<_> = [first, second]
                    .iter()
                    .flat_map(|tensor| tensor.to_vec::<f32>().unwrap())
                    .map(f32::to_bits)
                    .collect();
                let paths = runtime.selected_paths();
                let name = if features.avx512f() {
                    "mul_cpu_avx512"
                } else if features.avx2() {
                    "mul_cpu_avx2"
                } else if features.sse2() {
                    "mul_cpu_sse"
                } else {
                    "mul_cpu_scalar"
                };
                assert!(
                    paths.iter().any(|path| path.name == name),
                    "expected {name}"
                );
                assert!(paths.iter().all(|path| path.workers() <= workers));
                if cfg!(feature = "parallel") && workers == 2 {
                    assert!(paths.iter().any(|path| path.workers() == 2));
                }
                if let Some(expected) = &baseline {
                    assert_eq!(&bits, expected);
                } else {
                    baseline = Some(bits);
                }
            });
        }
    }
}

#[test]
fn functional_half_broadcast_preserves_original_dtype() {
    for dtype in [&crate::F16_DTYPE, &crate::BF16_DTYPE] {
        let x = Tensor::scalar(2.0f32)
            .unwrap()
            .cast(dtype)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let z = x.expand(&[2, 3]).unwrap().square().unwrap().sum().unwrap();
        let first = gradient(&z, &x, true);
        let second = gradient(&first.sum().unwrap(), &x, false);
        assert_eq!(first.dtype().identity(), dtype.identity());
        assert_eq!(second.dtype().identity(), dtype.identity());
        assert_eq!(
            second
                .cast(&crate::F32_DTYPE)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [12.]
        );
    }
}
