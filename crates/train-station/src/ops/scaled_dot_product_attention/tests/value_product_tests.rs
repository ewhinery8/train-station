//! Native stage regression and independent two-product arithmetic at the private boundary.

use super::super::value_product::{ValueProduct, product};
use crate::{
    AttentionOptions, BackwardOptions, BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures,
    CpuThreading, GradientOptions, Runtime, SliceRange, Tensor,
};

fn tensor(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect()
}

fn configuration_cases(mut check: impl FnMut()) {
    for workers in [None, Some(1), Some(2), Some(4)] {
        for features in [
            CpuFeatures::NONE,
            CpuFeatures::ALL.with_avx2(false).with_avx512f(false),
            CpuFeatures::ALL.with_avx512f(false),
            CpuFeatures::ALL,
        ] {
            let execution = workers.map_or_else(CpuExecutionOptions::new, |workers| {
                CpuExecutionOptions::new().with_max_workers(workers)
            });

            let runtime = Runtime::builder()
                .cpu_features(features)
                .cpu_execution(execution)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(&mut check);
        }
    }

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(check);
}

fn laid_out(values: &[f64], shape: &[usize], layout: usize) -> Tensor {
    match layout {
        0 => tensor(values, shape),
        1 => {
            let mut padded = vec![37.0; shape[0] * (shape[1] + 1)];

            for row in 0..shape[0] {
                padded[row * (shape[1] + 1) + 1..(row + 1) * (shape[1] + 1)]
                    .copy_from_slice(&values[row * shape[1]..(row + 1) * shape[1]]);
            }

            tensor(&padded, &[shape[0], shape[1] + 1])
                .slice(1, SliceRange::new(1, shape[1] + 1))
                .unwrap()
        }
        _ => {
            let transposed: Vec<_> = (0..shape[1])
                .flat_map(|column| (0..shape[0]).map(move |row| values[row * shape[1] + column]))
                .collect();
            tensor(&transposed, &[shape[1], shape[0]])
                .transpose(0, 1)
                .unwrap()
        }
    }
}

#[test]
fn native_subnormal_probability_stage_and_query_key_zero_signs_are_preserved() {
    configuration_cases(|| {
        for layout in 0..3 {
            let query = laid_out(&[-0.5, -0.375, -0.25, -0.125], &[2, 2], layout)
                .requires_grad(true)
                .unwrap();
            let key = laid_out(&[-0.125, 0.0, 0.125, 0.25, 0.375, 0.5], &[3, 2], layout)
                .requires_grad(true)
                .unwrap();
            let value = laid_out(
                &(1..=6).map(f64::from_bits).collect::<Vec<_>>(),
                &[3, 2],
                layout,
            )
            .requires_grad(true)
            .unwrap();
            let seed = laid_out(&[-1.0, 0.25, 0.5, -0.75], &[2, 2], layout);
            let probability = tensor(&[0.25; 6], &[2, 3]).requires_grad(true).unwrap();
            let stage = product(&probability, &value, false).unwrap();

            let partials = Tensor::gradients(
                &[&stage],
                &[&probability, &value],
                GradientOptions {
                    seeds: Some(vec![seed.clone()]),
                    create_graph: false,
                },
            )
            .unwrap();

            assert_eq!(
                bits(partials[0].as_ref().unwrap()),
                [
                    0x8000_0000_0000_0001,
                    0x8000_0000_0000_0002,
                    0x8000_0000_0000_0003,
                    0x8000_0000_0000_0002,
                    0x8000_0000_0000_0001,
                    0x8000_0000_0000_0002,
                ]
            );
            assert_eq!(
                bits(partials[1].as_ref().unwrap()),
                bits(&probability.transpose(0, 1).unwrap().matmul(&seed).unwrap())
            );

            let ordinary = seed.matmul(&value.transpose(0, 1).unwrap()).unwrap();
            assert_eq!(
                bits(&ordinary),
                [
                    0x8000_0000_0000_0000,
                    0x8000_0000_0000_0002,
                    0x8000_0000_0000_0004,
                    0x8000_0000_0000_0002,
                    0x8000_0000_0000_0001,
                    0x8000_0000_0000_0002,
                ]
            );

            let output = query
                .scaled_dot_product_attention_with(
                    &key,
                    &value,
                    None,
                    AttentionOptions::new().with_scale(Some(0.5)),
                )
                .unwrap();

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            assert_eq!(bits(&query.grad().unwrap()), [0; 4]);
            assert_eq!(bits(&key.grad().unwrap()), [0; 6]);
        }
    });
}

#[test]
fn all_small_shapes_match_separately_rounded_products_for_classes_and_layouts() {
    configuration_cases(|| {
        for rows in [2, 3] {
            for keys in [2, 3] {
                for layout in 0..3 {
                    for values in [
                        vec![
                            f64::from_bits(1),
                            f64::from_bits(2),
                            -f64::from_bits(3),
                            f64::from_bits(4),
                            f64::from_bits(5),
                            -f64::from_bits(6),
                        ],
                        vec![0.0, -0.0, -0.0, 0.0, -0.0, -0.0],
                        vec![0.5, -1.25, f64::MIN_POSITIVE, -f64::MIN_POSITIVE, 2.0, -3.0],
                        vec![
                            f64::INFINITY,
                            0.0,
                            f64::NEG_INFINITY,
                            1.0,
                            f64::from_bits(0xfff8_0000_0000_0042),
                            2.0,
                        ],
                    ] {
                        let value = laid_out(&values[..keys * 2], &[keys, 2], layout)
                            .requires_grad(true)
                            .unwrap();
                        let probability = tensor(&vec![0.5; rows * keys], &[rows, keys])
                            .requires_grad(true)
                            .unwrap();
                        let seed_values = [-1.0, 0.25, 0.5, -0.75, -0.0, 0.0];
                        let seed = laid_out(&seed_values[..rows * 2], &[rows, 2], layout);

                        let output = product(&probability, &value, false).unwrap();
                        assert_eq!(bits(&output), bits(&probability.matmul(&value).unwrap()));

                        let gradient = Tensor::gradients(
                            &[&output],
                            &[&probability],
                            GradientOptions {
                                seeds: Some(vec![seed]),
                                create_graph: false,
                            },
                        )
                        .unwrap()
                        .remove(0)
                        .unwrap();

                        let expected: Vec<_> = (0..rows)
                            .flat_map(|row| {
                                let values = &values;
                                (0..keys).map(move |key| {
                                    canonical_add(
                                        canonical_add(
                                            0.0,
                                            canonical_mul(seed_values[row * 2], values[key * 2]),
                                        ),
                                        canonical_mul(
                                            seed_values[row * 2 + 1],
                                            values[key * 2 + 1],
                                        ),
                                    )
                                    .to_bits()
                                })
                            })
                            .collect();

                        assert_eq!(bits(&gradient), expected);
                    }
                }
            }
        }
    });
}

fn canonical_mul(left: f64, right: f64) -> f64 {
    canonical_nan(left, right, left * right)
}

fn canonical_add(left: f64, right: f64) -> f64 {
    canonical_nan(left, right, left + right)
}

fn canonical_nan(left: f64, right: f64, result: f64) -> f64 {
    if left.is_nan() {
        f64::from_bits(left.to_bits() | 0x0008_0000_0000_0000)
    } else if right.is_nan() {
        f64::from_bits(right.to_bits() | 0x0008_0000_0000_0000)
    } else if result.is_nan() {
        f64::from_bits(0xfff8_0000_0000_0000)
    } else {
        result
    }
}

#[test]
fn requested_retained_and_higher_order_partials_preserve_the_two_product_graph() {
    let probability = tensor(&[0.25; 6], &[2, 3]).requires_grad(true).unwrap();
    let value = tensor(&[0.5, -1.0, 1.5, 2.0, -0.25, 0.75], &[3, 2])
        .requires_grad(true)
        .unwrap();
    let seed = tensor(&[-1.0, 0.25, 0.5, -0.75], &[2, 2]);

    let output = product(&probability, &value, false).unwrap();
    output.retain_grad().unwrap();
    let mut expected = None;
    for create_graph in [false, true] {
        for requested in [vec![&probability], vec![&value], vec![&probability, &value]] {
            let gradients = Tensor::gradients(
                &[&output],
                &requested,
                GradientOptions {
                    seeds: Some(vec![seed.clone()]),
                    create_graph,
                },
            )
            .unwrap();
            for (input, gradient) in requested.iter().zip(gradients) {
                let gradient = gradient.unwrap();
                if std::ptr::eq(*input, &probability) {
                    match &expected {
                        None => expected = Some(bits(&gradient)),
                        Some(expected) => assert_eq!(&bits(&gradient), expected),
                    }
                    if create_graph {
                        let mixed = Tensor::gradients(
                            &[&gradient.sum().unwrap()],
                            &[&value],
                            GradientOptions::default(),
                        )
                        .unwrap();
                        assert_eq!(
                            mixed[0].as_ref().unwrap().to_vec::<f64>().unwrap(),
                            [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
                        );
                    }
                } else {
                    assert_eq!(
                        bits(&gradient),
                        bits(&probability.transpose(0, 1).unwrap().matmul(&seed).unwrap())
                    );
                    if create_graph {
                        let mixed = Tensor::gradients(
                            &[&gradient.sum().unwrap()],
                            &[&probability],
                            GradientOptions::default(),
                        )
                        .unwrap();
                        assert_eq!(
                            mixed[0].as_ref().unwrap().to_vec::<f64>().unwrap(),
                            [-0.75, -0.75, -0.75, -0.25, -0.25, -0.25]
                        );
                    }
                }
            }
        }
    }

    output
        .backward_with(BackwardOptions {
            seed: Some(seed.clone()),
            retain: true,
        })
        .unwrap();
    assert_eq!(bits(&output.grad().unwrap()), bits(&seed));
    assert_eq!(bits(&probability.grad().unwrap()), expected.unwrap());
}

#[test]
fn shape_neighbors_retain_the_standalone_matmul_derivative() {
    for (rows, keys, width) in [
        (1, 3, 2),
        (2, 1, 2),
        (4, 3, 2),
        (3, 4, 2),
        (7, 7, 2),
        (2, 3, 1),
        (2, 3, 3),
    ] {
        let probability = tensor(&vec![0.5; rows * keys], &[rows, keys])
            .requires_grad(true)
            .unwrap();
        let value = tensor(
            &(1..=keys * width)
                .map(|index| f64::from_bits(index as u64))
                .collect::<Vec<_>>(),
            &[keys, width],
        );
        let seed = tensor(
            &(0..rows * width)
                .map(|index| [-1.0, 0.25, 0.5, -0.75][index % 4])
                .collect::<Vec<_>>(),
            &[rows, width],
        );

        let output = product(&probability, &value, false).unwrap();
        let gradient = Tensor::gradients(
            &[&output],
            &[&probability],
            GradientOptions {
                seeds: Some(vec![seed.clone()]),
                create_graph: false,
            },
        )
        .unwrap()
        .remove(0)
        .unwrap();

        assert_eq!(
            bits(&gradient),
            bits(&seed.matmul(&value.transpose(0, 1).unwrap()).unwrap())
        );
        assert!(probability.apply_inputs(ValueProduct, &[&value]).is_err());
    }

    let probability = tensor(&[0.5; 6], &[1, 2, 3]).requires_grad(true).unwrap();
    let value = tensor(&(1..=6).map(f64::from_bits).collect::<Vec<_>>(), &[1, 3, 2]);
    let seed = tensor(&[-1.0, 0.25, 0.5, -0.75], &[1, 2, 2]);

    let output = product(&probability, &value, false).unwrap();
    let gradient = Tensor::gradients(
        &[&output],
        &[&probability],
        GradientOptions {
            seeds: Some(vec![seed.clone()]),
            create_graph: false,
        },
    )
    .unwrap()
    .remove(0)
    .unwrap();

    assert_eq!(
        bits(&gradient),
        bits(&seed.bmm(&value.transpose(-1, -2).unwrap()).unwrap())
    );
}

fn attention_gradients(scale: f64, value: f64, demand: u8) -> [Option<Vec<u64>>; 3] {
    let operands = [
        tensor(&[-0.5, -0.375, -0.25, -0.125], &[2, 2]),
        tensor(&[-0.125, 0.0, 0.125, 0.25, 0.375, 0.5], &[3, 2]),
        tensor(&[value; 6], &[3, 2]),
    ];

    let operands: Vec<_> = operands
        .into_iter()
        .enumerate()
        .map(|(ordinal, input)| input.requires_grad(demand & (1 << ordinal) != 0).unwrap())
        .collect();

    let output = operands[0]
        .scaled_dot_product_attention_with(
            &operands[1],
            &operands[2],
            None,
            AttentionOptions::new().with_scale(Some(scale)),
        )
        .unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(tensor(&[-1.0, 0.25, 0.5, -0.75], &[2, 2])),
            retain: false,
        })
        .unwrap();

    std::array::from_fn(|ordinal| operands[ordinal].grad().as_ref().map(bits))
}

#[test]
fn positive_negative_and_zero_scales_keep_query_key_value_only_demands_exact() {
    for scale in [0.5, -0.5, 0.0, -0.0] {
        for value in [f64::from_bits(1), -f64::from_bits(2), 0.0, -0.0, 0.75] {
            let all = attention_gradients(scale, value, 7);
            for ordinal in 0..3 {
                let single = attention_gradients(scale, value, 1 << ordinal);
                for slot in 0..3 {
                    if slot == ordinal {
                        assert_eq!(single[slot], all[slot]);
                    } else {
                        assert!(single[slot].is_none());
                    }
                }
            }
        }
    }
}

#[test]
fn zero_stride_views_reduce_the_seeded_partials_into_their_original_leaves() {
    configuration_cases(|| {
        for rows in [2, 3] {
            for keys in [2, 3] {
                let probability_base = tensor(&[0.25, 0.5, 0.75][..rows], &[rows, 1])
                    .requires_grad(true)
                    .unwrap();
                let value_base = tensor(&[0.5, -1.25], &[1, 2]).requires_grad(true).unwrap();
                let probability = probability_base.expand(&[rows, keys]).unwrap();
                let value = value_base.expand(&[keys, 2]).unwrap();

                let output = product(&probability, &value, false).unwrap();
                output
                    .backward_with(BackwardOptions {
                        seed: Some(tensor(
                            &[-1.0, 0.25, 0.5, -0.75, -0.0, 0.0][..rows * 2],
                            &[rows, 2],
                        )),
                        retain: false,
                    })
                    .unwrap();

                let expected: Vec<_> = [-0.8125, 1.1875, 0.0][..rows]
                    .iter()
                    .map(|value| (value * keys as f64).to_bits())
                    .collect();
                assert_eq!(bits(&probability_base.grad().unwrap()), expected);
                assert_eq!(
                    bits(&value_base.grad().unwrap()),
                    [0.0f64.to_bits(), (-0.3125 * keys as f64).to_bits()]
                );
            }
        }
    });
}
