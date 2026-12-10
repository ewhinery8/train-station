//! Singleton F64 repairs only zero signs; canonical nonzero and NaN bits stay intact.

use train_station::{BackwardOptions, Runtime, SliceRange, Tensor, no_grad};

use super::singleton_support::singleton_runtimes;

const INPUT_BITS: [u64; 17] = [
    0,
    0x8000_0000_0000_0000,
    1,
    0x8000_0000_0000_0001,
    0x0010_0000_0000_0000,
    0x8010_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0xbfe0_0000_0000_0000,
    0x3ff0_0000_0000_0001,
    0xbff0_0000_0000_0001,
    0x7fef_ffff_ffff_ffff,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_1234_5678_9abc,
    0xfff8_2345_6789_abcd,
    0x7ff0_3456_789a_bcde,
    0xfff0_4567_89ab_cdef,
];

const SEED_BITS: [u64; 11] = [
    0,
    0x8000_0000_0000_0000,
    0x3fd8_0000_0000_0000,
    0xbfd8_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0xbfe0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_9876_5432_1abc,
    0xfff8_8765_4321_abcd,
    0x7ff0_7654_321a_bcde,
];

fn tensor(values: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn input(values: &[f64], layout: usize) -> Tensor {
    match layout {
        0 => tensor(values, &[values.len()]),
        1 => {
            let stored: Vec<_> = std::iter::once(99.0)
                .chain(values.iter().copied())
                .collect();
            tensor(&stored, &[stored.len()])
                .slice(0, SliceRange::new(1, stored.len()))
                .unwrap()
        }
        2 => {
            let stored: Vec<_> = values.iter().flat_map(|&value| [99.0, value]).collect();
            tensor(&stored, &[values.len(), 2])
                .slice(1, SliceRange::new(1, 2))
                .unwrap()
                .squeeze(Some(1))
                .unwrap()
        }
        _ => tensor(&values[..1], &[1]).expand(&[values.len()]).unwrap(),
    }
}

fn canonical_weight_gradient(input: &Tensor, seed: &Tensor, shape: &[usize]) -> Vec<f64> {
    let _guard = no_grad();
    let cotangent = if shape.len() == 1 {
        seed.unsqueeze(-1).unwrap().unsqueeze(-2).unwrap()
    } else {
        seed.unsqueeze(-2).unwrap()
    };

    let product = input
        .unsqueeze(-2)
        .unwrap()
        .transpose(-1, -2)
        .unwrap()
        .matmul(&cotangent)
        .unwrap()
        .transpose(-1, -2)
        .unwrap();

    let canonical = if product.shape() == shape {
        product
    } else {
        product.sum_to_size(shape).unwrap()
    };

    canonical.to_vec::<f64>().unwrap()
}

#[test]
fn singleton_f64_zero_signs_and_canonical_nonzero_nan_bits_survive_layout_demand_and_isa() {
    for (runtime, isa, workers) in singleton_runtimes() {
        runtime.enter(|| {
            for prefix in 0..3 {
                for layout in 0..4 {
                    for vector in [false, true] {
                        for all_inputs in [false, true] {
                            for &seed_bits in &SEED_BITS {
                                check_case(
                                    &runtime,
                                    (prefix, layout, vector, all_inputs),
                                    seed_bits,
                                );
                            }
                        }
                    }
                }
            }
        });

        assert!(!runtime.selected_paths().is_empty(), "{isa:?}/{workers}");
    }
}

fn check_case(
    runtime: &Runtime,
    (prefix, layout, vector, all_inputs): (usize, usize, bool, bool),
    seed_bits: u64,
) {
    let logical: Vec<_> = INPUT_BITS
        .iter()
        .map(|&bits| f64::from_bits(if layout == 3 { seed_bits } else { bits }))
        .collect();

    let mut input = input(&logical, layout);
    for _ in 0..prefix {
        input = input.unsqueeze(0).unwrap();
    }
    let input = input.requires_grad(all_inputs).unwrap();

    let weight_shape = if vector {
        vec![logical.len()]
    } else {
        vec![SEED_BITS.len(), logical.len()]
    };

    let weight = tensor(&vec![1.0; weight_shape.iter().product()], &weight_shape)
        .requires_grad(true)
        .unwrap();
    let bias = tensor(&[0.0], &[]).requires_grad(all_inputs).unwrap();
    let output = input.linear(&weight, (!vector).then_some(&bias)).unwrap();

    let seeds = if vector {
        vec![f64::from_bits(seed_bits)]
    } else {
        SEED_BITS.map(f64::from_bits).to_vec()
    };
    let seed = tensor(&seeds, output.shape());
    let canonical = canonical_weight_gradient(&input, &seed, &weight_shape);

    let expected: Vec<_> = canonical
        .iter()
        .enumerate()
        .map(|(index, &canonical)| {
            if canonical == 0.0 {
                (logical[index % logical.len()] * seeds[index / logical.len()]).to_bits()
            } else {
                canonical.to_bits()
            }
        })
        .collect();

    runtime.clear_selected_paths();
    output
        .backward_with(BackwardOptions::new().with_seed(seed))
        .unwrap();

    let gradient = weight.grad().unwrap();
    assert_eq!(gradient.shape(), weight_shape);
    let actual: Vec<_> = gradient
        .to_vec::<f64>()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();

    assert_eq!(
        actual, expected,
        "prefix={prefix} layout={layout} vector={vector} all={all_inputs} seed={seed_bits:#x}"
    );

    assert_eq!(input.grad().is_some(), all_inputs);
    assert_eq!(bias.grad().is_some(), all_inputs && !vector);
    assert!(
        runtime
            .selected_paths()
            .iter()
            .any(|path| path.name == "adjoint_ternary_cpu")
    );
}

#[test]
fn singleton_f64_keeps_unit_empty_feature_and_empty_weight_axes() {
    for (runtime, _, _) in singleton_runtimes() {
        runtime.enter(|| {
            for shape in [&[1][..], &[1, 1], &[1, 1, 1], &[0], &[1, 0], &[1, 1, 0]] {
                for rows in [None, Some(0), Some(1)] {
                    let width = *shape.last().unwrap();
                    let weight_shape = rows.map_or_else(|| vec![width], |rows| vec![rows, width]);
                    let input = tensor(&vec![-0.0; width], shape);
                    let count = weight_shape.iter().product();

                    let weight = tensor(&vec![1.0; count], &weight_shape)
                        .requires_grad(true)
                        .unwrap();

                    let output = input.linear(&weight, None).unwrap();
                    let seed = tensor(&vec![0.375; output.numel()], output.shape());

                    output
                        .backward_with(BackwardOptions::new().with_seed(seed))
                        .unwrap();

                    let gradient = weight.grad().unwrap();
                    assert_eq!(gradient.shape(), weight_shape);
                    assert_eq!(
                        gradient
                            .to_vec::<f64>()
                            .unwrap()
                            .into_iter()
                            .map(f64::to_bits)
                            .collect::<Vec<_>>(),
                        vec![(-0.0f64).to_bits(); count]
                    );
                }
            }
        });
    }
}
