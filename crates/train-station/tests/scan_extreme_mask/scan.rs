//! Floating-point scans against the committed F32 ATen probe, plus integer shape coverage.
//! F32 carries use double precision and round every published element.
use train_station::{Bool, ErrorKind, Tensor};

use super::{
    INF, NAN, assert_probe, assert_tensor_probe, backward, float_tensor, leaf, matrix, refusal,
    runtimes,
};

mod shapes;

pub(super) const SCAN_INPUTS: [(&str, &[f32]); 10] = [
    ("cancel", &[1e8, 1.0, -1e8]),
    ("nonfinite", &[1.0, INF, -INF, 2.0]),
    ("nan", &[1.0, NAN, 2.0]),
    ("negzero", &[-0.0, -0.0, 0.0]),
    ("overflow", &[3e38, 3e38, -3e38, 1.0]),
    ("mulback", &[1e20, 1e20, 1e-20, 1e-20]),
    ("underflow", &[1e-30, 1e-30, 1e30, 1e30]),
    ("zero_inf", &[2.0, 0.0, INF, 3.0]),
    ("sub", &[1e-45, 1e-45, 3.0]),
    ("ones", &[1.5, -2.0, 0.5, 4.0]),
];

const GRADIENT_INPUTS: [(&str, [f32; 4]); 8] = [
    ("nozero", [1.5, -2.0, 0.5, 4.0]),
    ("first0", [0.0, 2.0, 3.0, 4.0]),
    ("mid0", [2.0, 0.0, 3.0, 4.0]),
    ("two0", [2.0, 0.0, 3.0, 0.0]),
    ("last0", [2.0, 3.0, 4.0, 0.0]),
    ("nonfin", [2.0, INF, 3.0, 4.0]),
    ("zinf", [0.0, INF, 3.0, 4.0]),
    ("nan", [2.0, NAN, 3.0, 4.0]),
];

const SEEDS: [(&str, [f32; 4]); 5] = [
    ("signed", [1.5, -2.0, 0.5, 4.0]),
    ("inf", [INF, 1.0, 1.0, 1.0]),
    ("nan", [1.0, NAN, 1.0, 1.0]),
    ("negzero", [-0.0, -0.0, -0.0, -0.0]),
    ("cancel", [1e8, 1.0, -1e8, 0.0]),
];

#[test]
fn forward_scans_equal_aten_on_ieee_and_range_rows() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in SCAN_INPUTS {
                let input = float_tensor(values, &[values.len()]);
                assert_tensor_probe(&format!("cumsum {name}"), &input.cumsum(0).unwrap());
                assert_tensor_probe(&format!("cumprod {name}"), &input.cumprod(0).unwrap());
            }
        });
    }
}

#[test]
fn gradients_equal_aten_for_every_zero_count_and_seed_class() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in GRADIENT_INPUTS {
                for (seed_name, seed) in SEEDS {
                    let sum_input = leaf(&values, &[4]);
                    backward(&sum_input.cumsum(0).unwrap(), &seed);
                    assert_probe(
                        &format!("cumsum grad {name} seed {seed_name}"),
                        &sum_input.grad().unwrap().to_vec::<f32>().unwrap(),
                    );

                    let product_input = leaf(&values, &[4]);
                    backward(&product_input.cumprod(0).unwrap(), &seed);
                    assert_probe(
                        &format!("cumprod grad {name} seed {seed_name}"),
                        &product_input.grad().unwrap().to_vec::<f32>().unwrap(),
                    );
                }
            }
        });
    }
}

/// The original two-zero search and separate reverse/forward sums fix the rounding order.
fn original_cumprod_gradient(input: &[f32], seed: &[f32]) -> Vec<f32> {
    let mut product = 1.0f64;
    let output: Vec<f32> = input
        .iter()
        .map(|&value| {
            product *= f64::from(value);
            product as f32
        })
        .collect();

    let mut zeros = input
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| (value == 0.0).then_some(index));
    let first = zeros.next().unwrap_or(input.len());
    let second = zeros.next().unwrap_or(input.len());

    let mut gradient = vec![0.0; input.len()];
    let mut suffix = 0.0f64;

    for index in (0..first).rev() {
        suffix += f64::from(seed[index] * output[index]);
        gradient[index] = (suffix as f32) / input[index];
    }

    if first < input.len() {
        let mut running = if first == 0 { 1.0 } else { output[first - 1] };
        let mut total = 0.0f64;

        for index in first..second {
            if index > first {
                running *= input[index];
            }
            total += f64::from(seed[index] * running);
        }
        gradient[first] = total as f32;
    }

    gradient
}

#[test]
fn zero_search_preserves_every_gradient_bit_and_initializes_the_tail() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for extent in [0usize, 1, 2, 7, 65, 1025] {
                for first in [extent, 0, extent / 2, extent.saturating_sub(1)] {
                    for second in [extent, extent / 2, extent.saturating_sub(1)] {
                        if second < extent && second <= first {
                            continue;
                        }

                        let mut values: Vec<f32> = (0..extent)
                            .map(|index| [1.25, -0.75, 0.5, -2.0, 0.125][index % 5])
                            .collect();
                        if first < extent {
                            values[first] = -0.0;
                        }
                        if second < extent {
                            values[second] = 0.0;
                        }

                        for (exceptional, input_exceptional) in [
                            (1.5, 1.25),
                            (-0.0, 1.25),
                            (INF, 1.25),
                            (-INF, 1.25),
                            (NAN, 1.25),
                            (1.5, INF),
                            (NAN, NAN),
                        ] {
                            let mut values = values.clone();
                            let exceptional_index = extent / 3;

                            if exceptional_index < extent
                                && exceptional_index != first
                                && exceptional_index != second
                            {
                                values[exceptional_index] = input_exceptional;
                            }

                            let seed: Vec<f32> = (0..extent)
                                .map(|index| {
                                    if index % 3 == 0 {
                                        exceptional
                                    } else {
                                        (index % 7) as f32 * 0.25 - 0.75
                                    }
                                })
                                .collect();

                            let input = leaf(&values, &[extent]);
                            backward(&input.cumprod(0).unwrap(), &seed);
                            let gradient = input.grad().unwrap().to_vec::<f32>().unwrap();
                            let expected = original_cumprod_gradient(&values, &seed);

                            for (index, (actual, expected)) in
                                gradient.iter().zip(&expected).enumerate()
                            {
                                assert_eq!(
                                    actual.to_bits(),
                                    expected.to_bits(),
                                    "extent {extent}, zeros {first}/{second}, seed {exceptional}, lane {index}"
                                );
                            }
                        }
                    }
                }
            }
        });
    }
}

#[test]
fn zero_positions_match_the_independent_product_derivative() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for first in 0..=9 {
                for second in first..=9 {
                    let values: Vec<f32> = (0..9)
                        .map(|index| {
                            if index == first || index == second {
                                0.0
                            } else {
                                [1.0, -2.0, 0.5][index % 3]
                            }
                        })
                        .collect();

                    let seed: Vec<f32> = (0..9).map(|index| index as f32 * 0.25 - 1.0).collect();
                    let input = leaf(&values, &[9]);
                    backward(&input.cumprod(0).unwrap(), &seed);
                    let gradient = input.grad().unwrap().to_vec::<f32>().unwrap();

                    for (slot, actual) in gradient.iter().enumerate() {
                        // Differentiate each prefix product by omitting this factor, without
                        // using the saved output, division, a zero search or the suffix recurrence.
                        let exact: f64 = (slot..9)
                            .map(|end| {
                                f64::from(seed[end])
                                    * (0..=end)
                                        .filter(|&index| index != slot)
                                        .map(|index| f64::from(values[index]))
                                        .product::<f64>()
                            })
                            .sum();

                        assert_eq!(
                            f64::from(*actual),
                            exact,
                            "zeros {first}/{second}, lane {slot}"
                        );
                    }
                }
            }
        });
    }
}

#[test]
fn saved_scan_snapshots_survive_updates_and_release_after_backward() {
    for runtime in runtimes() {
        runtime.enter(|| {
            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);

            {
                let input = leaf(&[2.0, 0.0, 3.0, 4.0], &[4]);
                let factor = float_tensor(&[1.0], &[]);
                let mut operand = input.mul(&factor).unwrap();
                let mut output = operand.cumprod(0).unwrap();
                let saved_output = output.clone();
                assert_eq!(output.to_vec::<f32>().unwrap(), [2.0, 0.0, 0.0, 0.0]);

                // Rebinding either handle must preserve the generations saved for cumprod VJP.
                let scale = float_tensor(&[2.0], &[]);
                operand.mul_(&scale).unwrap();
                output.mul_(&scale).unwrap();
                assert_eq!(operand.to_vec::<f32>().unwrap(), [4.0, 0.0, 6.0, 8.0]);
                assert_eq!(output.to_vec::<f32>().unwrap(), [4.0, 0.0, 0.0, 0.0]);
                drop(operand);
                drop(output);

                backward(&saved_output, &[1.0, -2.0, 0.5, 4.0]);
                // Omitting the zero factor gives 2*(-2 + 3*0.5 + 3*4*4) = 95.
                assert_eq!(
                    input.grad().unwrap().to_vec::<f32>().unwrap(),
                    [1.0, 95.0, 0.0, 0.0]
                );
                assert_eq!(saved_output.to_vec::<f32>().unwrap(), [2.0, 0.0, 0.0, 0.0]);
            }

            assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
        });
    }
}

#[test]
fn axes_rank_zero_and_empty_extents_follow_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for dim in [0isize, 1, -1, -2] {
                assert_tensor_probe(
                    &format!("cumsum m dim {dim}"),
                    &matrix().cumsum(dim).unwrap(),
                );
                assert_tensor_probe(
                    &format!("cumprod m dim {dim}"),
                    &matrix().cumprod(dim).unwrap(),
                );
            }

            let scalar = Tensor::from_iter([3.5f32], &[]).unwrap();
            for dim in [0, -1] {
                assert_tensor_probe(
                    &format!("cumsum rank0 dim{dim}"),
                    &scalar.cumsum(dim).unwrap(),
                );
            }

            assert_tensor_probe("cumprod rank0 dim0", &scalar.cumprod(0).unwrap());
            assert_eq!(scalar.cumsum(0).unwrap().shape(), &[] as &[usize]);
            assert_eq!(refusal(scalar.cumsum(1)), ErrorKind::Index);
            assert_eq!(refusal(matrix().cumsum(2)), ErrorKind::Index);
            assert_eq!(refusal(matrix().cumsum(-3)), ErrorKind::Index);
            assert_eq!(refusal(matrix().cumprod(2)), ErrorKind::Index);

            let rows = Tensor::zeros(&[2, 0]).unwrap().cumsum(1).unwrap();
            assert_eq!(rows.shape(), &[2, 0]);
            let columns = Tensor::zeros(&[0, 3]).unwrap().cumprod(1).unwrap();
            assert_eq!(columns.shape(), &[0, 3]);

            assert_eq!(
                refusal(Tensor::zeros(&[0, 0]).unwrap().cumsum(5)),
                ErrorKind::Index
            );
        });
    }
}

/// `cumsum`/`cumprod` along `axis` of a row-major tensor, each row folded in F64 and rounded per element.
pub(super) fn expected_scan(
    (values, shape): (&[f32], &[usize]),
    axis: usize,
    product: bool,
) -> Vec<f32> {
    let inner: usize = shape[axis + 1..].iter().product();
    let extent = shape[axis];
    let mut out = vec![0.0f32; values.len()];

    for start in 0..values.len() {
        if !(start / inner).is_multiple_of(extent) {
            continue;
        }

        let mut accumulator = if product { 1.0f64 } else { 0.0 };

        for step in 0..extent {
            let index = start + step * inner;
            let value = f64::from(values[index]);

            accumulator = if product {
                accumulator * value
            } else {
                accumulator + value
            };

            out[index] = accumulator as f32;
        }
    }

    out
}

#[test]
fn views_and_high_rank_scan_in_logical_order_for_every_axis() {
    let shape = [2usize, 3, 2, 2, 3, 2, 2, 1, 2];
    let count: usize = shape.iter().product();

    // Quarter steps and a few factors of two keep both scans inside the F32 range and exact.
    let values: Vec<f32> = (0..count)
        .map(|index| ((index * 5 + 3) % 13) as f32 * 0.25 - 1.5)
        .collect();
    let factors: Vec<f32> = (0..count)
        .map(|index| match index % 7 {
            0 => 2.0,
            1 => 0.5,
            3 => -1.0,
            _ => 1.0,
        })
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            let sums = float_tensor(&values, &shape);
            let products = float_tensor(&factors, &shape);

            for axis in 0..shape.len() {
                let negative = axis as isize - shape.len() as isize;
                assert_eq!(
                    sums.cumsum(negative).unwrap().to_vec::<f32>().unwrap(),
                    expected_scan((&values, &shape), axis, false)
                );
                assert_eq!(
                    products
                        .cumprod(axis as isize)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap(),
                    expected_scan((&factors, &shape), axis, true)
                );
            }

            // A transposed view scans its logical rows, not the stored ones.
            let base = float_tensor(&values[..24], &[4, 6]);
            let view = base.transpose(0, 1).unwrap();
            let transposed: Vec<f32> = (0..24)
                .map(|flat| values[(flat % 4) * 6 + flat / 4])
                .collect();
            assert_eq!(
                view.cumsum(1).unwrap().to_vec::<f32>().unwrap(),
                expected_scan((&transposed, &[6, 4]), 1, false)
            );

            let row = float_tensor(&[1.0, 2.0, 3.0], &[1, 3]);
            let wide = row.expand(&[4, 3]).unwrap();
            assert_probe_free(
                &wide.cumprod(0).unwrap(),
                &[
                    1.0, 2.0, 3.0, 1.0, 4.0, 9.0, 1.0, 8.0, 27.0, 1.0, 16.0, 81.0,
                ],
            );
        });
    }
}

fn assert_probe_free(actual: &Tensor, expected: &[f32]) {
    assert_eq!(actual.to_vec::<f32>().unwrap(), expected);
}

#[test]
fn a_strided_expanded_input_receives_its_scan_gradient_at_the_stored_leaf() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let input = leaf(&[1.0, 2.0, 3.0], &[1, 3]);
            let expanded = input.expand(&[2, 3]).unwrap();

            backward(
                &expanded.cumsum(1).unwrap(),
                &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            );

            // Reverse cumsum of each seed row [1,1,1] and [2,2,2] summed over the two rows.
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![9.0, 6.0, 3.0]
            );

            let matrix = leaf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
            let view = matrix.transpose(0, 1).unwrap();

            backward(&view.cumprod(0).unwrap(), &[1.0; 6]);

            // Dimension 0 of the view runs along each stored row: for [x0, x1, x2] the gradient of
            // the three prefix products with unit seeds is [1 + x1 + x1x2, x0 + x0x2, x0x1].
            assert_eq!(
                matrix.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![9.0, 4.0, 2.0, 36.0, 28.0, 20.0]
            );
        });
    }
}

#[test]
fn i64_and_f64_scans_preserve_dtype_and_prefix_values() {
    for runtime in runtimes() {
        runtime.enter(|| {
            macro_rules! promoted {
                ($($element:ty),* $(,)?) => {$(
                    shapes::check_integer_shapes::<$element, i64>(0, 1);
                )*};
            }
            promoted!(i8, u8, i16, u16, i32, u32, i64, u64);
            shapes::check_integer_shapes::<Bool, i64>(Bool(0), Bool(1));
            shapes::check_integer_shapes::<i128, i128>(0, 1);
            shapes::check_integer_shapes::<u128, u128>(0, 1);

            let integer = Tensor::from_slice(&[1i64, 2, 3]).unwrap();
            assert_eq!(
                integer.cumsum(0).unwrap().to_vec::<i64>().unwrap(),
                [1, 3, 6]
            );
            assert_eq!(
                integer.cumprod(0).unwrap().to_vec::<i64>().unwrap(),
                [1, 2, 6]
            );

            let wide = Tensor::from_slice(&[1.0f64, 2.0]).unwrap();
            assert_eq!(wide.cumsum(0).unwrap().to_vec::<f64>().unwrap(), [1.0, 3.0]);
            assert_eq!(
                wide.cumprod(0).unwrap().to_vec::<f64>().unwrap(),
                [1.0, 2.0]
            );
        });
    }
}
