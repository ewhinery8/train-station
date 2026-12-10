//! A single-element operand read at its original value, its cotangents and its higher-order node.

use train_station::{
    BF16_DTYPE, BackwardOptions, F16_DTYPE, F32_DTYPE, F64_DTYPE, GradientOptions, Tensor,
};

use crate::support::{HALVES, dtype_of, round, tensor, values};

/// `mul` and true `div` read a single-element second operand's original value (ATen's
/// `original_scalar_value`); `add`, `sub` and a first operand read the converted one.
#[test]
fn a_single_element_second_operand_of_mul_and_div_keeps_its_original_value() {
    let dividends = [4098.0f32, 3.0, -7.5, 0.0];
    for half in HALVES {
        let vector = tensor(&dividends, &[4], half);
        let converted = round(2049.0, half);
        assert_ne!(converted, 2049.0);

        let operands = [
            Tensor::scalar(2049i32).unwrap(),
            Tensor::from_slice(&[2049i32]).unwrap(),
            Tensor::from_slice(&[2049i32])
                .unwrap()
                .reshape(&[1, 1])
                .unwrap(),
            Tensor::from_slice(&[2049i32])
                .unwrap()
                .expand(&[4])
                .unwrap(),
            tensor(&[2049.0], &[], &F32_DTYPE),
            tensor(&[2049.0], &[], &F64_DTYPE),
        ];

        for operand in &operands {
            let product = vector.mul(operand).unwrap();
            assert_eq!(product.dtype().identity(), half.identity());

            let wanted: Vec<f32> = dividends
                .iter()
                .map(|&value| round(round(value, half) * 2049.0, half))
                .collect();
            assert_eq!(values(&product), wanted);

            let quotient = vector.div(operand).unwrap();
            let wanted: Vec<f32> = dividends
                .iter()
                .map(|&value| round(round(value, half) / 2049.0, half))
                .collect();
            assert_eq!(values(&quotient), wanted);

            let sum = vector.add(operand).unwrap();
            let wanted: Vec<f32> = dividends
                .iter()
                .map(|&value| round(round(value, half) + converted, half))
                .collect();
            assert_eq!(values(&sum), wanted);
        }

        // The first operand and a vector second operand read the converted value.
        let scalar = Tensor::scalar(2049i32).unwrap();
        let wanted: Vec<f32> = dividends
            .iter()
            .map(|&value| round(converted * round(value, half), half))
            .collect();
        assert_eq!(values(&scalar.mul(&vector).unwrap()), wanted);

        // The other half format keeps its own value beside a dimensioned half.
        let other = if half.identity() == F16_DTYPE.identity() {
            &BF16_DTYPE
        } else {
            &F16_DTYPE
        };
        let narrow = tensor(&[1.1], &[], other);
        let factor = values(&narrow.cast(&F32_DTYPE).unwrap())[0];
        let wanted: Vec<f32> = dividends
            .iter()
            .map(|&value| round(round(value, half) * factor, half))
            .collect();
        assert_eq!(values(&vector.mul(&narrow).unwrap()), wanted);

        // Calls that do not leave the half keep their result dtype.
        let wide = tensor(&[2.0; 4], &[4], &F32_DTYPE);
        assert_eq!(dtype_of(&vector.mul(&wide).unwrap()), "f32");
    }
}

/// `div_floor` reads a single-element divisor of another dtype at its original value (ATen's
/// `original_scalar_value`): the F32 floor quotient of the widened dividend and the original,
/// narrowed once. The half-rounded divisor gives another result for these operands, and every
/// requested gradient is a present zero in its operand's dtype and shape.
#[test]
fn a_single_element_divisor_of_div_floor_keeps_its_original_value() {
    let dividends: Vec<f32> = (1..=200).map(|value| value as f32 * 0.5).collect();
    for half in HALVES {
        let vector = tensor(&dividends, &[200], half);
        let wide = vector.cast(&F32_DTYPE).unwrap();

        let operands = [
            (tensor(&[0.1], &[], &F32_DTYPE), 0.1),
            (tensor(&[0.1], &[], &F64_DTYPE), 0.1),
            (
                Tensor::from_slice(&[7i32]).unwrap().expand(&[200]).unwrap(),
                7.0,
            ),
        ];

        let rounded = tensor(&[0.1], &[], half);
        let from_rounded = values(&vector.div_floor(&rounded).unwrap());

        for (index, (operand, value)) in operands.iter().enumerate() {
            let result = vector.div_floor(operand).unwrap();
            assert_eq!(result.dtype().identity(), half.identity());
            let original = tensor(&[*value], &[], &F32_DTYPE);
            let wanted = values(&wide.div_floor(&original).unwrap().cast(half).unwrap());
            assert_eq!(values(&result), wanted, "operand {index}");

            // The BF16 narrowing hides the difference of these operands; F16 shows it.
            if index < 2 && half.identity() == F16_DTYPE.identity() {
                assert_ne!(values(&result), from_rounded, "operand {index}");
            }
        }

        // A dimensioned float or the other half beside a dimensioned half promotes instead.
        let promoted = vector
            .div_floor(&tensor(&[0.1; 200], &[200], &F32_DTYPE))
            .unwrap();
        assert_eq!(dtype_of(&promoted), "f32");

        let dividend = tensor(&[5.5, -7.0, 3.0], &[3], half)
            .requires_grad(true)
            .unwrap();
        let divisor = tensor(&[0.3], &[], &F32_DTYPE).requires_grad(true).unwrap();
        let output = dividend.div_floor(&divisor).unwrap();

        output
            .backward_with(BackwardOptions::new().with_seed(tensor(
                &[f32::NAN, 1.0, -2.0],
                &[3],
                half,
            )))
            .unwrap();

        let (first, second) = (dividend.grad().unwrap(), divisor.grad().unwrap());
        assert_eq!(first.dtype().identity(), half.identity());
        assert_eq!(second.dtype().identity(), F32_DTYPE.identity());
        assert_eq!((first.shape(), second.shape()), (&[3][..], &[][..]));
        assert!(values(&first).iter().all(|value| value.to_bits() == 0));
        assert!(values(&second).iter().all(|value| value.to_bits() == 0));
    }
}

/// The cotangent of a half over an original single-element operand rounds the F32 product or
/// quotient of the seed once to the half; the operand keeps its dtype.
#[test]
fn the_original_scalar_cotangents_keep_the_half_dtype_and_the_operand_dtype() {
    let seed_values = [1.5f32, -2.0, 0.75, 3.0];
    for half in HALVES {
        for divide in [false, true] {
            let vector = tensor(&[1.0, 2.0, 3.0, 4.0], &[4], half)
                .requires_grad(true)
                .unwrap();
            let factor = tensor(&[2049.0], &[], &F32_DTYPE)
                .requires_grad(true)
                .unwrap();
            let output = if divide {
                vector.div(&factor)
            } else {
                vector.mul(&factor)
            }
            .unwrap();
            output
                .backward_with(BackwardOptions::new().with_seed(tensor(&seed_values, &[4], half)))
                .unwrap();

            let gradient = vector.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), half.identity());
            let wanted: Vec<f32> = seed_values
                .iter()
                .map(|&seed| round(if divide { seed / 2049.0 } else { seed * 2049.0 }, half))
                .collect();
            assert_eq!(values(&gradient), wanted);

            let other = factor.grad().unwrap();
            assert_eq!(other.dtype().identity(), F32_DTYPE.identity());
            assert_eq!(other.shape(), &[] as &[usize]);
        }
    }
}

/// The factor's cotangent follows ATen's `mul_tensor_backward` and `div_tensor_other_backward`:
/// every seed product rounds to the half, the half sum rounds once, and the factor gets its own
/// dtype. An F32 sum of F32 products gives 26.84133 for the `mul` case below, not 26.84375.
#[test]
fn the_factor_cotangent_rounds_each_product_to_the_half_before_the_reduction() {
    let vector_values = [1.1f32, 2.3, 3.7, 4.9, -5.3, 6.1];
    let seed_values = [1.3f32, -2.7, 0.35, 3.1, -0.9, 1.7];
    let factor_value = 3.3f32;
    for half in HALVES {
        for divide in [false, true] {
            let vector = tensor(&vector_values, &[6], half)
                .requires_grad(true)
                .unwrap();
            let factor = tensor(&[factor_value], &[], &F32_DTYPE)
                .requires_grad(true)
                .unwrap();
            let output = if divide {
                vector.div(&factor)
            } else {
                vector.mul(&factor)
            }
            .unwrap();

            output
                .backward_with(BackwardOptions::new().with_seed(tensor(&seed_values, &[6], half)))
                .unwrap();

            let rounded_seeds: Vec<f32> =
                seed_values.iter().map(|&seed| round(seed, half)).collect();
            let rounded_vector: Vec<f32> = vector_values
                .iter()
                .map(|&value| round(value, half))
                .collect();
            let contributions = rounded_seeds
                .iter()
                .zip(&rounded_vector)
                .map(|(&seed, &value)| {
                    if divide {
                        let quotient = round(value / factor_value, half);
                        round(-seed * round(quotient / factor_value, half), half)
                    } else {
                        round(seed * value, half)
                    }
                });
            let wanted_factor = round(contributions.sum::<f32>(), half);
            let wanted_vector: Vec<f32> = rounded_seeds
                .iter()
                .map(|&seed| {
                    round(
                        if divide {
                            seed / factor_value
                        } else {
                            seed * factor_value
                        },
                        half,
                    )
                })
                .collect();

            let factor_gradient = factor.grad().unwrap();
            assert_eq!(factor_gradient.dtype().identity(), F32_DTYPE.identity());
            assert_eq!(values(&factor_gradient), vec![wanted_factor]);
            assert_eq!(values(&vector.grad().unwrap()), wanted_vector);
        }
    }
}

/// A matrix times a rank-zero factor reduces over every axis in the half, an integer factor takes
/// no gradient, and the in-place form records the same node.
#[test]
fn the_original_scalar_node_covers_matrix_integer_and_in_place_operands() {
    let seed_values = [1.3f32, -2.7, 0.35, 3.1];
    for half in HALVES {
        let vector_values = [1.1f32, 2.3, 3.7, 4.9];
        let vector = tensor(&vector_values, &[2, 2], half)
            .requires_grad(true)
            .unwrap();
        let factor = tensor(&[3.3], &[], &F32_DTYPE).requires_grad(true).unwrap();
        let seed = tensor(&seed_values, &[2, 2], half);
        let output = vector.mul(&factor).unwrap();
        output
            .backward_with(BackwardOptions::new().with_seed(seed.clone()))
            .unwrap();

        let wanted = round(
            seed_values
                .iter()
                .zip(vector_values)
                .map(|(&seed, value)| round(round(seed, half) * round(value, half), half))
                .sum::<f32>(),
            half,
        );

        let gradient = factor.grad().unwrap();
        assert_eq!(gradient.shape(), &[] as &[usize]);
        assert_eq!(gradient.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(values(&gradient), vec![wanted]);

        let vector = tensor(&vector_values, &[2, 2], half)
            .requires_grad(true)
            .unwrap();
        let integer = Tensor::scalar(7i32).unwrap();

        for divide in [false, true] {
            let output = if divide {
                vector.div(&integer)
            } else {
                vector.mul(&integer)
            }
            .unwrap();

            output
                .backward_with(BackwardOptions::new().with_seed(seed.clone()))
                .unwrap();

            let wanted: Vec<f32> = seed_values
                .iter()
                .map(|&seed| {
                    let seed = round(seed, half);
                    round(if divide { seed / 7.0 } else { seed * 7.0 }, half)
                })
                .collect();
            let gradient = vector.grad().unwrap();
            assert_eq!(values(&gradient), wanted);
            vector.zero_grad().unwrap();
        }

        let leaf = tensor(&vector_values, &[2, 2], half)
            .requires_grad(true)
            .unwrap();
        let mut accumulated = leaf.mul(&tensor(&[1.0; 4], &[2, 2], half)).unwrap();
        let factor = tensor(&[3.3], &[], &F32_DTYPE).requires_grad(true).unwrap();

        accumulated.mul_(&factor).unwrap();
        accumulated
            .backward_with(BackwardOptions::new().with_seed(seed))
            .unwrap();

        assert_eq!(
            factor.grad().unwrap().dtype().identity(),
            F32_DTYPE.identity()
        );
        assert_eq!(values(&factor.grad().unwrap()), vec![wanted]);
    }
}

/// The higher-order graph of the original-scalar node reads the saved operands as given: the
/// first gradient depends on the factor, and differentiating it returns the factor's dtype.
#[test]
fn the_original_scalar_node_is_differentiable_twice() {
    let seed_values = [1.3f32, -2.7, 0.35, 3.1];
    for half in HALVES {
        for divide in [false, true] {
            let vector = tensor(&[1.1, 2.3, 3.7, 4.9], &[4], half)
                .requires_grad(true)
                .unwrap();
            let factor = tensor(&[3.3], &[], &F32_DTYPE).requires_grad(true).unwrap();
            let output = if divide {
                vector.div(&factor)
            } else {
                vector.mul(&factor)
            }
            .unwrap();
            let seed = tensor(&seed_values, &[4], half);

            let first = Tensor::gradients(
                &[&output],
                &[&vector],
                GradientOptions::new()
                    .with_seeds(vec![seed.clone()])
                    .with_create_graph(true),
            )
            .unwrap()
            .remove(0)
            .unwrap();
            let second = Tensor::gradients(
                &[&first],
                &[&factor],
                GradientOptions::new().with_seeds(vec![tensor(&[1.0; 4], &[4], half)]),
            )
            .unwrap()
            .remove(0)
            .unwrap();

            assert_eq!(second.dtype().identity(), F32_DTYPE.identity());
            assert_eq!(second.shape(), &[] as &[usize]);

            // `first` is the seed times (or over) the factor, so its derivative with respect to
            // the factor is the half sum of `seed` (mul) or of `-seed / factor / factor` (div).
            let wanted = round(
                seed_values
                    .iter()
                    .map(|&seed| {
                        let seed = round(seed, half);
                        if divide {
                            let inverse = round(seed / 3.3, half);
                            round(-round(inverse / 3.3, half), half)
                        } else {
                            seed
                        }
                    })
                    .sum::<f32>(),
                half,
            );

            assert_eq!(values(&second), vec![wanted]);
        }
    }
}

/// ATen's `mul_tensor_backward` is `grad * self`, so a single-element non-half **first** operand
/// is read by its original value in the half operand's gradient, while the forward value keeps
/// the converted first operand. An F32 2049 against the seed 1.5 gives the half gradient 3074
/// (F16), not the 3072 of the converted 2048.
#[test]
fn a_single_element_first_operand_of_mul_is_read_by_its_original_value_in_the_gradient() {
    let vector_values = [2048.0f32, 3.0, -0.0];
    let seed_values = [1.5f32, -2.0, 0.5];
    for half in HALVES {
        let converted = round(2049.0, half);
        assert_ne!(converted, 2049.0);
        for first_dtype in [&F32_DTYPE, &F64_DTYPE] {
            let first = tensor(&[2049.0], &[], first_dtype)
                .requires_grad(true)
                .unwrap();
            let vector = tensor(&vector_values, &[3], half)
                .requires_grad(true)
                .unwrap();
            let output = first.mul(&vector).unwrap();
            assert_eq!(output.dtype().identity(), half.identity());

            let wanted_output: Vec<f32> = vector_values
                .iter()
                .map(|&value| round(converted * round(value, half), half))
                .collect();
            assert_eq!(values(&output), wanted_output);

            output
                .backward_with(BackwardOptions::new().with_seed(tensor(&seed_values, &[3], half)))
                .unwrap();
            let wanted_vector: Vec<f32> = seed_values
                .iter()
                .map(|&seed| round(round(seed, half) * 2049.0, half))
                .collect();
            let gradient = vector.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), half.identity());
            assert_eq!(values(&gradient), wanted_vector);

            // The first operand's cotangent is reduced in the half, then takes its own dtype.
            let wanted_first = round(
                seed_values
                    .iter()
                    .zip(vector_values)
                    .map(|(&seed, value)| round(round(seed, half) * round(value, half), half))
                    .sum::<f32>(),
                half,
            );
            let first_gradient = first.grad().unwrap();
            assert_eq!(first_gradient.dtype().identity(), first_dtype.identity());
            assert_eq!(
                first_gradient
                    .cast(&F32_DTYPE)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap(),
                vec![wanted_first]
            );
        }
    }
}

/// An integer first operand takes no gradient; the half operand's gradient still reads it by its
/// original value. Untracked calls and a dimensioned first operand keep the converted value.
#[test]
fn an_integer_first_operand_of_mul_and_untracked_calls_keep_their_results() {
    let seed_values = [1.5f32, -2.0, 0.5];
    for half in HALVES {
        let vector = tensor(&[2048.0, 3.0, -0.0], &[3], half)
            .requires_grad(true)
            .unwrap();
        let integer = Tensor::scalar(2049i32).unwrap();
        let output = integer.mul(&vector).unwrap();
        output
            .backward_with(BackwardOptions::new().with_seed(tensor(&seed_values, &[3], half)))
            .unwrap();

        let wanted: Vec<f32> = seed_values
            .iter()
            .map(|&seed| round(round(seed, half) * 2049.0, half))
            .collect();
        assert_eq!(values(&vector.grad().unwrap()), wanted);
        assert!(integer.grad().is_none());

        // Untracked: the ordinary promoted call, equal to the tracked forward value.
        let plain = tensor(&[2048.0, 3.0, -0.0], &[3], half);
        let untracked = integer.mul(&plain).unwrap();
        assert_eq!(values(&untracked), values(&output));

        // A dimensioned F32 first operand is not a single element: the product is F32.
        let dimensioned = tensor(&[2049.0], &[1], &F32_DTYPE)
            .requires_grad(true)
            .unwrap();
        let wide = dimensioned
            .mul(&plain.requires_grad(true).unwrap())
            .unwrap();
        assert_eq!(dtype_of(&wide), "f32");
    }
}
