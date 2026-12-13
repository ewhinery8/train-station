//! `linear` over operand layouts: transposed, offset, narrowed and expanded views, and
//! leading input axes that fold into the rows of one product or cannot.

use train_station::{SliceRange, Tensor};

use super::{Bias, Problem, assert_outputs, finite, float_tensor, runtimes};

/// `values` of a matrix `shape` as the view that narrows them out of wider storage: a row
/// above and below and terms either side, so the rows start at an offset and lie further
/// apart than their terms span.
fn narrowed(values: &[f32], shape: &[usize]) -> Tensor {
    let (rows, terms) = (shape[0], shape[1]);
    let mut stored = finite((rows + 2) * (terms + 3), 99);
    for row in 0..rows {
        let at = (row + 1) * (terms + 3) + 2;
        stored[at..at + terms].copy_from_slice(&values[row * terms..(row + 1) * terms]);
    }

    float_tensor(&stored, &[rows + 2, terms + 3])
        .slice(0, SliceRange::new(1, rows + 1))
        .unwrap()
        .slice(1, SliceRange::new(2, terms + 2))
        .unwrap()
}

/// Every product class reads operands that are views, at every kernel and worker count:
/// K terms a stride apart, a weight stored a term to a row, rows and terms narrowed out of
/// wider storage, and a bias that is one element repeated. The classes are one row (the
/// tree of the weight), a few rows across the weight, fewer rows than features (the
/// transposed product) and more rows than features (the packed weight).
#[test]
fn every_product_class_reads_strided_operands() {
    let (terms, features) = (300, 100);
    let weight_shape = [features, terms];
    let weight_values = finite(features * terms, 31);
    let bias_values = finite(features, 32);
    let biases = [
        ("vector", Bias::Vector(bias_values.clone())),
        ("repeated", Bias::Vector(vec![bias_values[0]; features])),
        ("absent", Bias::Absent),
    ];

    // The definition's outputs of every row count and bias, found once.
    let cases: Vec<_> = [1usize, 4, 20, 104]
        .into_iter()
        .map(|rows| {
            let input_values = finite(rows * terms, 33 + rows as u32);
            let expected: Vec<_> = biases
                .iter()
                .map(|(_, bias)| {
                    Problem {
                        input: (vec![rows, terms], input_values.clone()),
                        weight: (weight_shape.to_vec(), weight_values.clone()),
                        bias: bias.clone(),
                    }
                    .expected()
                })
                .collect();
            (rows, input_values, expected)
        })
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            let weights = [
                ("adjacent", float_tensor(&weight_values, &weight_shape)),
                (
                    "stored a term to a row",
                    exchanged(&weight_values, &weight_shape, (0, 1)),
                ),
                ("narrowed", narrowed(&weight_values, &weight_shape)),
            ];
            let bias_tensors = [
                Some(float_tensor(&bias_values, &[features])),
                Some(
                    float_tensor(&bias_values[..1], &[1])
                        .expand(&[features])
                        .unwrap(),
                ),
                None,
            ];

            for (rows, input_values, expected) in &cases {
                let shape = [*rows, terms];
                let inputs = [
                    ("adjacent", float_tensor(input_values, &shape)),
                    ("terms apart", exchanged(input_values, &shape, (0, 1))),
                    ("narrowed", narrowed(input_values, &shape)),
                ];

                for (input_label, input) in &inputs {
                    for (weight_label, weight) in &weights {
                        for (bias, ((bias_label, _), expected)) in
                            bias_tensors.iter().zip(biases.iter().zip(expected))
                        {
                            let output = input.linear(weight, bias.as_ref()).unwrap();
                            let label = format!(
                                "{rows} rows, input {input_label}, weight {weight_label}, \
                                 bias {bias_label}"
                            );
                            assert_outputs(&label, &output, expected);
                        }
                    }
                }
            }
        });
    }
}

/// The logical values of a transposed, offset or expanded view must be what the call reads.
#[test]
fn transposed_offset_and_expanded_operands_read_in_logical_order() {
    let stored_weight = finite(20, 5);
    let stored_input = finite(41, 6);
    let bias_values = finite(7, 7);

    for runtime in runtimes() {
        runtime.enter(|| {
            // A weight stored [K, N] and transposed to [N, K].
            let weight = float_tensor(&stored_weight[..12], &[4, 3])
                .transpose(0, 1)
                .unwrap();
            let logical: Vec<f32> = (0..12)
                .map(|flat| stored_weight[(flat % 4) * 3 + flat / 4])
                .collect();
            // An input sliced at a byte offset.
            let input = float_tensor(&stored_input[..40], &[40])
                .slice(0, SliceRange::new(8, 32))
                .unwrap()
                .reshape(&[6, 4])
                .unwrap();
            // A bias that is one slice of a longer vector.
            let bias = float_tensor(&bias_values, &[7])
                .slice(0, SliceRange::new(2, 5))
                .unwrap();

            let problem = Problem {
                input: (vec![6, 4], stored_input[8..32].to_vec()),
                weight: (vec![3, 4], logical),
                bias: Bias::Vector(bias_values[2..5].to_vec()),
            };

            let output = input.linear(&weight, Some(&bias)).unwrap();
            assert_outputs("strided", &output, &problem.expected());

            // A stride-zero expanded input row, weight and bias.
            let row = float_tensor(&stored_input[..4], &[1, 4])
                .expand(&[5, 4])
                .unwrap();
            let wide = float_tensor(&stored_weight[..4], &[1, 4])
                .expand(&[3, 4])
                .unwrap();
            let constant = float_tensor(&bias_values[..1], &[1]).expand(&[3]).unwrap();

            let problem = Problem {
                input: (
                    vec![5, 4],
                    (0..20).map(|flat| stored_input[flat % 4]).collect(),
                ),
                weight: (
                    vec![3, 4],
                    (0..12).map(|flat| stored_weight[flat % 4]).collect(),
                ),
                bias: Bias::Vector(vec![bias_values[0]; 3]),
            };

            let output = row.linear(&wide, Some(&constant)).unwrap();
            assert_outputs("expanded", &output, &problem.expected());
        });
    }
}

/// `values` of a `shape` whose axes `first` and `second` are stored exchanged, as the view
/// that reads them in logical order.
fn exchanged(values: &[f32], shape: &[usize], (first, second): (usize, usize)) -> Tensor {
    let mut stored_shape = shape.to_vec();
    stored_shape.swap(first, second);

    let stored: Vec<f32> = (0..values.len())
        .map(|flat| {
            // The stored index, read as a logical one with the two axes exchanged.
            let mut rest = flat;
            let mut index = vec![0; shape.len()];
            for axis in (0..shape.len()).rev() {
                index[axis] = rest % stored_shape[axis];
                rest /= stored_shape[axis];
            }
            index.swap(first, second);
            index
                .iter()
                .zip(shape)
                .fold(0, |total, (&at, &extent)| total * extent + at)
        })
        .map(|logical| values[logical])
        .collect();

    float_tensor(&stored, &stored_shape)
        .transpose(first as isize, second as isize)
        .unwrap()
}

/// Leading axes that fold into the rows of one product, and ones that cannot, give the
/// bits of the definition at every kernel and worker count. Each product is large enough
/// for a team: 45 rows of 80 terms against 400 output features.
#[test]
fn leading_axes_fold_or_walk_to_the_same_bits() {
    let (terms, features) = (80, 400);
    let weight_values = finite(features * terms, 21);
    let bias_values = finite(features, 22);
    let values = finite(5 * 9 * terms, 23);
    let problem = |shape: &[usize], input: Vec<f32>| Problem {
        input: (shape.to_vec(), input),
        weight: (vec![features, terms], weight_values.clone()),
        bias: Bias::Vector(bias_values.clone()),
    };

    for runtime in runtimes() {
        runtime.enter(|| {
            let weight = float_tensor(&weight_values, &[features, terms]);
            let bias = float_tensor(&bias_values, &[features]);
            let check = |label: &str, input: Tensor, expected: &Problem| {
                let output = input.linear(&weight, Some(&bias)).unwrap();
                assert_outputs(label, &output, &expected.expected());
            };

            // Row-major leading axes of rank three and four, with an extent of one in
            // each position: one product of 45 rows.
            for shape in [
                &[5, 9, terms][..],
                &[1, 5, 9, terms],
                &[5, 1, 9, terms],
                &[5, 9, 1, terms],
                &[3, 3, 5, terms],
            ] {
                let folded = problem(shape, values.clone());
                check("row-major", float_tensor(&values, shape), &folded);
            }

            // Leading axes stored in another order: a walk over five or nine products.
            let shape = [5, 9, terms];
            let walked = problem(&shape, values.clone());
            check("exchanged", exchanged(&values, &shape, (0, 1)), &walked);
            let shape = [3, 3, 5, terms];
            let walked = problem(&shape, values.clone());
            check("exchanged", exchanged(&values, &shape, (0, 2)), &walked);

            // One matrix repeated along a leading axis, and one row along every axis.
            let repeated: Vec<f32> = (0..5).flat_map(|_| &values[..9 * terms]).copied().collect();
            let input = float_tensor(&values[..9 * terms], &[1, 9, terms])
                .expand(&[5, 9, terms])
                .unwrap();
            check("expanded", input, &problem(&[5, 9, terms], repeated));
            let repeated: Vec<f32> = (0..45).flat_map(|_| &values[..terms]).copied().collect();
            let input = float_tensor(&values[..terms], &[1, 1, terms])
                .expand(&[5, 9, terms])
                .unwrap();
            check("one row", input, &problem(&[5, 9, terms], repeated));

            // Rows narrowed out of each matrix leave gaps between matrices; K terms
            // narrowed out of each row keep one row stride.
            let wide = finite(5 * 11 * terms, 24);
            let kept: Vec<f32> = wide
                .chunks(11 * terms)
                .flat_map(|matrix| &matrix[terms..10 * terms])
                .copied()
                .collect();
            let input = float_tensor(&wide, &[5, 11, terms])
                .slice(1, SliceRange::new(1, 10))
                .unwrap();
            check("narrowed rows", input, &problem(&[5, 9, terms], kept));

            let wide = finite(5 * 9 * (terms + 16), 25);
            let kept: Vec<f32> = wide
                .chunks(terms + 16)
                .flat_map(|row| &row[8..8 + terms])
                .copied()
                .collect();
            let input = float_tensor(&wide, &[5, 9, terms + 16])
                .slice(2, SliceRange::new(8, 8 + terms))
                .unwrap();
            check("narrowed terms", input, &problem(&[5, 9, terms], kept));
        });
    }
}
