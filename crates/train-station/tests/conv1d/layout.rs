//! `conv1d` operand storage: transposed, offset, reversed and expanded views read in logical order.
use train_station::{ConvPadding, IndexSpec, SliceRange, Tensor};

use super::{Problem, assert_outputs, count, finite, float_tensor, options, runtimes};

/// How one operand is stored behind its logical value.
#[derive(Clone, Copy, Debug)]
enum Storage {
    Plain,
    /// The last two axes stored swapped and transposed back (channels-last for the input).
    Transposed,
    /// A slab of junk before and after, sliced away along the first axis.
    Offset,
    /// The last axis stored reversed and read back with a negative stride.
    Reversed,
    /// One slab stored and expanded to a stride-zero first axis.
    Expanded,
}

/// A tensor whose logical contents are `values` over `shape`, stored as `storage` says.
/// `Expanded` repeats the first slab, so callers build their logical values from one slab.
fn laid_out(values: &[f32], shape: &[usize], storage: Storage) -> Tensor {
    let rank = shape.len();
    match storage {
        Storage::Plain => float_tensor(values, shape),
        Storage::Transposed => {
            let (rows, columns) = (shape[rank - 2], shape[rank - 1]);
            let slab = rows * columns;
            let mut stored = Vec::with_capacity(values.len());
            for base in (0..values.len()).step_by(slab.max(1)) {
                for column in 0..columns {
                    for row in 0..rows {
                        stored.push(values[base + row * columns + column]);
                    }
                }
            }
            let mut swapped = shape.to_vec();
            swapped.swap(rank - 2, rank - 1);
            float_tensor(&stored, &swapped)
                .transpose(rank as isize - 2, rank as isize - 1)
                .unwrap()
        }
        Storage::Offset => {
            let slab = values.len() / shape[0];
            let mut stored = vec![f32::NAN; slab];
            stored.extend_from_slice(values);
            stored.extend(vec![f32::INFINITY; slab]);
            let mut taller = shape.to_vec();
            taller[0] += 2;
            float_tensor(&stored, &taller)
                .slice(0, SliceRange::new(1, 1 + shape[0]))
                .unwrap()
        }
        Storage::Reversed => {
            let length = shape[rank - 1];
            let stored: Vec<f32> = values
                .chunks(length)
                .flat_map(|run| run.iter().rev().copied())
                .collect();
            float_tensor(&stored, shape)
                .index(&[
                    IndexSpec::Ellipsis,
                    IndexSpec::Slice {
                        start: None,
                        end: None,
                        step: -1,
                    },
                ])
                .unwrap()
        }
        Storage::Expanded => {
            let slab = values.len() / shape[0];
            let mut one = shape.to_vec();
            one[0] = 1;
            float_tensor(&values[..slab], &one).expand(shape).unwrap()
        }
    }
}

/// Repeats the first slab of `values` along the first axis, the logical contents of `Expanded`.
fn repeated(values: &[f32], first: usize) -> Vec<f32> {
    let slab = values.len() / first;
    (0..values.len()).map(|flat| values[flat % slab]).collect()
}

/// The logical values of a transposed, offset, reversed or expanded operand must be what the
/// call reads: each storage of input, weight and bias against the definition on logical values.
#[test]
fn every_operand_storage_reads_in_logical_order() {
    let layouts = [
        (Storage::Plain, Storage::Plain, Storage::Plain),
        (Storage::Transposed, Storage::Plain, Storage::Plain),
        (Storage::Offset, Storage::Offset, Storage::Offset),
        (Storage::Reversed, Storage::Reversed, Storage::Reversed),
        (Storage::Expanded, Storage::Expanded, Storage::Expanded),
        (Storage::Transposed, Storage::Transposed, Storage::Offset),
        (Storage::Reversed, Storage::Expanded, Storage::Plain),
        (Storage::Offset, Storage::Transposed, Storage::Reversed),
    ];
    for runtime in runtimes("conv1d") {
        runtime.enter(|| {
            for groups in [1, 3] {
                let shapes: (&[usize], &[usize]) = if groups == 1 {
                    (&[2, 3, 9], &[4, 3, 3])
                } else {
                    (&[2, 6, 9], &[6, 2, 3])
                };
                for (index, &(input, weight, bias)) in layouts.iter().enumerate() {
                    let mut problem = Problem {
                        input: (shapes.0.to_vec(), finite(count(shapes.0), 40)),
                        weight: (shapes.1.to_vec(), finite(count(shapes.1), 41)),
                        bias: Some(finite(shapes.1[0], 42)),
                        options: options(1, ConvPadding::Zeros([1]), 1, groups),
                    };
                    if matches!(input, Storage::Expanded) {
                        problem.input.1 = repeated(&problem.input.1, shapes.0[0]);
                    }
                    if matches!(weight, Storage::Expanded) {
                        problem.weight.1 = repeated(&problem.weight.1, shapes.1[0]);
                    }
                    if matches!(bias, Storage::Expanded) {
                        let first = problem.bias.as_ref().unwrap()[0];
                        problem.bias = Some(vec![first; shapes.1[0]]);
                    }
                    let bias_values = problem.bias.clone().unwrap();
                    let tensors = (
                        laid_out(&problem.input.1, shapes.0, input),
                        laid_out(&problem.weight.1, shapes.1, weight),
                        laid_out(&bias_values, &[bias_values.len()], bias),
                    );
                    let output = tensors
                        .0
                        .conv1d(&tensors.1, Some(&tensors.2), problem.options)
                        .unwrap();
                    assert_outputs(
                        &format!("layout {index} groups {groups}"),
                        &output,
                        &problem.expected(),
                    );
                }
            }
            // An unbatched channels-last input.
            let problem = Problem {
                input: (vec![3, 9], finite(27, 50)),
                weight: (vec![4, 3, 3], finite(36, 51)),
                bias: None,
                options: options(2, ConvPadding::Same, 1, 1),
            };
            let output = laid_out(&problem.input.1, &[3, 9], Storage::Transposed).conv1d(
                &float_tensor(&problem.weight.1, &[4, 3, 3]),
                None,
                problem.options,
            );
            // Same padding needs stride one: the call is refused, and the strided form passes.
            assert!(output.is_err());
            let problem = Problem {
                options: options(2, ConvPadding::Zeros([1]), 1, 1),
                ..problem
            };
            let output = laid_out(&problem.input.1, &[3, 9], Storage::Transposed)
                .conv1d(
                    &float_tensor(&problem.weight.1, &[4, 3, 3]),
                    None,
                    problem.options,
                )
                .unwrap();
            assert_outputs("unbatched channels-last", &output, &problem.expected());
        });
    }
}
