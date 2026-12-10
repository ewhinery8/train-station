//! `conv2d` operand storage: channels-last, transposed, offset, reversed and expanded views read in
//! logical order.
use train_station::{ConvPadding, IndexSpec, SliceRange, Tensor};

use super::{Problem, assert_outputs, count, finite, float_tensor, options, runtimes};

/// How one operand is stored behind its logical value.
#[derive(Clone, Copy, Debug)]
enum Storage {
    Plain,
    /// The channel axis stored last and permuted back (NHWC behind NCHW, or HWC behind CHW).
    ChannelsLast,
    /// The last two axes stored swapped and transposed back.
    Transposed,
    /// A slab of junk before and after, sliced away along the first axis.
    Offset,
    /// The last axis stored reversed and read back with a negative stride.
    Reversed,
    /// One slab stored and expanded to a stride-zero first axis.
    Expanded,
}

/// A tensor holding `values` over `shape` with `order` as the physical axis order, permuted back
/// to the logical axes.
fn permuted(values: &[f32], shape: &[usize], order: &[usize]) -> Tensor {
    let rank = shape.len();
    let mut logical_strides = vec![1; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        logical_strides[axis] = logical_strides[axis + 1] * shape[axis + 1];
    }
    let physical: Vec<usize> = order.iter().map(|&axis| shape[axis]).collect();
    let mut stored = Vec::with_capacity(values.len());
    let mut index = vec![0; rank];
    for _ in 0..values.len() {
        let flat: usize = order
            .iter()
            .zip(&index)
            .map(|(&axis, &at)| at * logical_strides[axis])
            .sum();
        stored.push(values[flat]);
        for axis in (0..rank).rev() {
            index[axis] += 1;
            if index[axis] < physical[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    let mut inverse = vec![0isize; rank];
    for (position, &axis) in order.iter().enumerate() {
        inverse[axis] = position as isize;
    }
    float_tensor(&stored, &physical).permute(&inverse).unwrap()
}

/// A tensor whose logical contents are `values` over `shape`, stored as `storage` says.
/// `Expanded` repeats the first slab, so callers build their logical values from one slab.
fn laid_out(values: &[f32], shape: &[usize], storage: Storage) -> Tensor {
    let rank = shape.len();
    match storage {
        Storage::Plain => float_tensor(values, shape),
        Storage::ChannelsLast if rank >= 3 => {
            let channel = rank - 3;
            let mut order: Vec<usize> = (0..rank).filter(|&axis| axis != channel).collect();
            order.push(channel);
            permuted(values, shape, &order)
        }
        Storage::ChannelsLast => float_tensor(values, shape),
        Storage::Transposed => {
            let mut order: Vec<usize> = (0..rank).collect();
            order.swap(rank - 2, rank - 1);
            permuted(values, shape, &order)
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

/// The logical values of a channels-last, transposed, offset, reversed or expanded operand must be
/// what the call reads: each storage of input, weight and bias against the definition on logical
/// values.
#[test]
fn every_operand_storage_reads_in_logical_order() {
    use Storage::{ChannelsLast, Expanded, Offset, Plain, Reversed, Transposed};
    let layouts = [
        (Plain, Plain, Plain),
        (ChannelsLast, Plain, Plain),
        (Transposed, Plain, Plain),
        (Offset, Offset, Offset),
        (Reversed, Reversed, Reversed),
        (Expanded, Expanded, Expanded),
        (ChannelsLast, ChannelsLast, Offset),
        (Transposed, Transposed, Expanded),
        (Reversed, Expanded, Plain),
        (Offset, Transposed, Reversed),
    ];
    for runtime in runtimes("conv2d") {
        runtime.enter(|| {
            for groups in [1, 3] {
                let shapes: (&[usize], &[usize]) = if groups == 1 {
                    (&[2, 3, 6, 7], &[4, 3, 3, 3])
                } else {
                    (&[2, 6, 6, 7], &[6, 2, 3, 3])
                };
                for (index, &(input, weight, bias)) in layouts.iter().enumerate() {
                    let mut problem = Problem {
                        input: (shapes.0.to_vec(), finite(count(shapes.0), 40)),
                        weight: (shapes.1.to_vec(), finite(count(shapes.1), 41)),
                        bias: Some(finite(shapes.1[0], 42)),
                        options: options([1, 1], ConvPadding::Zeros([1, 1]), [1, 1], groups),
                    };
                    if matches!(input, Expanded) {
                        problem.input.1 = repeated(&problem.input.1, shapes.0[0]);
                    }
                    if matches!(weight, Expanded) {
                        problem.weight.1 = repeated(&problem.weight.1, shapes.1[0]);
                    }
                    if matches!(bias, Expanded) {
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
                        .conv2d(&tensors.1, Some(&tensors.2), problem.options)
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
                input: (vec![3, 6, 7], finite(126, 50)),
                weight: (vec![4, 3, 3, 3], finite(108, 51)),
                bias: None,
                options: options([2, 2], ConvPadding::Same, [1, 1], 1),
            };
            let weight = float_tensor(&problem.weight.1, &[4, 3, 3, 3]);
            let input = laid_out(&problem.input.1, &[3, 6, 7], ChannelsLast);
            // Same padding needs stride one on every axis: the call is refused, and the strided
            // form passes.
            assert!(input.conv2d(&weight, None, problem.options).is_err());
            let problem = Problem {
                options: options([2, 1], ConvPadding::Zeros([1, 1]), [1, 1], 1),
                ..problem
            };
            let output = input.conv2d(&weight, None, problem.options).unwrap();
            assert_outputs("unbatched channels-last", &output, &problem.expected());
        });
    }
}
