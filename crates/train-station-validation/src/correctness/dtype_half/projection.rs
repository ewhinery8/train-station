//! Half contractions: independent staged arithmetic and mathematical error bounds.

pub(in crate::correctness) use super::projection_reference::compare;
use super::projection_reference::{Target, reduced};
use super::{Scenario, decode, encode, operand, packed, projection_reference};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum View {
    Packed,
    Offset,
    Transpose,
}

fn viewed(
    name: &str,
    values: &[f32],
    shape: &[usize],
    (brain, view): (bool, View),
) -> (StorageBase, FixtureTensor) {
    if view == View::Packed {
        return operand(name, values, shape, (brain, false));
    }

    let mut storage_shape = shape.to_vec();
    let mut storage = values.to_vec();
    let mut strides = vec![2; shape.len()];

    let recipe = match view {
        View::Offset => {
            let plane: usize = shape[1..].iter().product();
            storage_shape[0] += 1;
            storage.splice(0..0, std::iter::repeat_n(0.0, plane));
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: storage_shape[0],
            }
        }
        View::Transpose => {
            let rank = shape.len();
            let (rows, columns) = (shape[rank - 2], shape[rank - 1]);
            for (index, &value) in values.iter().enumerate() {
                let panel = index / (rows * columns);
                let at = index % (rows * columns);
                storage[panel * rows * columns + (at % columns) * rows + at / columns] = value;
            }
            storage_shape.swap(rank - 2, rank - 1);
            ViewRecipe::Transpose {
                dim0: (rank - 2) as isize,
                dim1: (rank - 1) as isize,
            }
        }
        View::Packed => unreachable!(),
    };

    let (base, _) = operand(name, &storage, &storage_shape, (brain, false));

    let mut stride = 2;
    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= storage_shape[axis] as isize;
    }

    if view == View::Transpose {
        let rank = shape.len();
        strides.swap(rank - 2, rank - 1);
    }

    let offset = if view == View::Offset {
        shape[1..].iter().product::<usize>() * 2
    } else {
        0
    };

    let tensor = FixtureTensor::new(
        name,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides,
            byte_offset: offset,
        },
        TensorIdentity {
            base_id: name.into(),
            leaf_id: Some(format!("leaf-{name}")),
            view_recipe: recipe,
        },
    );

    (base, tensor)
}

fn scatter(targets: &[Target], base: &StorageBase, tensor: &FixtureTensor) -> Vec<Target> {
    let zero = Target {
        value: 0.0,
        exact: 0.0,
        absolute: 0.0,
        depth: 0,
    };
    let mut result = vec![zero; base.bytes().len() / 2];

    for (index, &target) in targets.iter().enumerate() {
        let mut remaining = index;
        let mut byte_offset = tensor.byte_offset();

        for axis in (0..tensor.shape().len()).rev() {
            byte_offset +=
                (remaining % tensor.shape()[axis]) * tensor.byte_strides()[axis] as usize;
            remaining /= tensor.shape()[axis];
        }
        result[byte_offset / 2] = target;
    }

    result
}

pub(super) struct Row {
    pub(super) scenario: Scenario,
    pub(super) targets: Vec<Vec<Target>>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct Shape {
    pub(super) batches: usize,
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) inner: usize,
}

fn make(family: &str, brain: bool, name: &str, shape: Shape, view: View) -> Row {
    let Shape {
        batches,
        rows,
        columns,
        inner,
    } = shape;
    let linear = family == "linear";
    let vector = name == "unfused_bias";
    let bias = linear && name != "no_bias";

    let input_shape = if vector {
        vec![inner]
    } else if linear && name == "batched" {
        vec![batches, rows, inner]
    } else if linear {
        vec![batches * rows, inner]
    } else {
        vec![batches, rows, inner]
    };

    let weight_shape = if vector {
        vec![inner]
    } else if linear {
        vec![columns, inner]
    } else {
        vec![batches, inner, columns]
    };

    let output_shape = if vector {
        vec![]
    } else if linear && name == "batched" {
        vec![batches, rows, columns]
    } else if linear {
        vec![batches * rows, columns]
    } else {
        vec![batches, rows, columns]
    };

    let (input, weight, biases, seed) = values(shape, linear, name, brain);
    let (output, input_gradient, weight_gradient) = projection_reference::targets(
        shape,
        (linear, vector, bias, brain),
        (&input, &weight, &biases, &seed),
    );

    let (input_base, input_tensor) = viewed("input", &input, &input_shape, (brain, view));
    let weight_view = if view == View::Transpose {
        View::Transpose
    } else {
        View::Packed
    };
    let (weight_base, weight_tensor) =
        viewed("weight", &weight, &weight_shape, (brain, weight_view));

    let mut gradients = vec![
        scatter(&input_gradient, &input_base, &input_tensor),
        scatter(&weight_gradient, &weight_base, &weight_tensor),
    ];
    let mut bases = vec![input_base, weight_base];
    let mut tensors = vec![input_tensor, weight_tensor];

    if bias {
        let bias_shape = if vector { vec![] } else { vec![columns] };
        let (base, tensor) = operand("bias", &biases, &bias_shape, (brain, false));
        gradients.push(
            (0..columns)
                .map(|column| {
                    reduced((0..batches * rows).map(|row| (seed[row * columns + column], 1.0)))
                })
                .collect(),
        );
        bases.push(base);
        tensors.push(tensor);
    }

    let encoded_gradients = gradients
        .iter()
        .zip(&bases)
        .map(|(targets, base)| {
            packed(
                &targets
                    .iter()
                    .map(|target| target.value)
                    .collect::<Vec<_>>(),
                base.shape(),
                brain,
                false,
            )
        })
        .collect();

    let scenario = Scenario {
        name: format!("half_{}_{name}", if brain { "bf16" } else { "f16" }),
        fixture: Fixture::new(bases, tensors),
        output: packed(
            &output.iter().map(|target| target.value).collect::<Vec<_>>(),
            &output_shape,
            brain,
            false,
        ),
        gradients: encoded_gradients,
        attributes: vec![],
        seed,
        brain,
    };

    let mut targets = vec![output];
    targets.extend(gradients);
    Row { scenario, targets }
}

pub(super) fn rows(family: &str, brain: bool) -> Vec<Row> {
    let mut specs = vec![
        ("empty_batch", [0, 2, 3, 4], View::Packed),
        ("empty_k", [2, 3, 5, 0], View::Packed),
        ("singleton", [1, 1, 1, 1], View::Packed),
        ("tail", [2, 7, 19, 65], View::Packed),
        ("offset", [2, 3, 5, 7], View::Offset),
        ("strided", [2, 3, 5, 7], View::Transpose),
        ("no_bias", [2, 3, 5, 257], View::Packed),
    ];

    for name in ["subnormal", "signed_zero", "extreme", "nonfinite"] {
        specs.push((name, [1, 1, 1, 1], View::Packed));
    }
    specs.push(("cancellation", [1, 1, 1, 3], View::Packed));

    if family == "linear" {
        specs.push(("batched", [2, 3, 5, 7], View::Packed));
        specs.push(("weight_cancellation", [1, 3, 1, 1], View::Packed));
        for name in ["fused_bias", "unfused_bias"] {
            specs.push((name, [1, 1, 1, 2], View::Packed));
        }
    }

    specs
        .into_iter()
        .map(|(name, [batches, rows, columns, inner], view)| {
            make(
                family,
                brain,
                name,
                Shape {
                    batches,
                    rows,
                    columns,
                    inner,
                },
                view,
            )
        })
        .collect()
}

pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    rows(family, brain)
        .into_iter()
        .map(|row| row.scenario)
        .collect()
}

fn values(
    shape: Shape,
    linear: bool,
    name: &str,
    brain: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let Shape {
        batches,
        rows,
        columns,
        inner,
    } = shape;

    let round = |value| decode(encode(f64::from(value), brain), brain) as f32;

    let mut input: Vec<_> = (0..batches * rows * inner)
        .map(|index| round((index % 13) as f32 * 0.125 - 0.75))
        .collect();

    let mut weight: Vec<_> = (0..if linear {
        columns * inner
    } else {
        batches * inner * columns
    })
        .map(|index| round((index % 11) as f32 * 0.125 - 0.625))
        .collect();
    let mut biases = vec![-0.25; columns];

    match name {
        "subnormal" => {
            input.fill(decode(1, brain) as f32);
            weight.fill(1.0);
            biases.fill(-0.0);
        }
        "signed_zero" => {
            input.fill(-0.0);
            weight.fill(1.0);
            biases.fill(-0.0);
        }
        "extreme" => {
            input.fill(decode(if brain { 0x7f7f } else { 0x7bff }, brain) as f32);
            weight.fill(0.5);
            biases.fill(0.0);
        }
        "nonfinite" => {
            input[0] = f32::INFINITY;
            weight[0] = 0.0;
            biases.fill(f32::NEG_INFINITY);
        }
        "cancellation" | "weight_cancellation" => {
            input.copy_from_slice(&[256.0, 0.5, -256.0]);
            weight.fill(256.0);
            biases.fill(0.0);
        }
        "fused_bias" | "unfused_bias" => {
            input.copy_from_slice(&[1.0, if brain { 0.00390625 } else { 0.00048828125 }]);
            weight.fill(1.0);
            biases.fill(if brain { 2f32.powi(-9) } else { 2f32.powi(-12) });
        }
        _ => {}
    }

    let seed: Vec<_> = (0..batches * rows * columns)
        .map(|index| {
            if name == "weight_cancellation" {
                256.0
            } else {
                [-1.0, 0.25, 0.5, -0.75, 1.5][index % 5]
            }
        })
        .collect();

    (input, weight, biases, seed)
}
