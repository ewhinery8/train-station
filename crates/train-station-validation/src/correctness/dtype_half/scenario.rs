//! Half scenario builders: encoded operands, the generic elementwise and reduction rows, `matmul`.

use crate::correctness::dtype_half::special_rows::{
    exp_gradient, exp_value, log_gradient, log_value, sign_class, sign_class_gradient,
};
use crate::correctness::dtype_half::{
    Scenario, activation, decode, encode, inverse_hyper, product, root_trig, sum,
};
use crate::worker::EncodedTensor;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(super) fn checks(family: &str, order: u32) -> &'static [crate::correctness::CheckKind] {
    use crate::correctness::CheckKind;

    match (
        matches!(
            family,
            "div"
                | "maximum"
                | "minimum"
                | "bmm"
                | "linear"
                | "var"
                | "std"
                | "norm"
                | "logsumexp"
                | "softmax"
                | "log_softmax"
                | "layer_norm"
                | "rms_norm"
                | "scaled_dot_product_attention"
                | "cross_entropy"
        ),
        order == 0,
    ) {
        (true, true) => &[
            CheckKind::ForwardStructure,
            CheckKind::ForwardValues,
            CheckKind::AccuracyOracle,
            CheckKind::CanonicalInvariance,
        ],
        (true, false) => &[
            CheckKind::Vjp,
            CheckKind::GradientState,
            CheckKind::GradientOracle,
            CheckKind::CanonicalInvariance,
        ],
        (false, true) => super::FORWARD,
        (false, false) => super::GRADIENT,
    }
}

pub(super) fn packed(values: &[f32], shape: &[usize], brain: bool, wide: bool) -> EncodedTensor {
    let bytes = if wide {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    } else {
        values
            .iter()
            .flat_map(|v| encode(f64::from(*v), brain).to_le_bytes())
            .collect()
    };

    EncodedTensor::new(shape.iter().map(|dim| *dim as u64).collect(), bytes)
}

pub(super) fn operand(
    name: &str,
    values: &[f32],
    shape: &[usize],
    (brain, offset): (bool, bool),
) -> (StorageBase, FixtureTensor) {
    let width = 2;
    let mut bytes = if offset { vec![0; 2] } else { Vec::new() };
    bytes.extend(
        values
            .iter()
            .flat_map(|value| encode(f64::from(*value), brain).to_le_bytes()),
    );

    let mut strides = vec![width; shape.len()];
    let mut stride = width;

    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis] as isize;
    }

    let base_shape = if offset {
        vec![values.len() + 1]
    } else {
        shape.to_vec()
    };

    let base = StorageBase::typed(
        name,
        if brain { "bf16" } else { "f16" },
        (base_shape, bytes),
    );

    let tensor = FixtureTensor::new(
        name,
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides,
            byte_offset: usize::from(offset) * 2,
        },
        TensorIdentity {
            base_id: name.to_string(),
            leaf_id: Some(format!("leaf-{name}")),
            view_recipe: if offset {
                ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: values.len() + 1,
                }
            } else {
                ViewRecipe::Identity
            },
        },
    );

    (base, tensor)
}

pub(super) fn simple(family: &str, brain: bool, count: usize, broadcast: bool) -> Scenario {
    let vector_shape = [count];
    let rounded = |value: f32| decode(encode(f64::from(value), brain), brain) as f32;
    let mut left: Vec<_> = (0..count)
        .map(|i| {
            let step = (i % 17) as f32;
            // The logarithms need their domain: positive arguments for `log`, `log2`, `log10`, and
            // `[-1, 1]` for `log1p` (including its pole at `-1`).
            match family {
                "log" | "log2" | "log10" | "sqrt" | "rsqrt" | "reciprocal" => (step + 1.0) * 0.125,
                family if inverse_hyper::FAMILIES.contains(&family) => {
                    inverse_hyper::ramp(family, step)
                }
                _ => (step - 8.0) * 0.125,
            }
        })
        .collect();

    if family == "product" {
        left.fill(1.0);
        left[0] = 1.125;
        left[1] = 0.875;
        if count == 7 {
            left[2] = 0.0;
        }
        if count == 1025 {
            left[2] = 0.0;
            left[3] = 0.0;
        }
        if count == 4099 {
            left[0] = 2.0;
            left[1] = 0.5;
        }
    }

    let right = vec![1.25; if broadcast { 1 } else { count }];
    let name = format!(
        "half_{}_n{count}_{}",
        if brain { "bf16" } else { "f16" },
        if broadcast { "broadcast" } else { "offset" }
    );

    let (a, at) = operand("left", &left, &[count], (brain, !broadcast));
    let mut bases = vec![a];
    let mut tensors = vec![at];
    let binary = matches!(family, "add" | "sub" | "mul" | "div");

    if binary {
        let (b, bt) = operand(
            "right",
            &right,
            if broadcast { &[] } else { &vector_shape },
            (brain, false),
        );
        bases.push(b);
        tensors.push(bt);
    }

    let reducing = matches!(family, "sum" | "sum_dims" | "mean" | "product");
    let output_values = if reducing {
        vec![match family {
            "mean" => (f64::from(sum(&left)) / count as f64) as f32,
            "product" => product(&left),
            _ => sum(&left),
        }]
    } else {
        left.iter()
            .map(|&a| {
                (match family {
                    "add" => f64::from(a) + 1.25,
                    "sub" => f64::from(a) - 1.25,
                    "mul" => f64::from(a) * 1.25,
                    "div" => f64::from(a) / 1.25,
                    "abs" | "neg" | "sign" => f64::from(sign_class(family, a)),
                    "exp" | "exp2" | "expm1" => f64::from(exp_value(family, a)),
                    "log" | "log2" | "log10" | "log1p" => f64::from(log_value(family, a)),
                    "sqrt" | "rsqrt" | "reciprocal" | "sin" | "cos" | "tan" => {
                        f64::from(root_trig::value(family, a))
                    }
                    family if inverse_hyper::FAMILIES.contains(&family) => {
                        f64::from(inverse_hyper::value(family, a))
                    }
                    family if activation::FAMILIES.contains(&family) => {
                        f64::from(activation::value(family, a))
                    }
                    _ => f64::from(a) * f64::from(a),
                }) as f32
            })
            .collect()
    };

    let seed = vec![-0.5; output_values.len()];

    let mut left_grad: Vec<_> = left
        .iter()
        .map(|&a| match family {
            "add" | "sub" | "sum" | "sum_dims" => -0.5,
            "mul" => -0.625,
            "div" => -0.4,
            "abs" | "neg" | "sign" => sign_class_gradient(family, a),
            "exp" | "exp2" | "expm1" => exp_gradient(family, rounded(exp_value(family, a)), brain),
            "log" | "log2" | "log10" | "log1p" => log_gradient(family, a, brain),
            "sqrt" | "rsqrt" | "reciprocal" | "sin" | "cos" | "tan" => {
                root_trig::gradient(family, a, brain)
            }
            family if inverse_hyper::FAMILIES.contains(&family) => {
                inverse_hyper::gradient(family, a, brain)
            }
            family if activation::FAMILIES.contains(&family) => {
                activation::gradient(family, a, brain)
            }
            "mean" => -0.5 / count as f32,
            "product" => {
                if left.iter().filter(|v| v.is_sign_negative()).count() % 2 == 0 {
                    0.0
                } else {
                    -0.0
                }
            }
            _ => -a,
        })
        .collect();

    if family == "product" {
        let zeros = left.iter().filter(|&&value| value == 0.0).count();

        for (index, value) in left_grad.iter_mut().enumerate() {
            *value = if zeros == 0 {
                -0.5 * (product(&left) / left[index])
            } else if zeros == 1 {
                // An exact dyadic product of the remaining half fixture values is
                // an independent oracle for exclusive-product signs and seed rounding.
                let others = left
                    .iter()
                    .enumerate()
                    .filter(|(at, _)| *at != index)
                    .map(|(_, &value)| f64::from(value))
                    .product::<f64>() as f32;
                -0.5 * others
            } else {
                0.0
            };
        }
    }

    if !broadcast {
        left_grad.insert(0, 0.0);
    }

    let left_shape = if broadcast {
        vec![count]
    } else {
        vec![count + 1]
    };

    let mut gradients = vec![packed(&left_grad, &left_shape, brain, false)];

    if binary {
        let right_grad: Vec<_> = left
            .iter()
            .map(|&a| match family {
                "add" => -0.5,
                "sub" => 0.5,
                "mul" => -0.5 * a,
                _ => 0.5 * rounded(rounded(a / 1.25) / 1.25),
            })
            .collect();

        let grad = if broadcast {
            vec![sum(&right_grad
                .iter()
                .copied()
                .map(rounded)
                .collect::<Vec<_>>())]
        } else {
            right_grad
        };

        gradients.push(packed(
            &grad,
            if broadcast { &[] } else { &vector_shape },
            brain,
            false,
        ));
    }

    let attributes = if family == "sum_dims" {
        train_station::ReduceOptions::new([0], false).encode()
    } else if matches!(family, "mean" | "product") {
        vec![0, 0, 0, 0, 0]
    } else {
        Vec::new()
    };

    Scenario {
        name,
        fixture: Fixture::new(bases, tensors),
        output: packed(
            &output_values,
            if reducing { &[] } else { &vector_shape },
            brain,
            false,
        ),
        gradients,
        attributes,
        seed,
        brain,
    }
}

/// A full reduction whose F32 canonical total is exact in half, including extents where a
/// sequential half accumulator saturates or cancels.
pub(super) fn half_total(family: &str, brain: bool, label: &str, left: Vec<f32>) -> Scenario {
    let count = left.len();
    let total = match family {
        "mean" => (f64::from(sum(&left)) / count as f64) as f32,
        "product" => product(&left),
        _ => sum(&left),
    };

    let gradient = vec![
        match family {
            "mean" => -0.5 / count as f32,
            _ => -0.5,
        };
        count
    ];

    let attributes = if family == "sum_dims" {
        train_station::ReduceOptions::new([0], false).encode()
    } else if matches!(family, "mean" | "product") {
        vec![0, 0, 0, 0, 0]
    } else {
        Vec::new()
    };
    let (base, tensor) = operand("left", &left, &[count], (brain, false));

    Scenario {
        name: format!("half_{}_{label}", if brain { "bf16" } else { "f16" }),
        fixture: Fixture::new(vec![base], vec![tensor]),
        output: packed(&[total], &[], brain, false),
        gradients: vec![packed(&gradient, &[count], brain, false)],
        attributes,
        seed: vec![-0.5],
        brain,
    }
}

pub(super) fn matmul(brain: bool, k: usize) -> Scenario {
    let (m, n) = (7, 19);
    let a: Vec<_> = (0..m * k)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
        .collect();
    let b: Vec<_> = (0..k * n)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
        .collect();

    let dot = |left: &[f32], right: &[f32]| {
        left.iter().zip(right).fold(0.0f32, |acc, (&x, &y)| {
            (f64::from(x) * f64::from(y) + f64::from(acc)) as f32
        })
    };
    let out: Vec<_> = (0..m * n)
        .map(|i| {
            dot(
                &a[i / n * k..(i / n + 1) * k],
                &(0..k).map(|t| b[t * n + i % n]).collect::<Vec<_>>(),
            )
        })
        .collect();
    let ga: Vec<_> = (0..m * k)
        .map(|i| dot(&vec![-0.5; n], &b[i % k * n..(i % k + 1) * n]))
        .collect();
    let gb: Vec<_> = (0..k * n)
        .map(|i| {
            dot(
                &(0..m).map(|t| a[t * k + i / n]).collect::<Vec<_>>(),
                &vec![-0.5; m],
            )
        })
        .collect();

    let (left, lt) = operand("left", &a, &[m, k], (brain, false));
    let (right, rt) = operand("right", &b, &[k, n], (brain, false));

    Scenario {
        name: format!("half_{}_k{k}", if brain { "bf16" } else { "f16" }),
        fixture: Fixture::new(vec![left, right], vec![lt, rt]),
        output: packed(&out, &[m, n], brain, false),
        gradients: vec![
            packed(&ga, &[m, k], brain, false),
            packed(&gb, &[k, n], brain, false),
        ],
        attributes: vec![],
        seed: vec![-0.5; m * n],
        brain,
    }
}
