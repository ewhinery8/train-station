//! Boundary shape and seeded-gradient regressions shared by shipped families.

use super::{CheckKind, FORWARD_VALUES, VJP_VALUES};
use crate::contract::MatmulValidation;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::seed_families::{PairBody, forward_case, pair_cases, spec};
use crate::correctness::seed_graphs::{
    packed_bool_one, packed_bool_pair, packed_one, packed_pair_tracking,
};
use crate::correctness::shipping::FORWARD_CHECKS;
use crate::{ValidationError, ValidationOperation};

pub(super) const MATMUL_BENCHMARK: &str = "matmul_benchmark";
pub(super) const MATMUL_BENCHMARK_SHAPES: &[(&str, [usize; 3])] = &[
    ("benchmark_512x512x512", [512, 512, 512]),
    ("benchmark_4x2048x256", [4, 2048, 256]),
];

pub(super) fn matmul_benchmark_cases() -> Result<Vec<SeedCase>, ValidationError> {
    MATMUL_BENCHMARK_SHAPES
        .iter()
        .map(|&(scenario, [rows, depth, columns])| {
            let left = matmul_benchmark_values(rows * depth, 0x7ae1_94bd);
            let right = matmul_benchmark_values(depth * columns, 0xe50d_36cb);
            let fixture = packed_pair_tracking(
                (&[rows, depth], &left),
                (&[depth, columns], &right),
                (false, false),
            )?;

            Ok(order_case(
                MatmulValidation::contract(),
                ("matmul", "matmul_cpu_scalar", scenario),
                spec(
                    &fixture,
                    (Vec::new(), 0, None, false),
                    (FORWARD_CHECKS, EquivalenceKind::Direct),
                ),
            ))
        })
        .collect()
}

fn matmul_benchmark_values(count: usize, mut state: u32) -> Vec<f32> {
    // The historical timing recipe uses ones. Mixed-sign dyadics expose indexing and
    // packing errors while keeping even the longest dot's exact partial sums in F32.
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 25) as f32 - 64.0) * (1.0 / 64.0)
        })
        .collect()
}

pub(super) fn additional_cases(
    operation: &str,
    prototype: &SeedCase,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = Vec::new();
    let contract = prototype.contract;
    let path = prototype.path.as_str();

    let binary_grad = matches!(
        operation,
        "add"
            | "mul"
            | "sub"
            | "div"
            | "pow"
            | "fmod"
            | "atan2"
            | "logaddexp"
            | "maximum"
            | "minimum"
    );

    if binary_grad || matches!(operation, "eq" | "ne" | "lt" | "le" | "gt" | "ge") {
        for &(scenario, left_shape, right_shape, output_numel) in BROADCAST_SHAPES {
            let left = values(left_shape);
            let right = values(right_shape);
            cases.extend(pair_cases(
                contract,
                (operation, path, scenario),
                PairBody {
                    left: (left_shape, &left),
                    right: (right_shape, &right),
                    seed: binary_grad.then(|| seeds(output_numel)),
                    expected_error: false,
                },
            )?);
        }
    } else if operation == "matmul" {
        for &(scenario, left_shape, right_shape, output_numel) in MATMUL_SHAPES {
            let left = values(left_shape);
            let right = values(right_shape);
            cases.extend(pair_cases(
                contract,
                (operation, path, scenario),
                PairBody {
                    left: (left_shape, &left),
                    right: (right_shape, &right),
                    seed: Some(seeds(output_numel)),
                    expected_error: false,
                },
            )?);
        }
    } else if matches!(operation, "logical_and" | "logical_or") {
        for &(scenario, left_shape, right_shape, _) in BROADCAST_SHAPES {
            let left = vec![1; shape_numel(left_shape)];
            let right = vec![0; shape_numel(right_shape)];
            cases.push(forward_case(
                contract,
                (operation, path, scenario),
                packed_bool_pair((left_shape, &left), (right_shape, &right))?,
            ));
        }
    } else if matches!(
        operation,
        "square"
            | "sum"
            | "pow_scalar"
            | "logical_not"
            | "exp"
            | "exp2"
            | "expm1"
            | "log"
            | "log2"
            | "log10"
            | "log1p"
            | "sqrt"
            | "rsqrt"
            | "reciprocal"
            | "abs"
            | "neg"
            | "sign"
            | "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "asinh"
            | "acosh"
            | "atanh"
            | "erf"
            | "erfc"
            | "relu"
            | "sigmoid"
            | "silu"
            | "leaky_relu"
            | "gelu"
            | "clamp"
            | "softmax"
    ) {
        for &(scenario, shape) in UNARY_SHAPES {
            let count = shape_numel(shape);

            if operation == "logical_not" {
                cases.push(forward_case(
                    contract,
                    (operation, path, scenario),
                    packed_bool_one("input", shape, &vec![1; count])?,
                ));
                continue;
            }

            let filled = shape_values(operation, shape);
            let fixture = packed_one("input", shape, &filled)?;
            let seed = seeds(if operation == "sum" { 1 } else { count });

            for order in [0, 1] {
                let checks: &[CheckKind] = if order == 0 {
                    FORWARD_VALUES
                } else {
                    VJP_VALUES
                };
                cases.push(order_case(
                    contract,
                    (operation, path, scenario),
                    spec(
                        &fixture,
                        (
                            prototype.attributes.clone(),
                            order,
                            (order == 1).then(|| seed.clone()),
                            false,
                        ),
                        (checks, EquivalenceKind::Direct),
                    ),
                ));
            }
        }
    }

    Ok(cases)
}

fn values(shape: &[usize]) -> Vec<f32> {
    (0..shape_numel(shape))
        .map(|index| 1.25 + (index % 97) as f32 / 128.0)
        .collect()
}

fn shape_values(operation: &str, shape: &[usize]) -> Vec<f32> {
    let raw = values(shape);
    match operation {
        "asin" | "acos" | "atanh" => raw.iter().map(|value| value * 0.25).collect(),
        _ => raw,
    }
}

fn seeds(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| 0.25 + (index % 7) as f32 * 0.125)
        .collect()
}

const BROADCAST_SHAPES: &[(&str, &[usize], &[usize], usize)] = &[
    ("scalar_pair", &[], &[], 1),
    ("scalar_broadcast", &[], &[2, 3], 6),
    ("size_one", &[1], &[1], 1),
    ("leading_broadcast", &[2, 1, 3], &[3], 6),
    ("empty_broadcast_grad", &[2, 0, 3], &[1, 3], 0),
    ("heap_rank_broadcast", &[2, 1, 1, 1, 1, 1, 1, 1, 3], &[3], 6),
    ("team_tail_grad", &[8193], &[8193], 8193),
    ("team4_grad", &[65536], &[65536], 65536),
];

const MATMUL_SHAPES: &[(&str, &[usize], &[usize], usize)] = &[
    ("vecmat_grad", &[3], &[3, 2], 2),
    ("vector_batched_grad", &[3], &[2, 3, 2], 4),
    ("batched_vector_grad", &[2, 2, 3], &[3], 4),
    ("batch_broadcast_grad", &[2, 1, 2, 3], &[1, 3, 3, 2], 24),
    ("empty_k_grad", &[2, 0], &[0, 3], 6),
    ("empty_batch_grad", &[0, 2, 3], &[1, 3, 2], 0),
    ("tile_team_grad", &[129, 17], &[17, 33], 4257),
    // Rank-3 × rank-2: right operand broadcasts over the batch; K = 257 crosses kc tiles.
    (
        "batched_rhs_broadcast_k257_grad",
        &[2, 33, 257],
        &[257, 35],
        2310,
    ),
    // Forward jobs = M; VJP right_grad jobs = K. Both need ≥ 512 for team4.
    // Issued bytes also clear the bandwidth cap on the forward and both adjoints.
    ("invariance_team", &[512, 512], &[512, 64], 32768),
];

const UNARY_SHAPES: &[(&str, &[usize])] = &[
    ("scalar_grad", &[]),
    ("size_one_grad", &[1]),
    ("empty_grad", &[2, 0, 3]),
    ("heap_rank_grad", &[2, 1, 1, 1, 1, 1, 1, 1, 3]),
    ("team4_grad", &[65536]),
];
