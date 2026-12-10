//! Integer contractions wrap each K product and final bias. Empty K writes zero or bias.
//! LibTorch CPU answers u8/i8/i16/i32/i64; other widths retain reference-gap rows.

use crate::contract::libtorch_refusals::libtorch_refuses;
use crate::correctness::ObligationKind;
use crate::correctness::cases::SeedCase;
use crate::correctness::oracle::ForceConfig;
use crate::correctness::oracle::int_cast::numeric;
use crate::correctness::oracle::int_exact::{IntSpec, Wide};

use super::{Expect, Operand, Scenario};

mod shapes;

const WIDTHS: &[&str] = &[
    "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

pub(super) fn is_family(family: &str) -> bool {
    matches!(family, "matmul_int" | "bmm_int" | "linear_int")
}

pub(super) fn force_configs(case: &SeedCase) -> Vec<ForceConfig> {
    let name = match case.family.as_str() {
        "matmul_int" => "matmul_int_cpu_portable",
        "bmm_int" => "bmm_int_cpu_portable",
        "linear_int" => "linear_int_cpu_portable",
        _ => return Vec::new(),
    };

    let configs = vec![ForceConfig::path(name, "1.0.0", true)];
    #[cfg(feature = "parallel")]
    let configs = {
        let mut configs = configs;
        let runtime = train_station::default_runtime().expect("default validation runtime");
        let executor = runtime.cpu_executor();
        let hardware = executor.hardware();
        let limit = hardware
            .physical_core_count()
            .unwrap_or(hardware.logical_processor_count())
            .min(executor.worker_capacity() as u32)
            .min(4);
        for (schedule, workers) in [("team2-int-columns", 2), ("team4-int-columns", 4)] {
            if workers <= limit {
                configs.push(ForceConfig::scheduled(
                    name,
                    "1.0.0",
                    (schedule.into(), workers),
                ));
            }
        }
        configs
    };

    configs
}

pub(super) fn family(family: &str) -> Vec<Scenario> {
    match family {
        "matmul_int" => WIDTHS.iter().flat_map(|dtype| matmul(dtype)).collect(),
        "bmm_int" => WIDTHS.iter().flat_map(|dtype| bmm(dtype)).collect(),
        "linear_int" => WIDTHS.iter().flat_map(|dtype| linear(dtype)).collect(),
        _ => Vec::new(),
    }
}

fn matmul(dtype: &'static str) -> Vec<Scenario> {
    let exact = square(dtype);

    vec![
        value(
            "matmul",
            dtype,
            "exact",
            exact.operands(false),
            &[2, 2],
            exact.bytes(),
        ),
        value(
            "matmul",
            dtype,
            "wrap",
            vec![
                operand("left", dtype, &[2], &[encode_max(dtype), encode(dtype, 1)]),
                operand("right", dtype, &[2], &[encode(dtype, 2), encode(dtype, 1)]),
            ],
            &[],
            dot(
                dtype,
                &encode_max(dtype),
                &encode(dtype, 2),
                &encode(dtype, 1),
                None,
            ),
        ),
        value(
            "matmul",
            dtype,
            "empty_k",
            vec![
                operand("left", dtype, &[2, 0], &[]),
                operand("right", dtype, &[0, 3], &[]),
            ],
            &[2, 3],
            zeros(dtype, 6),
        ),
        value(
            "matmul",
            dtype,
            "strided",
            exact.operands(true),
            &[2, 2],
            exact.bytes(),
        ),
    ]
    .into_iter()
    .chain(shapes::matmul(dtype))
    .collect()
}

fn bmm(dtype: &'static str) -> Vec<Scenario> {
    let left = [1, 2, 3, 4].map(|value| encode(dtype, value));
    let right = [5, 6, 7, 8].map(|value| encode(dtype, value));

    let mut bytes = gemm_bytes(Contraction {
        dtype,
        rows: 1,
        cols: 1,
        k: 2,
        left: &left[..2],
        right: &right[..2],
        weight: false,
        bias: None,
    });
    bytes.extend(gemm_bytes(Contraction {
        dtype,
        rows: 1,
        cols: 1,
        k: 2,
        left: &left[2..],
        right: &right[2..],
        weight: false,
        bias: None,
    }));

    vec![
        value(
            "bmm",
            dtype,
            "exact",
            vec![
                operand("left", dtype, &[2, 1, 2], &left),
                operand("right", dtype, &[2, 2, 1], &right),
            ],
            &[2, 1, 1],
            bytes,
        ),
        value(
            "bmm",
            dtype,
            "wrap",
            vec![
                operand(
                    "left",
                    dtype,
                    &[1, 1, 2],
                    &[encode_max(dtype), encode(dtype, 1)],
                ),
                operand(
                    "right",
                    dtype,
                    &[1, 2, 1],
                    &[encode(dtype, 2), encode(dtype, 1)],
                ),
            ],
            &[1, 1, 1],
            dot(
                dtype,
                &encode_max(dtype),
                &encode(dtype, 2),
                &encode(dtype, 1),
                None,
            ),
        ),
        value(
            "bmm",
            dtype,
            "empty_k",
            vec![
                operand("left", dtype, &[1, 2, 0], &[]),
                operand("right", dtype, &[1, 0, 3], &[]),
            ],
            &[1, 2, 3],
            zeros(dtype, 6),
        ),
    ]
}

fn linear(dtype: &'static str) -> Vec<Scenario> {
    let input = [encode(dtype, 1), encode(dtype, 2)];
    let weight = [encode(dtype, 3), encode(dtype, 4)];
    let bias = [encode(dtype, 5)];
    let max = encode_max(dtype);
    let one = encode(dtype, 1);
    let two = encode(dtype, 2);
    let vector = [1, 2, 3, 4].map(|value| encode(dtype, value));
    let ones = std::array::from_fn::<_, 4, _>(|_| encode(dtype, 1));

    vec![
        value(
            "linear",
            dtype,
            "exact",
            vec![
                operand("input", dtype, &[1, 2], &input),
                operand("weight", dtype, &[1, 2], &weight),
                operand("bias", dtype, &[1], &bias),
            ],
            &[1, 1],
            gemm_bytes(Contraction {
                dtype,
                rows: 1,
                cols: 1,
                k: 2,
                left: &input,
                right: &weight,
                weight: true,
                bias: Some(&bias),
            }),
        ),
        value(
            "linear",
            dtype,
            "wrap",
            vec![
                operand("input", dtype, &[1, 2], &[max.clone(), one.clone()]),
                operand("weight", dtype, &[1, 2], &[two.clone(), one.clone()]),
                operand("bias", dtype, &[1], std::slice::from_ref(&one)),
            ],
            &[1, 1],
            dot(dtype, &max, &two, &one, Some(&one)),
        ),
        value(
            "linear",
            dtype,
            "empty_k",
            vec![
                operand("input", dtype, &[2, 0], &[]),
                operand("weight", dtype, &[3, 0], &[]),
                operand(
                    "bias",
                    dtype,
                    &[3],
                    &[encode(dtype, 1), encode(dtype, 2), encode(dtype, 3)],
                ),
            ],
            &[2, 3],
            gemm_bytes(Contraction {
                dtype,
                rows: 2,
                cols: 3,
                k: 0,
                left: &[],
                right: &[],
                weight: true,
                bias: Some(&[encode(dtype, 1), encode(dtype, 2), encode(dtype, 3)]),
            }),
        ),
        value(
            "linear",
            dtype,
            "vector",
            vec![
                operand("input", dtype, &[4], &vector),
                operand("weight", dtype, &[4], &ones),
            ],
            &[],
            gemm_bytes(Contraction {
                dtype,
                rows: 1,
                cols: 1,
                k: 4,
                left: &vector,
                right: &ones,
                weight: true,
                bias: None,
            }),
        ),
    ]
}

struct Square {
    dtype: &'static str,
    left: [Vec<u8>; 4],
    right: [Vec<u8>; 4],
}

impl Square {
    fn operands(&self, strided: bool) -> Vec<Operand> {
        let right = operand("right", self.dtype, &[2, 2], &self.right);
        vec![
            operand("left", self.dtype, &[2, 2], &self.left),
            if strided { right.transposed() } else { right },
        ]
    }

    fn bytes(&self) -> Vec<u8> {
        gemm_bytes(Contraction {
            dtype: self.dtype,
            rows: 2,
            cols: 2,
            k: 2,
            left: &self.left,
            right: &self.right,
            weight: false,
            bias: None,
        })
    }
}

fn square(dtype: &'static str) -> Square {
    Square {
        dtype,
        left: [1, 2, 3, 4].map(|value| encode(dtype, value)),
        right: [5, 6, 7, 8].map(|value| encode(dtype, value)),
    }
}

struct Contraction<'a> {
    dtype: &'a str,
    rows: usize,
    cols: usize,
    k: usize,
    left: &'a [Vec<u8>],
    right: &'a [Vec<u8>],
    /// Weight is `[N, K]`; matmul and bmm use `[K, N]`.
    weight: bool,
    bias: Option<&'a [Vec<u8>]>,
}

fn gemm_bytes(contraction: Contraction<'_>) -> Vec<u8> {
    let spec = spec_of(contraction.dtype);
    let mut out = Vec::new();

    for row in 0..contraction.rows {
        for col in 0..contraction.cols {
            let mut acc = Wide::ZERO;
            for step in 0..contraction.k {
                let factor =
                    Wide::from_bytes(&contraction.left[row * contraction.k + step], spec.signed);
                let index = if contraction.weight {
                    col * contraction.k + step
                } else {
                    step * contraction.cols + col
                };
                let other = Wide::from_bytes(&contraction.right[index], spec.signed);
                acc = acc.add(factor.mul(other)).wrapped(spec);
            }

            if let Some(bias) = contraction.bias {
                acc = acc
                    .add(Wide::from_bytes(&bias[col], spec.signed))
                    .wrapped(spec);
            }

            out.extend(acc.to_bytes(spec));
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn dot(dtype: &str, max: &[u8], two: &[u8], one: &[u8], bias: Option<&[u8]>) -> Vec<u8> {
    let left = [max.to_vec(), one.to_vec()];
    let right = [two.to_vec(), one.to_vec()];
    let stored = bias.map(|bytes| vec![bytes.to_vec()]);

    gemm_bytes(Contraction {
        dtype,
        rows: 1,
        cols: 1,
        k: 2,
        left: &left,
        right: &right,
        weight: false,
        bias: stored.as_deref(),
    })
}

#[allow(clippy::too_many_arguments)]
fn value(
    operation: &str,
    dtype: &'static str,
    name: &str,
    operands: Vec<Operand>,
    shape: &[usize],
    bytes: Vec<u8>,
) -> Scenario {
    let mut scenario = Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (operands, Vec::new()),
        (
            Expect::Value {
                shape: shape.to_vec(),
                bytes,
            },
            !libtorch_refuses(operation, dtype, false),
        ),
    )
    .invariant();

    if !scenario.reference {
        scenario.kind = ObligationKind::ReferenceGap;
    }

    scenario
}

#[allow(clippy::too_many_arguments)]
fn operand(name: &str, dtype: &str, shape: &[usize], elements: &[Vec<u8>]) -> Operand {
    Operand::new(name, dtype, shape, elements)
}

fn spec_of(dtype: &str) -> IntSpec {
    numeric(dtype).int_spec().expect("integer dtype")
}

fn encode(dtype: &str, value: i128) -> Vec<u8> {
    let spec = spec_of(dtype);
    Wide::from_i128(value).to_bytes(spec)
}

fn encode_max(dtype: &str) -> Vec<u8> {
    let spec = spec_of(dtype);
    Wide::max_of(spec).to_bytes(spec)
}

fn zeros(dtype: &str, count: usize) -> Vec<u8> {
    vec![0; count * numeric(dtype).width()]
}

#[cfg(test)]
mod tests;
