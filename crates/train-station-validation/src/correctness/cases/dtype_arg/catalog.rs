//! Encoding, comparison, scenarios and seed cases for the `dtype=` argument families.

use super::{DtypeArg, OPERATIONS, PAIRS, families, family_of};
use crate::correctness::LedgerRow;
use crate::worker::GradSlot;

/// Round `value` to `dtype` (`f64`, `f32` or `f16`).
pub(in crate::correctness) fn round_to(dtype: &str, value: f64) -> f64 {
    match dtype {
        "f64" | "c128" => value,
        "f16" => crate::correctness::dtype_half::decode(
            crate::correctness::dtype_half::encode(value, false),
            false,
        ),
        _ => f64::from(value as f32),
    }
}

/// Little-endian storage of `values` in `dtype`.
pub(in crate::correctness) fn encode(dtype: &str, values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| match dtype {
            "f64" | "c128" => value.to_le_bytes().to_vec(),
            "f32" | "c64" => (value as f32).to_le_bytes().to_vec(),
            "f16" => crate::correctness::dtype_half::encode(value, false)
                .to_le_bytes()
                .to_vec(),
            _ => (value as i64).to_le_bytes().to_vec(),
        })
        .collect()
}

/// Inverse of [`encode`] for the floating dtypes this family publishes.
pub(in crate::correctness) fn decode(dtype: &str, bytes: &[u8]) -> Vec<f64> {
    match dtype {
        "f64" | "c128" => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| f64::from_le_bytes(*word))
            .collect(),
        "f16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| crate::correctness::dtype_half::decode(u16::from_le_bytes(*word), false))
            .collect(),
        _ => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f64::from(f32::from_le_bytes(*word)))
            .collect(),
    }
}

/// Whether `actual` matches `expected` within `tolerance` target epsilons (zero is exact);
/// NaN matches NaN and signed zeros must agree when exact.
pub(in crate::correctness) fn close(dtype: &str, values: (&[f64], &[f64]), tolerance: f64) -> bool {
    let (actual, expected) = values;
    let epsilon = match dtype {
        "f64" | "c128" => f64::EPSILON,
        "f16" => 2.0f64.powi(-10),
        _ => f64::from(f32::EPSILON),
    };
    let scale = expected
        .iter()
        .filter(|value| value.is_finite())
        .fold(1.0f64, |peak, value| peak.max(value.abs()));

    actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(&left, &right)| {
            if left.is_nan() || right.is_nan() {
                left.is_nan() && right.is_nan()
            } else if tolerance == 0.0 {
                left.to_bits() == right.to_bits()
            } else if left.is_infinite() || right.is_infinite() {
                left == right
            } else {
                (left - right).abs() <= tolerance * epsilon * scale
            }
        })
}

/// Whether the gradient slots agree within the dtype allowance of the input and the target.
pub(in crate::correctness) fn close_grads(
    scenario: &DtypeArg,
    actual: &[GradSlot],
    expected: &[GradSlot],
) -> bool {
    let ([GradSlot::Defined(actual)], [GradSlot::Defined(expected)]) = (actual, expected) else {
        return false;
    };
    if actual.shape() != expected.shape() {
        return false;
    }

    if scenario.input.starts_with('c') {
        return close(
            scenario.input,
            (
                &decode(scenario.input, actual.bytes()),
                &decode(scenario.input, expected.bytes()),
            ),
            4.0,
        );
    }

    let actual = decode(scenario.input, actual.bytes());
    let expected = decode(scenario.input, expected.bytes());

    if scenario.input == "f64" {
        return close("f64", (&actual, &expected), 4.0);
    }
    let input_eps = if scenario.input == "f16" {
        2.0f64.powi(-10)
    } else {
        f64::from(f32::EPSILON)
    };

    let scale = expected
        .iter()
        .fold(1.0f64, |peak, value| peak.max(value.abs()));

    actual.len() == expected.len()
        && actual
            .iter()
            .zip(&expected)
            .all(|(&left, &right)| (left - right).abs() <= (2.0 * input_eps + 1e-5) * scale)
}

pub(in crate::correctness) fn scenarios(family: &str) -> Vec<DtypeArg> {
    let Some(operation) = OPERATIONS
        .into_iter()
        .find(|&operation| family_of(operation) == Some(family))
    else {
        return Vec::new();
    };

    let mut scenarios = Vec::new();

    if matches!(operation, "sum_dims" | "mean" | "product") {
        for layout in ["n10_scalar", "n10_heap_rank", "n10_large_empty"] {
            for gradient in [false, true] {
                scenarios.push(DtypeArg {
                    operation,
                    input: "f64",
                    output: "f64",
                    layout,
                    gradient,
                });
            }
        }
    }

    let complex = if operation == "norm" {
        &[("c64", "c64"), ("c64", "c128"), ("c128", "c128")][..]
    } else {
        &[]
    };

    for (input, output) in PAIRS.into_iter().chain(complex.iter().copied()) {
        if operation == "norm" && input == "i64" {
            continue;
        }

        let float = input != "i64";
        let layouts: &[&str] = if float {
            &["empty", "singleton", "tail", "extreme", "nan", "infinite"]
        } else {
            &["empty", "singleton", "tail", "extreme"]
        };

        for &layout in layouts {
            scenarios.push(DtypeArg {
                operation,
                input,
                output,
                layout,
                gradient: false,
            });
        }

        if float {
            scenarios.push(DtypeArg {
                operation,
                input,
                output,
                layout: "tail",
                gradient: true,
            });
        }

        if input.starts_with('c') {
            for layout in [
                "n10_scalar",
                "n10_heap_rank",
                "n10_mixed_axes",
                "n10_large_empty",
            ] {
                for gradient in [false, true] {
                    scenarios.push(DtypeArg {
                        operation,
                        input,
                        output,
                        layout,
                        gradient,
                    });
                }
            }
        }
    }

    scenarios
}

/// Ledger rows of every `dtype=` family.
pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    families()
        .into_iter()
        .flat_map(scenarios)
        .map(|scenario| scenario.row_ledger())
        .collect()
}

/// Seed cases of one family; the executor supplies the cotangent from [`DtypeArg::seed`].
pub(in crate::correctness) fn cases(family: &str) -> Vec<crate::correctness::cases::SeedCase> {
    use crate::contract::{
        CumProdValidation, CumSumValidation, LogSoftmaxValidation, MeanValidation, NormValidation,
        ProductValidation, SoftmaxValidation, SumDimsValidation, ValidationOperation,
    };
    use crate::correctness::EquivalenceKind;
    use crate::correctness::cases::{OrderSpec, order_case};

    scenarios(family)
        .into_iter()
        .map(|scenario| {
            let row = scenario.row_ledger();

            let contract = match scenario.operation {
                "sum_dims" => SumDimsValidation::contract(),
                "mean" => MeanValidation::contract(),
                "product" => ProductValidation::contract(),
                "norm" => NormValidation::contract(),
                "cumsum" => CumSumValidation::contract(),
                "cumprod" => CumProdValidation::contract(),
                "softmax" => SoftmaxValidation::contract(),
                _ => LogSoftmaxValidation::contract(),
            };
            let contract = match scenario.input {
                "c64" => contract.dtypes(&["c64"]),
                "c128" => contract.dtypes(&["c128"]),
                _ => contract,
            };

            let mut case = order_case(
                contract,
                (family, scenario.path(), &scenario.name()),
                OrderSpec {
                    fixture: &scenario.fixture(),
                    attributes: scenario.attributes(),
                    derivative_order: u32::from(scenario.gradient),
                    seed: None,
                    expected_error: false,
                    checks: row.checks(),
                    equivalence: EquivalenceKind::Direct,
                },
            );

            case.obligation_ids = vec![row.id().into()];
            case
        })
        .collect()
}
