//! Mixed-dtype `div_floor` pairs of a half with another float whose result is not a half.
//!
//! The shared half rows keep the cells whose pinned result category and rank rule gives a half
//! (`common` of the operands); the cells below are the rest: an F16 with a BF16 operand of equal
//! rank class, and a half with an F32 or F64 operand that outranks it (a dimensioned wider
//! operand, or two rank-zero operands). The pinned `result_type` promotes them to F32 (two
//! different halves, or a half with F32) or F64, and the kernel is the F32/F64 `div_floor_floating`
//! on the exactly converted operands, so the independent result reuses the `floor_quotient` that
//! the F32/F64 `div_floor` fixtures check against native. Every conversion from a half is exact,
//! so the native result needs no separate expectation: any native difference is its own row.

use crate::Fixture;
use crate::correctness::dtype_half::equality::{Operand, common, pair_fixture};
use crate::correctness::dtype_half::floor_remainder::floor_quotient;
use crate::correctness::oracle::{broadcast_shape, for_each_broadcast};
use crate::worker::EncodedTensor;

/// Dividend values: exact, negative, zero, nonfinite and signed-zero cells.
const FIRST: [f64; 6] = [5.5, -7.0, 0.0, f64::INFINITY, f64::NAN, -0.0];

/// Divisor values: inexact fraction, exact, signed zero, negative, unit and a second fraction.
const SECOND: [f64; 6] = [0.3, 2.0, -0.0, -3.0, 1.0, 0.7];

/// One mixed pair with its independent promoted result.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub name: String,
    /// The half operand's dtype (the other is `other`).
    pub half: &'static str,
    pub other: &'static str,
    /// The promoted result dtype: `f32` or `f64`.
    pub result: &'static str,
    pub fixture: Fixture,
    pub expected: EncodedTensor,
}

fn elements(result: &'static str, operands: [&Operand; 2]) -> EncodedTensor {
    let shapes = [operands[0].shape.clone(), operands[1].shape.clone()];
    let [dividends, divisors] = operands.map(|operand| operand.values(result, false));
    let mut bytes = Vec::new();

    for_each_broadcast(&shapes, |_, first, second| {
        if result == "f32" {
            let quotient = floor_quotient(dividends[first] as f32, divisors[second] as f32);
            bytes.extend(quotient.to_le_bytes());
        } else {
            let quotient = floor_quotient(dividends[first], divisors[second]);
            bytes.extend(quotient.to_le_bytes());
        }
    });
    let shape = broadcast_shape(&shapes);

    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}

fn scenario(
    name: String,
    (half, other): (&'static str, &'static str),
    operands: [&Operand; 2],
) -> Option<Scenario> {
    let result = common(operands[0], operands[1], false);
    if matches!(result, "f16" | "bf16") {
        return None;
    }

    Some(Scenario {
        name,
        half,
        other,
        result,
        fixture: pair_fixture(operands[0], operands[1]),
        expected: elements(result, operands),
    })
}

/// Every mixed pair: both orders of the rank-zero and vector layouts, and a broadcast pair.
pub fn scenarios() -> Vec<Scenario> {
    let mut rows = Vec::new();

    for (half, others) in [
        ("f16", ["bf16", "f32", "f64"]),
        ("bf16", ["f16", "f32", "f64"]),
    ] {
        for other in others {
            for (first_zero, second_zero) in
                [(false, false), (true, true), (false, true), (true, false)]
            {
                for reverse in [false, true] {
                    let first = Operand::new(half, if first_zero { &[] } else { &[6] }, &FIRST);
                    let second = Operand::new(other, if second_zero { &[] } else { &[6] }, &SECOND);

                    let operands = if reverse {
                        [&second, &first]
                    } else {
                        [&first, &second]
                    };

                    let name = format!(
                        "half_div_floor_mixed_{half}_{other}_z{first_zero}_z{second_zero}_reverse{reverse}"
                    );

                    rows.extend(scenario(name, (half, other), operands));
                }
            }

            let first = Operand::new(half, &[2, 1], &FIRST);
            let second = Operand::new(other, &[3], &SECOND);
            let name = format!("half_div_floor_mixed_{half}_{other}_broadcast");
            rows.extend(scenario(name, (half, other), [&first, &second]));
        }
    }

    rows
}

#[cfg(test)]
mod tests;
