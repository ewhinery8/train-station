//! `dtype=` argument fixtures, independent oracle and ledger rows (S17.33).
//!
//! One pseudo-family per operation (`<operation>_with_dtype`) keeps the default-dtype cells of
//! the operation untouched. The representative pairs are F32 to F64, I64 to F32 and F16 to F32;
//! `norm` takes no integer input in LibTorch, so its I64 pair is not claimed. Fixtures use values
//! whose reductions are exact under any accumulation order, so the oracle is the sequential
//! target-precision definition; mean, softmax and log_softmax carry a stated tolerance. Complex
//! norm pairs use exact Pythagorean fixtures and publish the requested dtype's real counterpart.

use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::{EncodedTensor, GradSlot};

mod catalog;
mod complex_norm;
pub(in crate::correctness) use catalog::{
    cases, close, close_grads, decode, encode, ledger_rows, round_to, scenarios,
};

#[cfg(test)]
mod tests;

/// Operations that take the argument, by contract name.
pub(in crate::correctness) const OPERATIONS: [&str; 8] = [
    "sum_dims",
    "mean",
    "product",
    "norm",
    "cumsum",
    "cumprod",
    "softmax",
    "log_softmax",
];

/// Input dtype and requested dtype.
pub(in crate::correctness) const PAIRS: [(&str, &str); 3] =
    [("f32", "f64"), ("i64", "f32"), ("f16", "f32")];

const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
const BACKWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];

/// The pseudo-family of an operation's `dtype=` obligations.
pub(in crate::correctness) fn family_of(operation: &str) -> Option<&'static str> {
    Some(match operation {
        "sum_dims" | "sum" => "sum_dims_with_dtype",
        "mean" => "mean_with_dtype",
        "product" => "product_with_dtype",
        "norm" => "norm_with_dtype",
        "cumsum" => "cumsum_with_dtype",
        "cumprod" => "cumprod_with_dtype",
        "softmax" => "softmax_with_dtype",
        "log_softmax" => "log_softmax_with_dtype",
        _ => return None,
    })
}

/// Every pseudo-family, in operation order.
pub(in crate::correctness) fn families() -> [&'static str; 8] {
    OPERATIONS.map(|operation| family_of(operation).expect("listed operation"))
}

/// One operation, dtype pair and fixture layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::correctness) struct DtypeArg {
    pub operation: &'static str,
    pub input: &'static str,
    pub output: &'static str,
    pub layout: &'static str,
    pub gradient: bool,
}

impl DtypeArg {
    pub fn family(&self) -> &'static str {
        family_of(self.operation).expect("listed operation")
    }

    pub fn name(&self) -> String {
        format!(
            "dtype_arg_{}_to_{}_{}_{}",
            self.input,
            self.output,
            self.layout,
            u8::from(self.gradient)
        )
    }

    /// The dtype-argument kernel the call must select.
    pub fn path(&self) -> &'static str {
        match self.operation {
            "sum_dims" => "sum_dtype_cpu_scalar",
            "mean" => "mean_dtype_cpu_scalar",
            "product" => "product_dtype_cpu_scalar",
            "norm" => "norm_dtype_cpu_scalar",
            "cumsum" => "cumsum_dtype_cpu_scalar",
            "cumprod" => "cumprod_dtype_cpu_scalar",
            "softmax" => "softmax_dtype_cpu_scalar",
            _ => "log_softmax_dtype_cpu_scalar",
        }
    }

    fn reduces(&self) -> bool {
        matches!(self.operation, "sum_dims" | "mean" | "product" | "norm")
    }

    /// Row-major shape, rows and the extent each row reduces or scans.
    fn geometry(&self) -> (Vec<usize>, usize, usize) {
        match self.layout {
            "n10_scalar" => (vec![], 1, 1),
            "n10_heap_rank" | "n10_mixed_axes" => (vec![2, 1, 1, 1, 1, 1, 1, 3, 4], 6, 4),
            "n10_large_empty" => (vec![1 << 30, 1 << 30, 0], 0, 0),
            "empty" => (vec![0], 1, 0),
            "singleton" => (vec![1], 1, 1),
            "tail" => (vec![3, 67], 3, 67),
            _ => (vec![4], 1, 4),
        }
    }

    pub fn output_shape(&self) -> Vec<u64> {
        let (shape, _, _) = self.geometry();
        if self.layout == "n10_large_empty" {
            return vec![0];
        }
        if self.layout == "n10_mixed_axes" {
            return vec![2, 1, 1, 1, 1, 3];
        }
        if !self.reduces() {
            return shape.iter().map(|&extent| extent as u64).collect();
        }
        if shape.len() >= 2 {
            shape[..shape.len() - 1]
                .iter()
                .map(|&extent| extent as u64)
                .collect()
        } else {
            Vec::new()
        }
    }

    /// Values stored in the input dtype (exactly representable there).
    pub fn input_values(&self) -> Vec<f64> {
        if self.input.starts_with('c') {
            return complex_norm::components(self);
        }

        let (_, rows, cols) = self.geometry();
        let integer = self.input == "i64";
        let wide = match self.input {
            "f32" => f64::from(3.0e38f32),
            "f16" => 65504.0,
            _ => i64::MAX as f64,
        };

        let row = |index: usize| -> f64 {
            match self.layout {
                "singleton" => 3.0,
                "extreme" if integer => [wide, -wide, wide, -wide][index],
                "extreme" => [wide, wide, 0.5, 2.0][index],
                "nan" => [f64::NAN, 1.0, 2.0, 3.0][index],
                "infinite" => [f64::INFINITY, 1.0, 2.0, 3.0][index],
                _ => match self.operation {
                    "product" | "cumprod" if integer => [2.0, 1.0, -1.0, 1.0][index % 4],
                    "product" | "cumprod" => [2.0, 0.5, -1.0, 1.0][index % 4],
                    "norm" => match index {
                        2 => 3.0,
                        40 => 4.0,
                        66 => 12.0,
                        _ => 0.0,
                    },
                    "softmax" | "log_softmax" => ((index * 5) % 13) as f64 - 6.0,
                    _ => ((index * 7) % 11) as f64 - 5.0,
                },
            }
        };

        (0..rows)
            .flat_map(|_| (0..cols).map(row))
            .collect::<Vec<_>>()
    }

    /// Target-precision rounding.
    fn round(&self, value: f64) -> f64 {
        round_to(self.output, value)
    }

    /// Input values after the conversion fused into the load.
    fn converted(&self) -> Vec<f64> {
        self.input_values()
            .into_iter()
            .map(|value| {
                if self.input == "i64" {
                    self.round((value as i64) as f32 as f64)
                } else {
                    self.round(value)
                }
            })
            .collect()
    }

    /// The relative-error allowance in units of the target epsilon; zero means exact.
    pub fn tolerance(&self) -> f64 {
        match self.operation {
            "mean" => 2.0,
            "softmax" | "log_softmax" => 64.0,
            _ => 0.0,
        }
    }

    /// Independent definition: sequential target-precision arithmetic per row.
    pub fn expected(&self) -> Vec<f64> {
        if self.input.starts_with('c') {
            return complex_norm::expected(self);
        }

        let (_, rows, cols) = self.geometry();
        let values = self.converted();
        let mut out = Vec::new();

        for row in 0..rows {
            self.row(&values[row * cols..(row + 1) * cols], &mut out);
        }

        out
    }

    fn row(&self, row: &[f64], out: &mut Vec<f64>) {
        let fold = |start: f64, step: &dyn Fn(f64, f64) -> f64| -> f64 {
            row.iter()
                .fold(start, |acc, &value| self.round(step(acc, value)))
        };

        match self.operation {
            "sum_dims" => out.push(fold(0.0, &|acc, value| acc + value)),
            "mean" => {
                let total = fold(0.0, &|acc, value| acc + value);
                out.push(self.round(total / row.len() as f64));
            }
            "product" => out.push(fold(1.0, &|acc, value| acc * value)),
            "norm" => {
                let squares = fold(0.0, &|acc, value| acc + self.round(value * value));
                out.push(self.round(squares.sqrt()));
            }
            "cumsum" | "cumprod" => {
                let mut carry = if self.operation == "cumsum" { 0.0 } else { 1.0 };
                for &value in row {
                    carry = self.round(if self.operation == "cumsum" {
                        carry + value
                    } else {
                        carry * value
                    });
                    out.push(carry);
                }
            }
            _ => {
                let invalid = row
                    .iter()
                    .any(|value| value.is_nan() || *value == f64::INFINITY)
                    || row.iter().all(|value| *value == f64::NEG_INFINITY);
                let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = row.iter().map(|value| (value - peak).exp()).sum();
                for &value in row {
                    out.push(if invalid {
                        f64::NAN
                    } else if self.operation == "softmax" {
                        self.round((value - peak).exp() / total)
                    } else {
                        self.round(value - peak - total.ln())
                    });
                }
            }
        }
    }

    pub fn forward(&self) -> EncodedTensor {
        EncodedTensor::new(
            self.output_shape(),
            encode(self.result_dtype(), &self.expected()),
        )
    }

    pub fn attributes(&self) -> Vec<u8> {
        use train_station::{AxisOptions, NormOptions, ReduceOptions};

        let dtype = match self.output {
            "f64" => &train_station::F64_DTYPE,
            "c64" => &train_station::C64_DTYPE,
            "c128" => &train_station::C128_DTYPE,
            _ => &train_station::F32_DTYPE,
        };

        let (shape, _, _) = self.geometry();
        let dims: Vec<isize> = if self.layout == "n10_large_empty" {
            vec![0, 1]
        } else if self.layout == "n10_mixed_axes" {
            vec![1, 4, 8]
        } else if shape.len() == 2 {
            vec![1]
        } else if shape.len() >= 2 {
            vec![-1]
        } else {
            Vec::new()
        };

        match self.operation {
            "sum_dims" | "mean" | "product" => {
                ReduceOptions::new(dims, false).with_dtype(dtype).encode()
            }
            "norm" => NormOptions::new(
                2.0,
                (!dims.is_empty()).then(|| dims.into_boxed_slice()),
                false,
            )
            .with_dtype(dtype)
            .encode(),
            _ => AxisOptions::new(if shape.len() == 2 { -1 } else { 0 })
                .with_dtype(dtype)
                .encode(),
        }
    }

    pub fn fixture(&self) -> crate::Fixture {
        use crate::correctness::operand_view::Read;
        use crate::{Fixture, StorageBase};

        let (shape, _, _) = self.geometry();
        let base = StorageBase::typed(
            "input",
            self.input,
            (shape, encode(self.input, &self.input_values())),
        );
        let tensor = Read::Identity.tensor(
            (base.shape(), crate::fixture::width_of_name(base.dtype())),
            (
                base.id(),
                base.id(),
                self.gradient.then(|| format!("{}_leaf", base.id())),
            ),
        );

        Fixture::new(vec![base], vec![tensor])
    }

    /// Nonuniform cotangent in the output dtype.
    pub fn seed_values(&self) -> Vec<f64> {
        let count = self.output_shape().iter().product::<u64>() as usize;
        (0..count)
            .map(|index| ((index * 3) % 7) as f64 * 0.25 - 0.5)
            .collect()
    }

    pub fn seed(&self) -> EncodedTensor {
        EncodedTensor::new(
            self.output_shape(),
            encode(self.result_dtype(), &self.seed_values()),
        )
    }

    /// Independent VJP, rounded once to the input dtype.
    pub fn gradients(&self) -> Vec<GradSlot> {
        if self.input.starts_with('c') {
            return complex_norm::gradients(self);
        }

        let (shape, rows, cols) = self.geometry();
        let values = self.converted();
        let seeds = self.seed_values();
        let output = self.expected();
        let mut grad = Vec::with_capacity(values.len());

        for row in 0..rows {
            let inputs = &values[row * cols..(row + 1) * cols];
            let outputs = &output[if self.reduces() {
                row..row + 1
            } else {
                row * cols..(row + 1) * cols
            }];
            let cotangent = &seeds[if self.reduces() {
                row..row + 1
            } else {
                row * cols..(row + 1) * cols
            }];

            for index in 0..cols {
                grad.push(match self.operation {
                    "sum_dims" => cotangent[0],
                    "mean" => cotangent[0] / cols as f64,
                    "product" => {
                        cotangent[0]
                            * inputs
                                .iter()
                                .enumerate()
                                .filter(|&(other, _)| other != index)
                                .map(|(_, value)| value)
                                .product::<f64>()
                    }
                    "norm" => cotangent[0] * inputs[index] / outputs[0],
                    "cumsum" => cotangent[index..].iter().sum(),
                    "cumprod" => (index..cols)
                        .map(|at| cotangent[at] * outputs[at] / inputs[index])
                        .sum(),
                    "softmax" => {
                        let dot: f64 = cotangent
                            .iter()
                            .zip(outputs)
                            .map(|(left, right)| left * right)
                            .sum();
                        outputs[index] * (cotangent[index] - dot)
                    }
                    _ => cotangent[index] - outputs[index].exp() * cotangent.iter().sum::<f64>(),
                });
            }
        }

        let rounded: Vec<f64> = grad
            .iter()
            .map(|&value| round_to(self.input, value))
            .collect();

        vec![GradSlot::Defined(EncodedTensor::new(
            shape.iter().map(|&extent| extent as u64).collect(),
            encode(self.input, &rounded),
        ))]
    }

    pub fn row_ledger(&self) -> LedgerRow {
        LedgerRow::new_typed(
            (
                self.family(),
                u32::from(self.gradient),
                self.path(),
                &self.name(),
                self.output,
            ),
            ObligationKind::SupportedDomain,
            (
                ReferenceNote::Available,
                if self.gradient { BACKWARD } else { FORWARD },
            ),
        )
    }

    #[inline]
    pub fn result_dtype(&self) -> &'static str {
        match self.output {
            "c128" => "f64",
            "c64" => "f32",
            dtype => dtype,
        }
    }
}
