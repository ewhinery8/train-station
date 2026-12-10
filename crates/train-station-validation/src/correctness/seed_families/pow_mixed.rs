//! Mixed tensor powers use the existing pow recipe with promoted independent targets.

use crate::contract::{PowValidation, ValidationOperation};
use crate::correctness::oracle::{
    OracleStatus, Target, WideOperand, forward_targets_with, score_targets, vjp_targets_with,
};
use crate::correctness::shipping::{FORWARD_CHECKS, VJP_CHECKS};
use crate::correctness::{EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(in crate::correctness) const PREFIX: &str = "mixed_pow_";

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::correctness) struct Scenario {
    pub dtypes: [&'static str; 2],
    pub layout: &'static str,
    pub gradient: bool,
}

pub(in crate::correctness) fn scenarios() -> Vec<Scenario> {
    let mut rows = Vec::new();
    for dtypes in [
        ["f32", "i64"],
        ["i64", "f32"],
        ["i32", "f32"],
        ["f32", "i32"],
        ["f32", "f64"],
        ["f64", "f32"],
    ] {
        for layout in [
            "broadcast",
            "rank_zero_left",
            "rank_zero_right",
            "empty",
            "offset",
        ] {
            for gradient in [false, true] {
                rows.push(Scenario {
                    dtypes,
                    layout,
                    gradient,
                });
            }
        }
        for layout in ["special", "precision"] {
            rows.push(Scenario {
                dtypes,
                layout,
                gradient: false,
            });
        }
    }
    rows
}

impl Scenario {
    pub fn name(self) -> String {
        format!(
            "{PREFIX}{}_{}_{}",
            self.dtypes[0], self.dtypes[1], self.layout
        )
    }

    pub fn dtype(self) -> &'static str {
        if (self.dtypes.contains(&"f64") && !self.layout.starts_with("rank_zero_"))
            || (self.layout == "rank_zero_left" && self.dtypes[1] == "f64")
            || (self.layout == "rank_zero_right" && self.dtypes[0] == "f64")
        {
            "f64"
        } else {
            "f32"
        }
    }

    pub fn shapes(self) -> [Vec<usize>; 2] {
        match self.layout {
            "broadcast" => [vec![2, 1], vec![1, 3]],
            "rank_zero_left" => [vec![], vec![3]],
            "rank_zero_right" => [vec![3], vec![]],
            "empty" => [vec![0, 1], vec![1, 3]],
            "special" => [vec![8], vec![8]],
            _ => [vec![19], vec![19]],
        }
    }

    pub fn output_shape(self) -> Vec<u64> {
        match self.layout {
            "broadcast" => vec![2, 3],
            "empty" => vec![0, 3],
            "rank_zero_left" | "rank_zero_right" => vec![3],
            "special" => vec![8],
            _ => vec![19],
        }
    }

    pub fn operands(self) -> Vec<WideOperand> {
        self.shapes()
            .into_iter()
            .enumerate()
            .map(|(slot, shape)| {
                let values = (0..shape.iter().product())
                    .map(|index| self.value(slot, index))
                    .collect();
                WideOperand {
                    shape,
                    values,
                    wide: self.dtype() == "f64",
                }
            })
            .collect()
    }

    fn value(self, slot: usize, index: usize) -> f64 {
        let value = if self.layout == "special" {
            if slot == 0 && self.dtypes[slot].starts_with('f') {
                [
                    -0.0,
                    0.0,
                    f64::INFINITY,
                    f64::NAN,
                    f64::from(f32::from_bits(1)),
                    f64::from(f32::MAX),
                    -2.0,
                    1.0,
                ][index]
            } else if slot == 0 {
                [0.0, -2.0, 2.0, 1.0, 2.0, 4.0, -2.0, 1.0][index]
            } else {
                [
                    3.0,
                    -1.0,
                    -1.0,
                    0.0,
                    1.0,
                    2.0,
                    if self.dtypes[slot].starts_with('f') {
                        0.5
                    } else {
                        2.0
                    },
                    0.0,
                ][index]
            }
        } else if self.layout == "precision" && self.dtypes[slot] == "f64" {
            if slot == 0 {
                1.0 + 2.0f64.powi(-40)
            } else {
                2.0 + 2.0f64.powi(-40)
            }
        } else if slot == 0 {
            [1.0, 2.0, 4.0][index % 3]
        } else {
            [0.0, 2.0, -1.0][index % 3]
        };
        if self.dtypes[slot] == "f32" || self.dtype() == "f32" {
            f64::from(value as f32)
        } else {
            value
        }
    }

    pub fn fixture(self) -> Fixture {
        let operands = self.operands();
        let bases: Vec<_> = operands
            .iter()
            .enumerate()
            .map(|(slot, operand)| {
                let id = if slot == 0 { "base" } else { "exponent" };
                let mut values = operand.values.clone();
                if self.layout == "offset" {
                    values.splice(..0, [99.0; 3]);
                }

                StorageBase::typed(
                    id,
                    self.dtypes[slot],
                    (
                        if self.layout == "offset" {
                            vec![values.len()]
                        } else {
                            operand.shape.clone()
                        },
                        encode(self.dtypes[slot], &values),
                    ),
                )
            })
            .collect();
        let tensors = bases
            .iter()
            .enumerate()
            .map(|(slot, base)| {
                let width = if matches!(self.dtypes[slot], "f64" | "i64") {
                    8
                } else {
                    4
                };
                let shape = operands[slot].shape.clone();
                let mut stride = width;
                let mut byte_strides = Vec::with_capacity(shape.len());
                for &extent in shape.iter().rev() {
                    byte_strides.push(stride as isize);
                    stride *= extent;
                }

                byte_strides.reverse();
                let offset = self.layout == "offset";
                FixtureTensor::new(
                    base.id(),
                    TensorLayout {
                        shape,
                        byte_strides,
                        byte_offset: if offset { 3 * width } else { 0 },
                    },
                    TensorIdentity {
                        base_id: base.id().to_string(),
                        leaf_id: (self.gradient && self.dtypes[slot].starts_with('f'))
                            .then(|| base.id().to_string()),
                        view_recipe: if offset {
                            ViewRecipe::Slice {
                                dim: 0,
                                start: 3,
                                end: 22,
                            }
                        } else {
                            ViewRecipe::Identity
                        },
                    },
                )
            })
            .collect();
        Fixture::new(bases, tensors)
    }

    pub fn seed(self) -> EncodedTensor {
        let shape = self.output_shape();
        let values: Vec<_> = (0..shape.iter().product::<u64>())
            .map(|index| [0.5, -1.0, 2.0, -0.25, 1.5, -2.0][index as usize % 6])
            .collect();
        EncodedTensor::new(shape, encode(self.dtype(), &values))
    }

    pub fn row(self) -> LedgerRow {
        LedgerRow::new_typed(
            (
                "pow",
                u32::from(self.gradient),
                "pow_mixed_cpu_portable",
                &self.name(),
                self.dtype(),
            ),
            ObligationKind::SupportedDomain,
            (
                ReferenceNote::Available,
                if self.gradient {
                    VJP_CHECKS
                } else {
                    FORWARD_CHECKS
                },
            ),
        )
    }

    pub fn case(self) -> SeedCase {
        let row = self.row();
        let checks = if self.gradient {
            VJP_CHECKS
        } else {
            FORWARD_CHECKS
        };
        SeedCase {
            case_id: format!("pow-{}-{}", self.name(), u32::from(self.gradient)),
            family: "pow".into(),
            path: "pow_mixed_cpu_portable".into(),
            contract: PowValidation::contract(),
            fixture: self.fixture(),
            attributes: Vec::new(),
            scenario: self.name(),
            obligation_ids: vec![row.id().to_string()],
            derivative_order: u32::from(self.gradient),
            expected_error: false,
            expected_error_kind: None,
            seed: None,
            seed_wide: None,
            force_path: None,
            checks: checks.to_vec(),
            equivalence: EquivalenceKind::Direct.as_str(),
            gap: false,
        }
    }

    pub fn output_valid(self, output: &EncodedTensor) -> bool {
        let mut expected = forward_targets_with("pow_f64", &self.operands(), &[]).unwrap();
        if self.dtype() == "f32" {
            for target in &mut expected.targets {
                if let Target::Bounded { exact, .. } = target
                    && !(exact.hi() as f32).is_finite()
                {
                    *target = Target::Narrow(exact.hi());
                    continue;
                }
                narrow_target(target, 1);
            }
        }
        output.shape() == self.output_shape()
            && score_targets(&expected.targets, output.bytes(), self.dtype() == "f32").status
                == OracleStatus::Pass
    }

    pub fn gradients_valid(self, gradients: &[GradSlot]) -> bool {
        if gradients.len() != 2 {
            return false;
        }

        let seed = self.seed();
        let seed = decode(self.dtype(), seed.bytes());
        let targets = vjp_targets_with("pow_f64", &self.operands(), &seed, &[]).unwrap();
        gradients
            .iter()
            .zip(targets)
            .enumerate()
            .all(|(slot, (actual, mut targets))| {
                if !self.dtypes[slot].starts_with('f') {
                    return matches!(actual, GradSlot::Unused);
                }

                let GradSlot::Defined(actual) = actual else {
                    return false;
                };
                let narrow = self.dtypes[slot] == "f32";
                // F32 pow, logarithm and two products round in the promoted dtype;
                // F64 promotion needs only the final primal-width cast.
                let stages = if self.dtype() == "f32" {
                    4
                } else {
                    u64::from(narrow)
                };
                for target in &mut targets.targets {
                    narrow_target(target, stages);
                }

                if self.layout == "offset" {
                    targets.targets.splice(..0, [Target::Bits(0); 3]);
                }

                actual.shape()
                    == if self.layout == "offset" {
                        vec![22]
                    } else {
                        self.shapes()[slot]
                            .iter()
                            .map(|&value| value as u64)
                            .collect::<Vec<_>>()
                    }
                    && score_targets(&targets.targets, actual.bytes(), narrow).status
                        == OracleStatus::Pass
            })
    }
}

fn narrow_target(target: &mut Target, stages: u64) {
    match target {
        Target::Bounded { f32_depth, .. } => *f32_depth += stages,
        Target::Bits(bits) if stages > 0 => *target = Target::Narrow(f64::from_bits(*bits)),
        _ => {}
    }
}

pub(in crate::correctness) fn encode(dtype: &str, values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| match dtype {
            "f32" => (value as f32).to_le_bytes().to_vec(),
            "f64" => value.to_le_bytes().to_vec(),
            "i32" => (value as i32).to_le_bytes().to_vec(),
            "i64" => (value as i64).to_le_bytes().to_vec(),
            _ => unreachable!("mixed pow dtype"),
        })
        .collect()
}

pub(in crate::correctness) fn decode(dtype: &str, bytes: &[u8]) -> Vec<f64> {
    if dtype == "f64" {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&word| f64::from_le_bytes(word))
            .collect()
    } else {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| f64::from(f32::from_le_bytes(word)))
            .collect()
    }
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    scenarios().into_iter().map(Scenario::row).collect()
}

#[cfg(test)]
mod tests;
