//! Typed scatter fixtures, encoded truth and additive shipping cells.

use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;

#[cfg(test)]
mod tests;

/// Typed fixtures are separate from the frozen F32 scenario names above.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(in crate::correctness) struct TypedScatter {
    pub family: &'static str,
    pub dtype: &'static str,
    pub layout: &'static str,
    pub gradient: bool,
    index_i32: bool,
}

impl TypedScatter {
    pub fn name(&self) -> String {
        let index_suffix = if self.index_i32 { "_i32" } else { "" };
        format!(
            "typed_scatter_{}_{}{index_suffix}_{}",
            self.dtype,
            self.layout,
            u8::from(self.gradient)
        )
    }

    #[inline]
    pub fn path(&self) -> &'static str {
        if self.family == "scatter" {
            "scatter_cpu"
        } else {
            "scatter_add_cpu"
        }
    }

    pub fn has_reference(&self) -> bool {
        crate::contract::libtorch_gaps::libtorch_answers(self.family, self.dtype)
    }

    pub fn has_bfloat16_recopy_divergence(&self) -> bool {
        self.dtype == "bf16" && self.layout == "edges" && !self.gradient
    }

    pub fn indices(&self) -> Vec<usize> {
        match self.layout {
            "empty" => vec![],
            "singleton" => vec![0],
            "duplicates" | "round_once" | "negative_zero" => vec![0; 3],
            _ => (0..if self.gradient || self.index_i32 {
                17
            } else {
                19
            })
                .map(|index| (index * 7 + 3) % 17)
                .collect(),
        }
    }

    #[inline]
    fn count(&self) -> usize {
        if self.layout == "singleton" { 1 } else { 17 }
    }

    fn values(&self, source: bool) -> Vec<(f64, f64)> {
        let count = if source {
            self.indices().len()
        } else {
            self.count()
        };

        (0..count)
            .map(|index| {
                let real = if self.layout == "negative_zero" {
                    -0.0
                } else if self.layout == "round_once" {
                    let large = if self.dtype == "f16" { 2048.0 } else { 256.0 };
                    if source {
                        [1.0, 1.0, -large][index]
                    } else {
                        large
                    }
                } else if self.layout == "edges" {
                    [-0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0][index % 5]
                } else {
                    (index % 5 + 1) as f64
                };
                (
                    real,
                    if self.dtype.starts_with('c') {
                        -(index as f64 % 3.0)
                    } else {
                        0.0
                    },
                )
            })
            .collect()
    }

    pub fn fixture(&self) -> crate::Fixture {
        use crate::correctness::operand_view::Read;
        use crate::{Fixture, StorageBase};

        let indices = self.indices();
        let target = typed_bytes(self.dtype, self.values(false));
        let source = typed_bytes(self.dtype, self.values(true));
        let (index_dtype, index) = if self.index_i32 {
            (
                "i32",
                indices
                    .iter()
                    .flat_map(|&index| (index as i32).to_le_bytes())
                    .collect(),
            )
        } else {
            (
                "i64",
                indices
                    .iter()
                    .flat_map(|&index| (index as i64).to_le_bytes())
                    .collect(),
            )
        };

        let bases = vec![
            StorageBase::typed("target", self.dtype, (vec![self.count()], target)),
            StorageBase::typed("index", index_dtype, (vec![indices.len()], index)),
            StorageBase::typed("source", self.dtype, (vec![indices.len()], source)),
        ];

        let tensors = bases
            .iter()
            .map(|base| {
                Read::Identity.tensor(
                    (base.shape(), crate::fixture::width_of_name(base.dtype())),
                    (
                        base.id(),
                        base.id(),
                        (base.id() != "index" && self.gradient)
                            .then(|| format!("{}_leaf", base.id())),
                    ),
                )
            })
            .collect();

        Fixture::new(bases, tensors)
    }

    pub fn seed_values(&self) -> Vec<(f64, f64)> {
        (0..self.count())
            .map(|index| {
                let real = if index == 0 {
                    -0.0
                } else {
                    (index as f64 + 1.0) * 0.25
                };
                (
                    real,
                    if self.dtype.starts_with('c') {
                        -real
                    } else {
                        0.0
                    },
                )
            })
            .collect()
    }

    pub fn seed(&self) -> crate::worker::EncodedTensor {
        let dtype = if matches!(self.dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.dtype
        };
        crate::worker::EncodedTensor::new(
            vec![self.count() as u64],
            typed_bytes(dtype, self.seed_values()),
        )
    }

    /// Independent row-major definition; fixtures use exact small integer operands.
    pub fn forward(&self) -> crate::worker::EncodedTensor {
        let mut output = self.values(false);
        for (slot, source) in self.indices().into_iter().zip(self.values(true)) {
            if self.family == "scatter" {
                output[slot] = source;
            } else if self.dtype == "bool" {
                // ATen's Bool addition narrows the sum back to a flag: a logical OR.
                output[slot].0 = f64::from(u8::from(output[slot].0 + source.0 != 0.0));
            } else if matches!(self.dtype, "f32" | "f16" | "bf16" | "c64") {
                output[slot] = (
                    f64::from(output[slot].0 as f32 + source.0 as f32),
                    f64::from(output[slot].1 as f32 + source.1 as f32),
                );
            } else {
                output[slot].0 += source.0;
                output[slot].1 += source.1;
            }
        }

        crate::worker::EncodedTensor::new(
            vec![self.count() as u64],
            typed_bytes(self.dtype, output),
        )
    }

    pub fn judge_native_outputs(&self, actual: &[EncodedTensor], expected: &EncodedTensor) -> bool {
        if !self.has_bfloat16_recopy_divergence() {
            return actual == std::slice::from_ref(expected);
        }

        let [actual] = actual else { return false };
        if actual.shape() != expected.shape() || actual.bytes().len() != expected.bytes().len() {
            return false;
        }

        // LibTorch recopies the F32 buffer as BF16 using either DEFAULT or AVX2 conversion.
        // For these packed fixtures each path uses one canonical NaN word throughout the output.

        let (actual, _) = actual.bytes().as_chunks::<2>();
        let (expected, _) = expected.bytes().as_chunks::<2>();
        [0x7fc0u16, 0xffff].into_iter().any(|nan_word| {
            let nan_bytes = nan_word.to_le_bytes();
            actual.iter().zip(expected).all(|(actual, expected)| {
                if u16::from_le_bytes(*expected) & 0x7fff > 0x7f80 {
                    *actual == nan_bytes
                } else {
                    actual == expected
                }
            })
        })
    }

    pub fn gradients(&self) -> Vec<crate::worker::GradSlot> {
        use crate::worker::{EncodedTensor, GradSlot};

        let seed = self.seed_values();
        let mut base = seed.clone();
        let indices = self.indices();
        let mut source = vec![(0.0, 0.0); indices.len()];

        for (position, &slot) in indices.iter().enumerate() {
            if self.family == "scatter" {
                base[slot] = (0.0, 0.0);
            }
            if self.family == "scatter_add" || !indices[position + 1..].contains(&slot) {
                source[position] = seed[slot];
            }
        }

        vec![
            GradSlot::Defined(EncodedTensor::new(
                vec![self.count() as u64],
                typed_bytes(self.dtype, base),
            )),
            GradSlot::Unused,
            GradSlot::Defined(EncodedTensor::new(
                vec![indices.len() as u64],
                typed_bytes(self.dtype, source),
            )),
        ]
    }

    pub fn row(&self) -> LedgerRow {
        let (kind, reference, checks) = if !self.has_reference() {
            (
                ObligationKind::ReferenceGap,
                ReferenceNote::Unavailable,
                TYPED_INDEPENDENT,
            )
        } else if self.gradient && self.family == "scatter" && self.layout == "duplicates" {
            (
                ObligationKind::WorkspaceDivergence,
                ReferenceNote::Available,
                TYPED_DIVERGENT,
            )
        } else if self.has_bfloat16_recopy_divergence() {
            (
                ObligationKind::WorkspaceDivergence,
                ReferenceNote::Available,
                TYPED_FORWARD,
            )
        } else {
            (
                ObligationKind::SupportedDomain,
                ReferenceNote::Available,
                if self.gradient {
                    TYPED_BACKWARD
                } else {
                    TYPED_FORWARD
                },
            )
        };

        LedgerRow::new_typed(
            (
                self.family,
                u32::from(self.gradient),
                self.path(),
                &self.name(),
                self.dtype,
            ),
            kind,
            (reference, checks),
        )
    }
}

const TYPED_FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
const TYPED_BACKWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];

fn typed_bytes(dtype: &str, values: Vec<(f64, f64)>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| {
            if matches!(dtype, "f16" | "bf16") {
                crate::correctness::dtype_half::encode(value.0, dtype == "bf16")
                    .to_le_bytes()
                    .to_vec()
            } else {
                crate::correctness::cases::copy_public::codec::encode(dtype, value)
            }
        })
        .collect()
}

pub(in crate::correctness) fn typed_scenarios(family: &str) -> Vec<TypedScatter> {
    let Some(family) = ["scatter", "scatter_add"]
        .into_iter()
        .find(|&name| name == family)
    else {
        return Vec::new();
    };

    let mut scenarios = Vec::new();
    for &dtype in crate::correctness::cases::selection_typed::DTYPES {
        let differentiable = matches!(dtype, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128");
        for layout in ["empty", "singleton", "tail", "duplicates"] {
            scenarios.push(TypedScatter {
                family,
                dtype,
                layout,
                gradient: false,
                index_i32: false,
            });
            if differentiable {
                scenarios.push(TypedScatter {
                    family,
                    dtype,
                    layout,
                    gradient: true,
                    index_i32: false,
                });
            }
        }
        if differentiable {
            for layout in ["edges", "negative_zero"] {
                scenarios.push(TypedScatter {
                    family,
                    dtype,
                    layout,
                    gradient: false,
                    index_i32: false,
                });
            }
            if family == "scatter_add" && matches!(dtype, "f16" | "bf16") {
                scenarios.push(TypedScatter {
                    family,
                    dtype,
                    layout: "round_once",
                    gradient: false,
                    index_i32: false,
                });
            }
        }
        for gradient in [false, true] {
            if gradient && !differentiable {
                continue;
            }

            scenarios.push(TypedScatter {
                family,
                dtype,
                layout: "tail",
                gradient,
                index_i32: true,
            });
        }
    }

    scenarios
}

/// The executor supplies the encoded cotangent from TypedScatter::seed, including complex parts.
pub(in crate::correctness) fn typed_cases(
    family: &str,
) -> Vec<crate::correctness::cases::SeedCase> {
    use crate::contract::{ScatterAddValidation, ScatterValidation, ValidationOperation};
    use crate::correctness::EquivalenceKind;
    use crate::correctness::cases::{OrderSpec, order_case};

    typed_scenarios(family)
        .into_iter()
        .map(|scenario| {
            let row = scenario.row();
            let contract = if family == "scatter" {
                ScatterValidation::contract()
            } else {
                ScatterAddValidation::contract()
            };

            let mut case = order_case(
                contract,
                (family, scenario.path(), &scenario.name()),
                OrderSpec {
                    fixture: &scenario.fixture(),
                    attributes: 0i64.to_le_bytes().to_vec(),
                    derivative_order: u32::from(scenario.gradient),
                    seed: None,
                    expected_error: false,
                    checks: row.checks(),
                    equivalence: if row.kind() == ObligationKind::WorkspaceDivergence {
                        EquivalenceKind::WorkspaceDivergence
                    } else {
                        EquivalenceKind::Direct
                    },
                },
            );

            case.obligation_ids = vec![row.id().into()];
            case
        })
        .collect()
}

const TYPED_INDEPENDENT: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
const TYPED_DIVERGENT: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];
