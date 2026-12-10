//! Gather and mask scenarios shared by seed cases and shipping obligations.

use train_station::ErrorKind;

use crate::fixture::width_of_name;

use super::gather_mask_values::{masked_edge, masked_number};

use super::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::correctness::shipping::{
    DISPATCH_CHECKS, ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS, supported_typed,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
    Forward,
    Gradient,
    Error(ErrorKind),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Scenario {
    pub name: &'static str,
    pub dtype: &'static str,
    pub mode: Mode,
}

pub(super) const fn f32_row(name: &'static str, mode: Mode) -> Scenario {
    Scenario {
        name,
        dtype: "f32",
        mode,
    }
}

const fn typed(name: &'static str, dtype: &'static str) -> Scenario {
    Scenario {
        name,
        dtype,
        mode: Mode::Forward,
    }
}

const INDEX: Mode = Mode::Error(ErrorKind::Index);
const SHAPE: Mode = Mode::Error(ErrorKind::Shape);
const DTYPE: Mode = Mode::Error(ErrorKind::Dtype);

pub(super) const GATHER: &[Scenario] = &[
    f32_row("dim0", Mode::Gradient),
    f32_row("dim1_negative_axis", Mode::Gradient),
    f32_row("duplicates", Mode::Gradient),
    f32_row("negative_zero_seed", Mode::Gradient),
    f32_row("nonfinite_values", Mode::Forward),
    f32_row("nonfinite_seed", Mode::Gradient),
    f32_row("transposed_index", Mode::Gradient),
    f32_row("offset_index", Mode::Gradient),
    f32_row("transposed_source", Mode::Gradient),
    f32_row("empty_index", Mode::Gradient),
    f32_row("rank_zero", Mode::Gradient),
    f32_row("row_parallel", Mode::Gradient),
    f32_row("row_parallel_mixed", Mode::Gradient),
    f32_row("row_parallel_strided", Mode::Gradient),
    f32_row("large_index", Mode::Forward),
    typed("i64_source", "i64"),
    typed("bool_source", "bool"),
    f32_row("index_out_of_bounds", INDEX),
    f32_row("negative_index", INDEX),
    f32_row("tail_out_of_bounds", INDEX),
    f32_row("dim_out_of_range", INDEX),
    f32_row("rank_mismatch", SHAPE),
    f32_row("index_dtype", DTYPE),
];

pub(super) const INDEX_SELECT: &[Scenario] = &[
    f32_row("dim0_rows", Mode::Gradient),
    f32_row("dim1_columns", Mode::Gradient),
    f32_row("duplicates_negative_axis", Mode::Gradient),
    f32_row("negative_zero_seed", Mode::Gradient),
    f32_row("nonfinite_values", Mode::Forward),
    f32_row("nonfinite_seed", Mode::Gradient),
    f32_row("transposed_source", Mode::Gradient),
    f32_row("offset_index", Mode::Gradient),
    f32_row("scalar_index", Mode::Gradient),
    f32_row("rank_zero", Mode::Gradient),
    f32_row("empty_result", Mode::Gradient),
    f32_row("row_parallel", Mode::Gradient),
    f32_row("row_parallel_strided", Mode::Gradient),
    f32_row("large_index", Mode::Forward),
    typed("i64_source", "i64"),
    typed("bool_source", "bool"),
    f32_row("index_out_of_bounds", INDEX),
    f32_row("negative_index", INDEX),
    f32_row("tail_out_of_bounds", INDEX),
    f32_row("dim_out_of_range", INDEX),
    f32_row("matrix_index", INDEX),
    f32_row("scalar_source_two_indices", SHAPE),
    f32_row("index_dtype", DTYPE),
];

pub(super) const MASKED_SELECT: &[Scenario] = &[
    f32_row("contiguous", Mode::Gradient),
    f32_row("all_false", Mode::Gradient),
    f32_row("all_true", Mode::Gradient),
    f32_row("empty_source", Mode::Gradient),
    f32_row("rank_zero", Mode::Gradient),
    f32_row("broadcast_mask", Mode::Gradient),
    f32_row("broadcast_source", Mode::Gradient),
    f32_row("broadcast_both", Mode::Gradient),
    f32_row("rank_broadcast", Mode::Gradient),
    f32_row("transposed_mask", Mode::Gradient),
    f32_row("transposed_source", Mode::Gradient),
    f32_row("expanded_mask", Mode::Gradient),
    f32_row("nonfinite_unselected", Mode::Gradient),
    f32_row("nonfinite_selected", Mode::Forward),
    f32_row("negative_zero_seed", Mode::Gradient),
    f32_row("multi_block", Mode::Gradient),
    f32_row("sparse", Mode::Forward),
    f32_row("dense", Mode::Gradient),
    f32_row("block_exact", Mode::Forward),
    f32_row("block_plus_one", Mode::Forward),
    f32_row("multi_block_mixed", Mode::Gradient),
    f32_row("multi_block_source_broadcast", Mode::Gradient),
    f32_row("multi_block_strided", Mode::Gradient),
    typed("i64_source", "i64"),
    typed("bool_source", "bool"),
    f32_row("mask_not_bool", DTYPE),
    f32_row("shapes_do_not_broadcast", SHAPE),
];

pub(super) const MASKED_FILL: &[Scenario] = &[
    f32_row("contiguous", Mode::Gradient),
    f32_row("broadcast_mask", Mode::Gradient),
    f32_row("broadcast_rank", Mode::Gradient),
    f32_row("all_true", Mode::Gradient),
    f32_row("all_false", Mode::Gradient),
    f32_row("empty", Mode::Gradient),
    f32_row("rank_zero", Mode::Gradient),
    f32_row("transposed_source", Mode::Gradient),
    f32_row("transposed_mask", Mode::Gradient),
    f32_row("expanded_mask", Mode::Gradient),
    f32_row("negative_zero", Mode::Gradient),
    f32_row("nonfinite_value", Mode::Forward),
    f32_row("nonfinite_source", Mode::Gradient),
    f32_row("infinite_value", Mode::Gradient),
    f32_row("signed_seed", Mode::Gradient),
    f32_row("offset_source", Mode::Gradient),
    f32_row("offset_mask", Mode::Gradient),
    f32_row("empty_broadcast", Mode::Gradient),
    f32_row("row_parallel", Mode::Gradient),
    f32_row("row_parallel_mixed", Mode::Gradient),
    f32_row("row_parallel_strided", Mode::Gradient),
    f32_row("mask_not_bool", DTYPE),
    f32_row("mask_larger_than_target", SHAPE),
    f32_row("target_larger_than_mask", SHAPE),
];

pub(super) fn matrix(family: &str) -> (&'static [Scenario], &'static str) {
    match family {
        "gather" => (GATHER, "gather_cpu"),
        "index_select" => (INDEX_SELECT, "index_select_cpu"),
        "masked_select" => (MASKED_SELECT, "masked_select_cpu"),
        _ => (MASKED_FILL, "masked_fill_cpu"),
    }
}

pub(super) fn push_gather_mask(rows: &mut Vec<LedgerRow>) {
    for family in ["gather", "index_select", "masked_select", "masked_fill"] {
        let (scenarios, path) = matrix(family);
        for scenario in scenarios {
            let row = |order, checks| {
                supported_typed((family, order, path, scenario.name, scenario.dtype), checks)
            };
            match scenario.mode {
                Mode::Forward => rows.push(row(0, FORWARD_CHECKS)),
                Mode::Gradient => {
                    rows.push(row(0, FORWARD_CHECKS));
                    rows.push(row(1, VJP_CHECKS));
                }
                Mode::Error(_) => rows.push(row(0, ERROR_CHECKS)),
            }
        }

        rows.push(LedgerRow::new_typed(
            (family, 0, path, "automatic", "f32"),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, DISPATCH_CHECKS),
        ));

        // LibTorch has no negative strides: the candidate alone runs a reversed source.
        rows.push(LedgerRow::new_typed(
            (family, 0, path, "negative_stride", "f32"),
            ObligationKind::ReferenceGap,
            (ReferenceNote::NormalizedOracle, &[CheckKind::Alias]),
        ));
    }

    rows.extend(
        masked_scenarios("")
            .into_iter()
            .flat_map(|scenario| scenario.rows()),
    );
}

/// Independent byte-selection expectations for every built-in masked value dtype.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct MaskedDtypeScenario {
    pub family: &'static str,
    pub dtype: &'static str,
    pub count: usize,
    /// Percent of selected positions for a density scenario; `None` is the typed cycle.
    pub percent: Option<u8>,
}

const MASKED_DTYPES: &[&str] = &[
    "f32", "f64", "f16", "bf16", "c64", "c128", "bool", "i8", "u8", "i16", "u16", "i32", "u32",
    "i64", "u64", "i128", "u128",
];
pub(super) const MASKED_CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
    CheckKind::Dispatch,
];

impl MaskedDtypeScenario {
    pub fn name(&self) -> String {
        match self.percent {
            Some(percent) => format!("density_mask_{}_{percent}_{}", self.dtype, self.count),
            None => format!("typed_mask_{}_{}", self.dtype, self.count),
        }
    }

    #[inline]
    pub fn path(&self) -> &'static str {
        match self.family {
            "masked_select" => "masked_select_cpu",
            "masked_fill" => "masked_fill_cpu",
            _ => "masked_scatter_cpu",
        }
    }

    #[inline]
    pub fn gradient(&self) -> bool {
        // Density scenarios are forward-only: adjoints reuse these kernels in S17.82.
        self.percent.is_none()
            && matches!(self.dtype, "f32" | "f64" | "f16" | "bf16" | "c64" | "c128")
    }

    #[inline]
    pub fn has_reference(&self) -> bool {
        crate::contract::libtorch_gaps::libtorch_answers(self.family, self.dtype)
    }

    fn selected(&self, index: usize) -> bool {
        match self.percent {
            // A multiplicative hash spreads the selection without a run structure;
            // zero and one hundred percent are exact for every position.
            Some(percent) => {
                let hash = (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 33;
                hash % 100 < u64::from(percent)
            }
            None => index % 3 != 1,
        }
    }

    fn selected_count(&self) -> usize {
        (0..self.count).filter(|&i| self.selected(i)).count()
    }

    pub fn attributes(&self) -> Vec<u8> {
        if self.family == "masked_fill" {
            2.0f32.to_le_bytes().to_vec()
        } else {
            Vec::new()
        }
    }

    pub fn fixture(&self) -> crate::Fixture {
        use crate::{FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

        let mut bases = Vec::new();
        let mut tensors = Vec::new();

        for name in ["target", "mask", "source"] {
            if name == "source" && self.family != "masked_scatter" {
                continue;
            }

            let dtype = if name == "mask" { "bool" } else { self.dtype };
            let count = self.count + if name == "source" { 2 } else { 0 };

            let bytes = (0..count)
                .flat_map(|i| match name {
                    "mask" => vec![u8::from(self.selected(i))],
                    "source" => masked_edge(dtype, i + 3),
                    _ => masked_edge(dtype, i),
                })
                .collect();
            bases.push(StorageBase::typed(name, dtype, (vec![count], bytes)));
            tensors.push(FixtureTensor::new(
                name,
                TensorLayout {
                    shape: vec![count],
                    byte_strides: vec![width_of_name(dtype) as isize],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: name.into(),
                    leaf_id: (name != "mask" && self.gradient()).then(|| name.into()),
                    view_recipe: ViewRecipe::Identity,
                },
            ));
        }

        crate::Fixture::new(bases, tensors)
    }

    pub fn expected_output(&self) -> crate::worker::EncodedTensor {
        let mut consumed = 0;
        let bytes = (0..self.count)
            .flat_map(|i| match (self.family, self.selected(i)) {
                ("masked_select", false) => Vec::new(),
                ("masked_fill", true) => masked_number(self.dtype, 2.0, 0.0),
                ("masked_scatter", true) => {
                    consumed += 1;
                    masked_edge(self.dtype, consumed + 2)
                }
                _ => masked_edge(self.dtype, i),
            })
            .collect();

        let count = if self.family == "masked_select" {
            self.selected_count()
        } else {
            self.count
        };

        crate::worker::EncodedTensor::new(vec![count as u64], bytes)
    }

    pub fn seed(&self) -> crate::worker::EncodedTensor {
        let dtype = if matches!(self.dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.dtype
        };

        let count = if self.family == "masked_select" {
            self.selected_count()
        } else {
            self.count
        };

        crate::worker::EncodedTensor::new(
            vec![count as u64],
            (0..count)
                .flat_map(|i| self.seed_element(dtype, i))
                .collect(),
        )
    }

    fn seed_element(&self, dtype: &str, index: usize) -> Vec<u8> {
        let value = [0.5, -2.0, 1.25, 7.0, -0.5, 8.0][index % 6];
        masked_number(
            dtype,
            value,
            if self.dtype.starts_with('c') {
                -0.5 * value
            } else {
                0.0
            },
        )
    }

    pub fn expected_grads(&self) -> Vec<crate::worker::GradSlot> {
        use crate::worker::{EncodedTensor, GradSlot};
        let zero = || vec![0; width_of_name(self.dtype)];
        let mut consumed = 0;
        let target = (0..self.count)
            .flat_map(|i| {
                if self.family == "masked_select" && self.selected(i) {
                    consumed += 1;
                    self.seed_element(self.dtype, consumed - 1)
                } else if self.family != "masked_select" && !self.selected(i) {
                    self.seed_element(self.dtype, i)
                } else {
                    zero()
                }
            })
            .collect();

        let mut gradients = vec![
            GradSlot::Defined(EncodedTensor::new(vec![self.count as u64], target)),
            GradSlot::Unused,
        ];

        if self.family == "masked_scatter" {
            let mut source: Vec<u8> = (0..self.count)
                .filter(|&i| self.selected(i))
                .flat_map(|i| self.seed_element(self.dtype, i))
                .collect();
            source.resize((self.count + 2) * width_of_name(self.dtype), 0);
            gradients.push(GradSlot::Defined(EncodedTensor::new(
                vec![(self.count + 2) as u64],
                source,
            )));
        }

        gradients
    }

    pub fn rows(&self) -> Vec<LedgerRow> {
        let (kind, reference) = if self.has_reference() {
            (ObligationKind::SupportedDomain, ReferenceNote::Available)
        } else {
            (
                ObligationKind::ReferenceGap,
                ReferenceNote::NormalizedOracle,
            )
        };

        (0..=u32::from(self.gradient()))
            .map(|order| {
                LedgerRow::new_typed(
                    (self.family, order, self.path(), &self.name(), self.dtype),
                    kind,
                    (
                        reference,
                        if order == 0 {
                            FORWARD_CHECKS
                        } else {
                            VJP_CHECKS
                        },
                    ),
                )
            })
            .collect()
    }
}

pub(super) fn masked_dtype_scenarios(family: &str) -> Vec<MaskedDtypeScenario> {
    ["masked_select", "masked_fill", "masked_scatter"]
        .into_iter()
        .filter(|&name| family.is_empty() || family == name)
        .flat_map(|family| {
            MASKED_DTYPES.iter().flat_map(move |&dtype| {
                [0, 1, 17, 131_073].map(|count| MaskedDtypeScenario {
                    family,
                    dtype,
                    count,
                    percent: None,
                })
            })
        })
        .collect()
}

/// One dtype per element width, mask densities with all-false and all-true controls, and
/// lengths below one vector, with a vector tail, and across the 32768-position discovery block.
const DENSITY_DTYPES: [&str; 5] = ["i8", "bf16", "f32", "f64", "c128"];
const DENSITY_PERCENTS: [u8; 5] = [0, 25, 50, 75, 100];
const DENSITY_COUNTS: [usize; 3] = [7, 33, 32_771];

/// Forward-only density scenarios of the compaction and blend kernels.
pub(super) fn masked_density_scenarios(family: &str) -> Vec<MaskedDtypeScenario> {
    ["masked_select", "masked_fill"]
        .into_iter()
        .filter(|&name| family.is_empty() || family == name)
        .flat_map(|family| {
            DENSITY_DTYPES.into_iter().flat_map(move |dtype| {
                DENSITY_PERCENTS.into_iter().flat_map(move |percent| {
                    DENSITY_COUNTS.map(|count| MaskedDtypeScenario {
                        family,
                        dtype,
                        count,
                        percent: Some(percent),
                    })
                })
            })
        })
        .collect()
}

/// Typed and density scenarios of `family`.
pub(super) fn masked_scenarios(family: &str) -> Vec<MaskedDtypeScenario> {
    let mut all = masked_dtype_scenarios(family);
    all.extend(masked_density_scenarios(family));
    all
}

#[test]
fn masked_dtype_byte_checker_rejects_a_fault_in_every_value_dtype() {
    use crate::correctness::execute::copy_public::judge_outputs;

    for scenario in masked_dtype_scenarios("")
        .into_iter()
        .filter(|scenario| scenario.count == 17)
    {
        let expected = scenario.expected_output();
        assert!(judge_outputs(std::slice::from_ref(&expected), &expected));

        let mut bytes = expected.bytes().to_vec();
        bytes[0] ^= 1;
        let fault = crate::worker::EncodedTensor::new(expected.shape().to_vec(), bytes);
        assert!(!judge_outputs(&[fault], &expected));
    }
}
