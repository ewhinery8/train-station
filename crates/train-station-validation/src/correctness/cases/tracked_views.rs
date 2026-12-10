//! Encoded structural fixtures; typed view VJPs save metadata, never rounded primal values.

use crate::contract::libtorch_gaps::libtorch_answers;
use crate::contract::{IndexValidation, SelectValidation, UnfoldValidation};
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::copy_public::codec::{edge_bytes, encode};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::fixture::width_of_name;
use crate::worker::EncodedTensor;
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationOperation,
    ViewRecipe,
};

mod iteration;
pub(crate) use iteration::IterAxisValidation;

#[cfg(test)]
mod tests;

pub(in crate::correctness) const PREFIX: &str = "tracked_view_";
const DTYPES: &[&str] = &["f64", "f16", "bf16", "c64", "c128"];
/// Bool and integer `index` views move bytes only: forward rows, no gradient.
const FIXED_DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];
const FAMILIES: &[&str] = &["select", "index", "unfold", "iter_axis"];
const FORWARD_INDEPENDENT: &[CheckKind] = &[CheckKind::ForwardStructure, CheckKind::AccuracyOracle];
const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const GRADIENT: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Layout {
    Packed,
    Slice,
    Transposed,
}

#[derive(Clone, Debug)]
pub(in crate::correctness) struct ViewScenario {
    pub name: String,
    pub family: &'static str,
    pub dtype: &'static str,
    pub output_shape: Vec<usize>,
    shape: Vec<usize>,
    base_shape: Vec<usize>,
    layout: Layout,
    words: Vec<i64>,
    special: bool,
    pub cancellation: bool,
}

impl ViewScenario {
    #[inline]
    pub fn path(&self) -> &'static str {
        match self.family {
            "select" => "select_view",
            "iter_axis" => "iter_axis_view",
            "index" => "index_view",
            _ => "unfold_view",
        }
    }

    /// A selected unbind output has the same coordinate map and VJP as select.
    #[inline]
    pub fn oracle_family(&self) -> &'static str {
        if self.family == "iter_axis" {
            "select"
        } else {
            self.family
        }
    }

    /// Whether the dtype records a gradient; Bool and integers have forward rows only.
    #[inline]
    pub fn differentiable(&self) -> bool {
        DTYPES.contains(&self.dtype)
    }

    /// Whether the pinned LibTorch can answer the dtype; I128 and U128 have no scalar type.
    #[inline]
    pub fn has_reference(&self) -> bool {
        libtorch_answers(self.family, self.dtype)
    }

    /// Derivative orders with a ledger row: forward, then the VJP for differentiable dtypes.
    #[inline]
    pub fn orders(&self) -> &'static [u32] {
        if self.differentiable() { &[0, 1] } else { &[0] }
    }

    pub fn attributes(&self) -> Vec<u8> {
        self.words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }

    pub fn fixture(&self) -> Fixture {
        let count: usize = self.base_shape.iter().product();
        let width = width_of_name(self.dtype);
        let bytes = if self.special && self.differentiable() {
            special_bytes(self.dtype, count)
        } else if self.special {
            edge_bytes(self.dtype, count)
        } else if !self.differentiable() {
            // Distinct small values (alternating for Bool) so a wrong coordinate is visible.
            (0..count)
                .flat_map(|index| {
                    let real = if self.dtype == "bool" {
                        (index % 2) as f64
                    } else {
                        index as f64 + 1.0
                    };
                    encode(self.dtype, (real, 0.0))
                })
                .collect()
        } else {
            (0..count)
                .flat_map(|index| {
                    encode(
                        self.dtype,
                        (
                            index as f64
                                + if matches!(self.dtype, "f64" | "c128") {
                                    0.5 + 2f64.powi(-35)
                                } else {
                                    0.5
                                },
                            if self.dtype.starts_with('c') {
                                -0.25
                            } else {
                                0.0
                            },
                        ),
                    )
                })
                .collect()
        };

        let (strides, offset, recipe) = match self.layout {
            Layout::Packed => (packed_strides(&self.shape, width), 0, ViewRecipe::Identity),
            Layout::Slice => (
                vec![width as isize],
                if self.shape[0] == 0 { 0 } else { width },
                ViewRecipe::Slice {
                    dim: 0,
                    start: 1,
                    end: self.shape[0] + 1,
                },
            ),
            Layout::Transposed => (
                vec![width as isize, 3 * width as isize],
                0,
                ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            ),
        };

        Fixture::new(
            vec![StorageBase::typed(
                "input",
                self.dtype,
                (self.base_shape.clone(), bytes),
            )],
            vec![FixtureTensor::new(
                "input",
                TensorLayout {
                    shape: self.shape.clone(),
                    byte_strides: strides,
                    byte_offset: offset,
                },
                TensorIdentity {
                    base_id: "input".into(),
                    // Bool and integer tensors cannot require a gradient.
                    leaf_id: self.differentiable().then(|| "tracked-input".into()),
                    view_recipe: recipe,
                },
            )],
        )
    }

    #[inline]
    pub fn seed_dtype(&self) -> &'static str {
        if matches!(self.dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.dtype
        }
    }

    pub fn seed(&self) -> EncodedTensor {
        let count: usize = self.output_shape.iter().product();

        let bytes = (0..count)
            .flat_map(|index| {
                let real = if self.cancellation {
                    let large = if self.dtype == "f16" { 2048.0 } else { 256.0 };
                    match index {
                        2 => large,
                        4 => 1.0,
                        6 => -large,
                        _ => 0.0,
                    }
                } else if count == 1 {
                    -0.0
                } else if self.dtype.starts_with('c') {
                    // Purely imaginary and mixed cotangents catch lost components/conjugation.
                    if index % 3 == 0 {
                        0.0
                    } else {
                        (index % 7 + 1) as f64 * 0.5
                    }
                } else {
                    (index % 7 + 1) as f64 * if index % 2 == 0 { 0.5 } else { -0.5 }
                };

                let real = if count > 1 && matches!(self.dtype, "f64" | "c128") && real != 0.0 {
                    real + 2f64.powi(-35)
                } else {
                    real
                };

                let imaginary = if self.dtype.starts_with('c') {
                    -((index % 5 + 1) as f64) * 0.25
                        + if self.dtype == "c128" && count > 1 {
                            2f64.powi(-36)
                        } else {
                            0.0
                        }
                } else {
                    0.0
                };

                encode(self.seed_dtype(), (real, imaginary))
            })
            .collect();

        EncodedTensor::new(
            self.output_shape
                .iter()
                .map(|&extent| extent as u64)
                .collect(),
            bytes,
        )
    }

    pub fn row(&self, order: u32) -> LedgerRow {
        let (kind, reference, checks) = if !self.has_reference() {
            (
                ObligationKind::ReferenceGap,
                ReferenceNote::Unavailable,
                FORWARD_INDEPENDENT,
            )
        } else if order == 0 {
            (
                ObligationKind::SupportedDomain,
                ReferenceNote::Available,
                FORWARD,
            )
        } else {
            (
                ObligationKind::SupportedDomain,
                ReferenceNote::Available,
                GRADIENT,
            )
        };

        LedgerRow::new_typed(
            (self.family, order, self.path(), &self.name, self.dtype),
            kind,
            (reference, checks),
        )
    }
}

fn packed_strides(shape: &[usize], width: usize) -> Vec<isize> {
    let mut stride = width as isize;
    let mut strides = vec![stride; shape.len()];

    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis] as isize;
    }

    strides
}

fn special_bytes(dtype: &str, count: usize) -> Vec<u8> {
    let elements: Vec<Vec<u8>> = match dtype {
        "f16" => [0x8000u16, 1, 0x7c00, 0xfc00, 0x7d55]
            .map(|bits| bits.to_le_bytes().to_vec())
            .into(),
        "bf16" => [0x8000u16, 1, 0x7f80, 0xff80, 0x7fa5]
            .map(|bits| bits.to_le_bytes().to_vec())
            .into(),
        "c64" => [0x80000000u32, 1, 0x7f800000, 0xff800000, 0x7fa12345]
            .map(|bits| [bits.to_le_bytes(), 0x80000000u32.to_le_bytes()].concat())
            .into(),
        _ => [
            0x8000000000000000u64,
            1,
            0x7ff0000000000000,
            0xfff0000000000000,
            0x7ff123456789abcd,
        ]
        .map(|bits| {
            if dtype == "c128" {
                [bits.to_le_bytes(), 0x8000000000000000u64.to_le_bytes()].concat()
            } else {
                bits.to_le_bytes().to_vec()
            }
        })
        .into(),
    };

    (0..count)
        .flat_map(|index| elements[index % elements.len()].clone())
        .collect()
}

pub(in crate::correctness) fn scenarios(family: &str) -> Vec<ViewScenario> {
    let Some(&family) = FAMILIES.iter().find(|&&name| name == family) else {
        return Vec::new();
    };

    let omitted = i64::MIN;
    let mut scenarios = Vec::new();
    let fixed = FIXED_DTYPES.iter().filter(|_| family == "index");

    for &dtype in DTYPES.iter().chain(fixed) {
        for edge in ["empty", "singleton", "tail", "special", "transposed"] {
            let (shape, output_shape, words) = match (family, edge) {
                ("select" | "iter_axis", "empty") => (vec![0, 1], vec![0], vec![1, 0]),
                ("select" | "iter_axis", "singleton") => (vec![1], vec![], vec![0, -1]),
                ("select" | "iter_axis", "transposed") => (vec![3, 2], vec![3], vec![-1, -1]),
                ("select" | "iter_axis", _) => (vec![2, 17], vec![17], vec![0, -1]),
                ("index", "empty") => (vec![0], vec![0], vec![1, 1, omitted, omitted, 1]),
                ("index", "singleton") => (vec![1], vec![1], vec![1, 1, omitted, omitted, 1]),
                ("index", "transposed") => (vec![3, 2], vec![2, 2], vec![1, 1, 1, 3, 1]),
                ("index", _) => (vec![17], vec![9], vec![1, 1, omitted, omitted, 2]),
                (_, "empty") => (vec![0], vec![1, 0], vec![0, 0, 1]),
                (_, "singleton") => (vec![1], vec![1, 1], vec![0, 1, 1]),
                (_, "transposed") => (vec![3, 2], vec![2, 2, 2], vec![0, 2, 1]),
                (_, "special") => (vec![17], vec![9, 1], vec![0, 1, 2]),
                _ => (vec![17], vec![15, 3], vec![0, 3, 1]),
            };
            let transposed = edge == "transposed";
            scenarios.push(ViewScenario {
                name: format!("{PREFIX}{dtype}_{edge}"),
                family,
                dtype,
                base_shape: if transposed {
                    vec![2, 3]
                } else {
                    shape.clone()
                },
                shape,
                output_shape,
                words,
                layout: if transposed {
                    Layout::Transposed
                } else {
                    Layout::Packed
                },
                special: matches!(edge, "special" | "singleton"),
                cancellation: false,
            });
        }

        if family == "index" {
            for count in [0, 1, 17] {
                scenarios.push(ViewScenario {
                    name: format!("{PREFIX}slice_{dtype}_{count}"),
                    family,
                    dtype,
                    shape: vec![count],
                    base_shape: vec![count + 2],
                    output_shape: vec![count],
                    words: vec![1, 1, omitted, omitted, 1],
                    layout: Layout::Slice,
                    special: true,
                    cancellation: false,
                });
            }
        }

        if family == "unfold" && matches!(dtype, "f16" | "bf16") {
            // Preserve the former single-round counterexample: the stable pinned
            // scalar_t += contract rounds each ascending-window addition to half.
            scenarios.push(ViewScenario {
                name: format!("{PREFIX}{dtype}_round_once_conflict"),
                family,
                dtype,
                shape: vec![5],
                base_shape: vec![5],
                output_shape: vec![3, 3],
                words: vec![0, 3, 1],
                layout: Layout::Packed,
                special: false,
                cancellation: true,
            });
        }
    }

    scenarios
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    FAMILIES
        .iter()
        .flat_map(|family| scenarios(family))
        .flat_map(|scenario| {
            scenario
                .orders()
                .iter()
                .map(|&order| scenario.row(order))
                .collect::<Vec<_>>()
        })
        .collect()
}

pub(in crate::correctness) fn cases(family: &str) -> Vec<SeedCase> {
    scenarios(family)
        .into_iter()
        .flat_map(|scenario| {
            scenario.orders().iter().map(move |&order| {
                let row = scenario.row(order);

                SeedCase {
                    case_id: format!("{}-{}-{order}", scenario.family, scenario.name),
                    family: scenario.family.into(),
                    path: scenario.path().into(),
                    contract: match scenario.family {
                        "select" => SelectValidation::contract(),
                        "iter_axis" => IterAxisValidation::contract(),
                        "index" => IndexValidation::contract(),
                        _ => UnfoldValidation::contract(),
                    },
                    fixture: scenario.fixture(),
                    attributes: scenario.attributes(),
                    scenario: scenario.name.clone(),
                    obligation_ids: vec![row.id().into()],
                    derivative_order: order,
                    expected_error: false,
                    expected_error_kind: None,
                    seed: None,
                    seed_wide: None,
                    force_path: None,
                    checks: row.checks().to_vec(),
                    equivalence: EquivalenceKind::Direct.as_str(),
                    gap: false,
                }
            })
        })
        .collect()
}
