//! Typed snapshot-assignment rows: F64, half and complex destinations, forward and VJP.
//!
//! Bool and integer `set_index_` rows come from the integer structural-write family and the
//! F32 rows from the composition matrix. These scenarios carry exact encoded bytes (signed
//! zero, subnormal, infinity and NaN payloads), a transposed destination view, a broadcast
//! value and leading-one values. The expectation comes from `oracle::assignment`.

use crate::contract::{SetIndexValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::copy_public::codec::{edge_bytes, encode};
use crate::correctness::oracle::assignment::{Source, sources};
use crate::correctness::{CheckKind, EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[cfg(test)]
mod tests;

pub(in crate::correctness) const PREFIX: &str = "typed_set_index_";
const DTYPES: &[&str] = &["f64", "f16", "bf16", "c64", "c128"];
const PATH: &str = "set_index_cpu";
const OMIT: i64 = i64::MIN;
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

/// One destination/value shape pair and its index words (`count`, then tag, first, second
/// and step for each spec; tag 1 is a slice).
#[derive(Clone, Copy, Debug)]
struct Layout {
    name: &'static str,
    dest: &'static [usize],
    value: &'static [usize],
    words: &'static [i64],
    transposed: bool,
    special: bool,
}

const LAYOUTS: &[Layout] = &[
    Layout {
        name: "empty",
        dest: &[4],
        value: &[1],
        words: &[1, 1, 1, 1, 1],
        transposed: false,
        special: false,
    },
    Layout {
        name: "singleton",
        dest: &[1],
        value: &[1],
        words: &[1, 1, OMIT, OMIT, 1],
        transposed: false,
        special: true,
    },
    Layout {
        name: "tail",
        dest: &[17],
        value: &[8],
        words: &[1, 1, 1, OMIT, 2],
        transposed: false,
        special: false,
    },
    Layout {
        name: "special",
        dest: &[5],
        value: &[2],
        words: &[1, 1, 1, 3, 1],
        transposed: false,
        special: true,
    },
    Layout {
        name: "broadcast",
        dest: &[2, 3],
        value: &[2],
        words: &[2, 1, OMIT, OMIT, 1, 1, 1, OMIT, 1],
        transposed: false,
        special: false,
    },
    Layout {
        name: "transposed",
        dest: &[3, 2],
        value: &[2, 2],
        words: &[2, 1, 1, 3, 1, 1, 0, 2, 1],
        transposed: true,
        special: false,
    },
    Layout {
        name: "leading_ones",
        dest: &[4],
        value: &[1, 1, 2],
        words: &[1, 1, 1, 3, 1],
        transposed: false,
        special: false,
    },
];

#[derive(Clone, Debug)]
pub(in crate::correctness) struct AssignScenario {
    pub name: String,
    pub dtype: &'static str,
    layout: Layout,
}

impl AssignScenario {
    pub fn attributes(&self) -> Vec<u8> {
        self.layout
            .words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }

    #[inline]
    fn wide(&self) -> bool {
        matches!(self.dtype, "f64" | "c128")
    }

    #[inline]
    fn complex(&self) -> bool {
        self.dtype.starts_with('c')
    }

    /// The shape of the tensor whose bytes the destination view reads.
    fn base_shape(&self) -> Vec<usize> {
        if self.layout.transposed {
            self.layout.dest.iter().rev().copied().collect()
        } else {
            self.layout.dest.to_vec()
        }
    }

    /// Storage element read by each destination logical position.
    fn dest_storage(&self) -> Vec<usize> {
        let count: usize = self.layout.dest.iter().product();
        if !self.layout.transposed {
            return (0..count).collect();
        }

        let [rows, columns] = self.layout.dest[..] else {
            unreachable!("a transposed destination is a matrix");
        };

        (0..count)
            .map(|position| position / columns + position % columns * rows)
            .collect()
    }

    fn dest_bytes(&self) -> Vec<u8> {
        let count: usize = self.layout.dest.iter().product();
        if self.layout.special {
            return edge_bytes(self.dtype, count);
        }
        (0..count)
            .flat_map(|storage| {
                encode(
                    self.dtype,
                    (
                        (storage % 17) as f64
                            + 0.5
                            + if self.wide() { 2f64.powi(-35) } else { 0.0 },
                        if self.complex() { -0.25 } else { 0.0 },
                    ),
                )
            })
            .collect()
    }

    fn value_bytes(&self) -> Vec<u8> {
        let count: usize = self.layout.value.iter().product();
        if self.layout.special {
            // Elements of the edge table the destination does not use at the same position.
            let width = width_of_name(self.dtype);
            let edges = edge_bytes(self.dtype, 5);
            let picks: &[usize] = if count == 1 { &[1] } else { &[4, 2] };

            return (0..count)
                .flat_map(|index| {
                    let pick = picks[index % picks.len()];
                    edges[pick * width..(pick + 1) * width].to_vec()
                })
                .collect();
        }

        (0..count)
            .flat_map(|index| {
                encode(
                    self.dtype,
                    (
                        (32 + index) as f64 + 0.5 + if self.wide() { 2f64.powi(-35) } else { 0.0 },
                        if self.complex() { 0.5 } else { 0.0 },
                    ),
                )
            })
            .collect()
    }

    pub fn fixture(&self) -> Fixture {
        let width = width_of_name(self.dtype);
        let base_shape = self.base_shape();
        let dest_layout = if self.layout.transposed {
            (
                vec![width as isize, (self.layout.dest[0] * width) as isize],
                ViewRecipe::Transpose { dim0: 0, dim1: 1 },
            )
        } else {
            (
                packed_strides(self.layout.dest, width),
                ViewRecipe::Identity,
            )
        };

        let bases = vec![
            StorageBase::typed("dest", self.dtype, (base_shape, self.dest_bytes())),
            StorageBase::typed(
                "value",
                self.dtype,
                (self.layout.value.to_vec(), self.value_bytes()),
            ),
        ];

        let tensors = vec![
            FixtureTensor::new(
                "dest",
                TensorLayout {
                    shape: self.layout.dest.to_vec(),
                    byte_strides: dest_layout.0,
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "dest".into(),
                    leaf_id: Some("tracked-dest".into()),
                    view_recipe: dest_layout.1,
                },
            ),
            FixtureTensor::new(
                "value",
                TensorLayout {
                    shape: self.layout.value.to_vec(),
                    byte_strides: packed_strides(self.layout.value, width),
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "value".into(),
                    leaf_id: Some("tracked-value".into()),
                    view_recipe: ViewRecipe::Identity,
                },
            ),
        ];

        Fixture::new(bases, tensors)
    }

    #[inline]
    pub fn seed_dtype(&self) -> &'static str {
        if matches!(self.dtype, "f16" | "bf16") {
            "f32"
        } else {
            self.dtype
        }
    }

    /// Nonuniform cotangent values, exact in every dtype and under any short sum. A single
    /// element seeds negative zero so a lost sign shows.
    pub fn seed_values(&self) -> Vec<(f64, f64)> {
        let count: usize = self.layout.dest.iter().product();
        (0..count)
            .map(|index| {
                if count == 1 {
                    return (-0.0, -0.0);
                }

                let magnitude = (index % 7 + 1) as f64 * 0.5;
                let real = if self.complex() {
                    if index % 3 == 0 { 0.0 } else { magnitude }
                } else if index % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
                let real = if self.wide() && real != 0.0 {
                    real + 2f64.powi(-35)
                } else {
                    real
                };
                let imaginary = if self.complex() {
                    -((index % 5 + 1) as f64) * 0.25
                        + if self.wide() { 2f64.powi(-36) } else { 0.0 }
                } else {
                    0.0
                };

                (real, imaginary)
            })
            .collect()
    }

    pub fn seed(&self) -> EncodedTensor {
        EncodedTensor::new(
            self.layout
                .dest
                .iter()
                .map(|&extent| extent as u64)
                .collect(),
            self.seed_values()
                .into_iter()
                .flat_map(|value| encode(self.seed_dtype(), value))
                .collect(),
        )
    }

    fn map(&self) -> Vec<Source> {
        sources((self.layout.dest, self.layout.value), &self.attributes())
            .expect("typed assignment layouts are valid")
    }

    /// The destination after assignment, in logical order.
    pub fn expected_output(&self) -> EncodedTensor {
        let width = width_of_name(self.dtype);
        let (dest, value) = (self.dest_bytes(), self.value_bytes());
        let storage = self.dest_storage();

        let bytes = self
            .map()
            .into_iter()
            .flat_map(|source| match source {
                Source::Dest(position) => {
                    let at = storage[position] * width;
                    dest[at..at + width].to_vec()
                }
                Source::Value(position) => value[position * width..(position + 1) * width].to_vec(),
            })
            .collect();

        EncodedTensor::new(
            self.layout
                .dest
                .iter()
                .map(|&extent| extent as u64)
                .collect(),
            bytes,
        )
    }

    /// Destination gradient in the base layout, then the value gradient. The overwritten
    /// region receives zero, and a value element receives the seeds of every position it
    /// fed: one seed is copied with its bits, several are folded exactly.
    pub fn expected_grads(&self) -> Vec<GradSlot> {
        let width = width_of_name(self.dtype);
        let seeds = self.seed_values();
        let storage = self.dest_storage();
        let count: usize = self.layout.dest.iter().product();

        let mut dest = vec![0u8; count * width];
        let mut fed = vec![Vec::new(); self.layout.value.iter().product()];

        for (position, source) in self.map().into_iter().enumerate() {
            match source {
                Source::Dest(origin) => {
                    debug_assert_eq!(origin, position);
                    let at = storage[position] * width;
                    dest[at..at + width].copy_from_slice(&encode(self.dtype, seeds[position]));
                }
                Source::Value(slot) => fed[slot].push(seeds[position]),
            }
        }

        let value = fed
            .into_iter()
            .flat_map(|contributions| match contributions.as_slice() {
                [] => vec![0; width],
                [single] => encode(self.dtype, *single),
                several => encode(
                    self.dtype,
                    several
                        .iter()
                        .fold((0.0, 0.0), |sum, term| (sum.0 + term.0, sum.1 + term.1)),
                ),
            })
            .collect();

        vec![
            GradSlot::Defined(EncodedTensor::new(
                self.base_shape()
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect(),
                dest,
            )),
            GradSlot::Defined(EncodedTensor::new(
                self.layout
                    .value
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect(),
                value,
            )),
        ]
    }

    pub fn row(&self, order: u32) -> LedgerRow {
        LedgerRow::new_typed(
            ("set_index", order, PATH, &self.name, self.dtype),
            ObligationKind::SupportedDomain,
            (
                ReferenceNote::Available,
                if order == 0 { FORWARD } else { GRADIENT },
            ),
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

pub(in crate::correctness) fn scenarios() -> Vec<AssignScenario> {
    DTYPES
        .iter()
        .flat_map(|&dtype| {
            LAYOUTS.iter().map(move |&layout| AssignScenario {
                name: format!("{PREFIX}{dtype}_{}", layout.name),
                dtype,
                layout,
            })
        })
        .collect()
}

pub(in crate::correctness) fn ledger_rows() -> Vec<LedgerRow> {
    scenarios()
        .iter()
        .flat_map(|scenario| [scenario.row(0), scenario.row(1)])
        .collect()
}

pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    scenarios()
        .into_iter()
        .flat_map(|scenario| {
            [0, 1].map(|order| {
                let row = scenario.row(order);

                SeedCase {
                    case_id: format!("set_index-{}-{order}", scenario.name),
                    family: "set_index".into(),
                    path: PATH.into(),
                    contract: SetIndexValidation::contract(),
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
