//! `copy_host` at F16 and, with the same builder, BF16: the half
//! `contiguous` materializer.
//!
//! The registry declares the host copy for the two halves because `Tensor::contiguous` applies it
//! to a strided half view. These rows retain the materializer contract; the public snapshot
//! `copy_` and its broadcast/cast semantics are covered by `copy_public`.
//! Only the source is a leaf (the destination operand is unused). Every scenario is one forward
//! row (the logical content, bit for bit, NaN payloads and signed zeros included) and one seeded
//! VJP row (the cotangent returns bit for bit to the source's layout, the expanded view summing
//! its repeats), both judged against an independent mathematical codec and LibTorch.

use super::{Scenario, decode, encode, sum};
use crate::contract::{CopyHostValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::EncodedTensor;
use crate::{
    Fixture, FixtureTensor, OperationContract, StorageBase, TensorIdentity, TensorLayout,
    ViewRecipe,
};

/// The ledger family these rows are filed under.
pub(super) const FAMILY: &str = "copy_host";
const PATH: &str = "copy_host_cpu";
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

/// Storage words whose conversion, flush or sign flip would change a bit: both zeros, both
/// smallest subnormals, the largest subnormal, the smallest normal, both largest finite values,
/// both infinities, and NaNs with a payload, a set sign and a clear quiet bit.
const F16_DATA: [u16; 13] = [
    0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x7d55,
    0x0000,
];
const BF16_DATA: [u16; 13] = [
    0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc1, 0x7fa5,
    0x0000,
];
/// Cotangent edges: the same finite and infinite words (a NaN cotangent is excluded: the seed
/// crosses the worker wire as binary32).
const F16_SEED: [u16; 9] = [
    0x8000, 0x0001, 0x8001, 0x7bff, 0xfbff, 0x0400, 0x7c00, 0xfc00, 0x03ff,
];
const BF16_SEED: [u16; 9] = [
    0x8000, 0x0001, 0x8001, 0x7f7f, 0xff7f, 0x0080, 0x7f80, 0xff80, 0x007f,
];

/// How the source is read from its storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum View {
    Packed,
    /// Storage is `[cols, rows]`; the view is its transpose `[rows, cols]`.
    Transposed,
    /// One leading sentinel element; the view is the rest.
    Offset,
    /// Storage `[1, n]`, viewed as `[4, n]`.
    Expanded,
}

/// One row of the matrix: a name, the source's logical shape and how it is viewed.
const SHAPES: [(&str, &[usize], View); 8] = [
    ("packed", &[6], View::Packed),
    ("transposed", &[3, 4], View::Transposed),
    ("tiles", &[33, 65], View::Transposed),
    ("offset", &[17], View::Offset),
    ("expanded", &[1, 5], View::Expanded),
    ("scalar", &[], View::Packed),
    ("empty", &[0, 3], View::Packed),
    ("large", &[256, 256], View::Transposed),
];

/// The expanded view's row count.
const REPEATS: usize = 4;

fn bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn strides(shape: &[usize], width: isize) -> Vec<isize> {
    let mut result = vec![width; shape.len()];
    let mut acc = width;
    for axis in (0..shape.len()).rev() {
        result[axis] = acc;
        acc *= shape[axis] as isize;
    }

    result
}

/// Data words of the source's storage: the edge words first, then words that fill every bit.
fn data(count: usize, edges: &[u16]) -> Vec<u16> {
    (0..count)
        .map(|index| match edges.get(index) {
            Some(&word) => word,
            None => ((index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as u16,
        })
        .collect()
}

/// Cotangent words: the edges at the front, then ordinary dyadic values of alternating sign.
fn seed_bits(count: usize, brain: bool, edges: &[u16], exact_sums: bool) -> Vec<u16> {
    (0..count)
        .map(|index| match edges.get(index) {
            Some(&word) if !exact_sums => word,
            _ => {
                let magnitude = ((index % 17) as f64 + 1.0) * 0.125;
                encode(
                    if index % 2 == 0 {
                        magnitude
                    } else {
                        -magnitude
                    },
                    brain,
                )
            }
        })
        .collect()
}

fn scenario(label: &str, shape: &[usize], view: View, brain: bool) -> Scenario {
    let dtype = if brain { "bf16" } else { "f16" };
    let count: usize = shape.iter().product();

    let (data_edges, seed_edges) = if brain {
        (&BF16_DATA[..], &BF16_SEED[..])
    } else {
        (&F16_DATA[..], &F16_SEED[..])
    };

    let raw = data(count, data_edges);

    // Logical shape of the output, then the elements and the storage the source is read from.
    let (logical_shape, logical, base_shape, base): (Vec<usize>, Vec<u16>, Vec<usize>, Vec<u16>) =
        match view {
            View::Packed => (shape.to_vec(), raw.clone(), shape.to_vec(), raw.clone()),
            View::Transposed => {
                let (rows, cols) = (shape[0], shape[1]);
                let mut base = vec![0; count];
                for row in 0..rows {
                    for col in 0..cols {
                        base[col * rows + row] = raw[row * cols + col];
                    }
                }

                (shape.to_vec(), raw.clone(), vec![cols, rows], base)
            }
            View::Offset => {
                let mut base = vec![0x5555];
                base.extend(&raw);
                (shape.to_vec(), raw.clone(), vec![count + 1], base)
            }
            View::Expanded => {
                let cols = shape[1];
                let logical = (0..REPEATS).flat_map(|_| raw.iter().copied()).collect();
                (vec![REPEATS, cols], logical, shape.to_vec(), raw.clone())
            }
        };

    let out_count: usize = logical_shape.iter().product();
    let seed = seed_bits(out_count, brain, seed_edges, view == View::Expanded);

    // The gradient of the source's storage: the seed scattered back through the view.
    let gradient: Vec<u16> = match view {
        View::Packed => seed.clone(),
        View::Transposed => {
            let (rows, cols) = (shape[0], shape[1]);
            let mut grad = vec![0; count];
            for row in 0..rows {
                for col in 0..cols {
                    grad[col * rows + row] = seed[row * cols + col];
                }
            }

            grad
        }
        View::Offset => std::iter::once(0).chain(seed.iter().copied()).collect(),
        View::Expanded => {
            let cols = shape[1];
            (0..cols)
                .map(|col| {
                    let column: Vec<f32> = (0..REPEATS)
                        .map(|row| decode(seed[row * cols + col], brain) as f32)
                        .collect();
                    encode(f64::from(sum(&column)), brain)
                })
                .collect()
        }
    };

    let name = format!("half_{dtype}_copy_{label}");
    let width = 2;

    let (view_strides, offset, recipe) = match view {
        View::Packed => (strides(shape, width), 0, ViewRecipe::Identity),
        View::Transposed => (
            vec![width, shape[0] as isize * width],
            0,
            ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        ),
        View::Offset => (
            vec![width],
            2,
            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: count + 1,
            },
        ),
        View::Expanded => (
            vec![0, width],
            0,
            ViewRecipe::Expand {
                shape: logical_shape.clone(),
            },
        ),
    };

    let dest = (
        StorageBase::typed(
            "dest",
            dtype,
            (logical_shape.clone(), bytes(&vec![0; out_count])),
        ),
        FixtureTensor::new(
            "dest",
            TensorLayout {
                shape: logical_shape.clone(),
                byte_strides: strides(&logical_shape, width),
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "dest".to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ),
    );

    let source = (
        StorageBase::typed("source", dtype, (base_shape.clone(), bytes(&base))),
        FixtureTensor::new(
            "source",
            TensorLayout {
                shape: logical_shape.clone(),
                byte_strides: view_strides,
                byte_offset: offset,
            },
            TensorIdentity {
                base_id: "source".to_string(),
                leaf_id: Some("leaf-source".to_string()),
                view_recipe: recipe,
            },
        ),
    );

    let encoded = |shape: &[usize], words: &[u16]| {
        EncodedTensor::new(shape.iter().map(|dim| *dim as u64).collect(), bytes(words))
    };

    Scenario {
        name,
        fixture: Fixture::new(vec![dest.0, source.0], vec![dest.1, source.1]),
        output: encoded(&logical_shape, &logical),
        gradients: vec![encoded(&base_shape, &gradient)],
        attributes: Vec::new(),
        seed: seed
            .iter()
            .map(|word| decode(*word, brain) as f32)
            .collect(),
        brain,
    }
}

/// The halves shipped as rows: F16 and BF16, one builder for both.
const HALVES: [bool; 2] = [false, true];

/// Every scenario of the shipped halves.
pub(super) fn scenarios() -> Vec<Scenario> {
    HALVES
        .into_iter()
        .flat_map(|brain| {
            SHAPES
                .iter()
                .map(move |(label, shape, view)| scenario(label, shape, *view, brain))
        })
        .collect()
}

/// The materializer's contract: `contiguous` of the second operand, forward and one derivative.
fn contract() -> OperationContract {
    CopyHostValidation::contract()
}

fn ledger(scenario: &Scenario, order: u32) -> LedgerRow {
    LedgerRow::new_typed(
        (
            FAMILY,
            order,
            PATH,
            &scenario.name,
            if scenario.brain { "bf16" } else { "f16" },
        ),
        ObligationKind::SupportedDomain,
        (
            ReferenceNote::Available,
            if order == 0 { FORWARD } else { GRADIENT },
        ),
    )
}

pub(super) fn ledger_rows() -> Vec<LedgerRow> {
    scenarios()
        .iter()
        .flat_map(|scenario| [ledger(scenario, 0), ledger(scenario, 1)])
        .collect()
}

pub(in crate::correctness) fn cases() -> Vec<SeedCase> {
    let mut result = Vec::new();
    for scenario in scenarios() {
        for order in [0, 1] {
            result.push(SeedCase {
                case_id: format!("{FAMILY}-{}-{order}", scenario.name),
                family: FAMILY.to_string(),
                path: PATH.to_string(),
                contract: contract(),
                fixture: scenario.fixture.clone(),
                attributes: Vec::new(),
                scenario: scenario.name.clone(),
                obligation_ids: vec![ledger(&scenario, order).id().to_string()],
                derivative_order: order,
                expected_error: false,
                expected_error_kind: None,
                seed: Some(scenario.seed.clone()),
                seed_wide: None,
                force_path: None,
                checks: if order == 0 {
                    FORWARD.to_vec()
                } else {
                    GRADIENT.to_vec()
                },
                equivalence: "direct",
                gap: false,
            });
        }
    }

    result
}

#[cfg(test)]
mod tests;
