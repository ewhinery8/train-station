//! Independent equality, inequality and ordering fixtures. Production accepts a common-half `eq`
//! pair, `ne` pair and `lt` pair; the fixtures keep the independent
//! expectation for every cell separate from any capability. `ne` is the exact logical inverse of `eq` on the same
//! converted values, so a NaN operand is unequal to everything and equal infinities and signed
//! zeros are not unequal. `lt` is neither symmetric nor the complement of another comparison: it
//! is `left < right` on the converted values with operand order preserved, so a NaN operand is
//! never less than anything and equal infinities and signed zeros are not less. `le` is likewise
//! independent: it is `left <= right` on the converted values with operand order preserved, so it
//! differs from `lt` exactly where the converted values are equal (signed zeros, equal infinities
//! and every rounding-tie cell are true) and a NaN operand is still never ordered. It is neither
//! `!gt` nor `!lt` with swapped operands, which would report a NaN pair true. `gt` is the
//! mirror ordering: `left > right` on the converted values with operand order preserved. It is
//! false on equal values like `lt` and false for a NaN operand, and it is neither `!le` nor
//! `!lt` (both report a NaN pair true); on non-NaN cells it equals `lt` with swapped operands.
//! `ge` is the mirror of `le`: `left >= right` on the converted values with operand order
//! preserved. It is true on equal values (signed zeros, equal infinities, rounding ties), false
//! for a NaN operand, neither `!lt` nor `!gt` with swapped operands (both report a NaN pair
//! true), and on non-NaN cells it equals `le` with swapped operands.

mod fixture;

#[cfg(test)]
mod tests;

use super::{decode, encode};
use crate::fixture::FixtureDtype;
use crate::worker::EncodedTensor;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};
use fixture::scenario;
pub(in crate::correctness::dtype_half) use fixture::{
    Operand, common, encoding, is_float, number, pair_fixture,
};

/// The comparison whose independent Bool expectation a fixture set carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Comparison {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Comparison {
    /// The fixture-name prefix; `eq` keeps its original names so its identities are unchanged.
    const fn prefix(self) -> &'static str {
        match self {
            Self::Eq => "half_equality",
            Self::Ne => "half_ne",
            Self::Lt => "half_lt",
            Self::Le => "half_le",
            Self::Gt => "half_gt",
            Self::Ge => "half_ge",
        }
    }

    /// The independent mathematical predicate on two converted values.
    fn holds(self, left: f64, right: f64) -> bool {
        match self {
            Self::Eq => left == right,
            Self::Ne => !(left == right),
            Self::Lt => left < right,
            Self::Le => left <= right,
            Self::Gt => left > right,
            Self::Ge => left >= right,
        }
    }
}

/// One exact fixture with distinct current-candidate and accepted/native expectations.
#[derive(Clone, Debug)]
pub struct Scenario {
    pub comparison: Comparison,
    pub name: String,
    /// The dtype the accepted comparison runs in after promotion.
    pub common: &'static str,
    pub fixture: Fixture,
    /// Pinned native conversion, which can round wide integers through F32.
    pub native: Option<EncodedTensor>,
    /// Single-round mathematical diagnostic; this does not select a core conversion policy.
    pub mathematical: EncodedTensor,
    /// The F32-promoted result the comparison produced before the single-round switch; absent where
    /// the common dtype is already a half. Retained as the record of the changed cells.
    pub incumbent: Option<EncodedTensor>,
}

impl Scenario {
    /// The exact result production returns since the single-round switch: the single-round
    /// mathematical
    /// half comparison for every pair, integer and Bool operands converting directly to the half.
    /// The pre-switch F32-promoted result stays available as [`Scenario::incumbent`].
    pub fn accepted(&self) -> &EncodedTensor {
        &self.mathematical
    }
}

/// Every integer/Bool-half pair/rank/order cell, followed by unchanged common-half controls,
/// with the independent `eq` expectation.
pub fn scenarios() -> Vec<Scenario> {
    scenarios_for(Comparison::Eq)
}

/// The same 280 fixtures with the independent expectation of `comparison`.
pub fn scenarios_for(comparison: Comparison) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        rows.extend(integer_rows(comparison, half));
        rows.extend(floating_rows(comparison, half));
        rows.extend(boundary_rows(comparison, half));
        rows.extend(midpoint_rows(comparison, half));
        rows.extend(layout_rows(comparison, half));
    }
    rows
}

/// Rank-zero pair groups whose `lt`, `le`, `gt` or `ge` fixtures give the same result in both
/// operand orders (an integer above the half's contiguous range rounds onto the half threshold,
/// or both operands are the same half value: false for `lt` and `gt`, true for `le` and `ge`), so
/// reversing the operands cannot change the result there. These operand-order cells keep the same pair and rank groups with
/// distinct exact values, so a swapped-operand fault changes the independent result in every
/// group. They are separate from the 280 fixtures, which stay structurally identical to the `eq`
/// and `ne` sets. Only the ordering comparisons have them.
pub fn order_scenarios(comparison: Comparison) -> Vec<Scenario> {
    assert!(matches!(
        comparison,
        Comparison::Lt | Comparison::Le | Comparison::Gt | Comparison::Ge
    ));

    let prefix = comparison.prefix();
    let mut rows = Vec::new();
    for half in ["f16", "bf16"] {
        for other in [
            "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", half,
        ] {
            for reverse in [false, true] {
                let small = Operand::new(other, &[], &[3.0]);
                let large = Operand::new(half, &[], &[5.0]);
                let name = format!("{prefix}_order_{other}_{half}_ztrue_ztrue_reverse{reverse}");
                let (left, right) = if reverse {
                    (large, small)
                } else {
                    (small, large)
                };

                rows.push(scenario(comparison, name, left, right));
            }
        }
    }

    rows
}

fn integer_rows(comparison: Comparison, half: &'static str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    let prefix = comparison.prefix();
    let threshold = if half == "f16" { 2048.0 } else { 256.0 };

    for integer in [
        "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        let boundary = if matches!(integer, "bool" | "i8" | "u8") {
            1.0
        } else {
            threshold + 1.0
        };

        for (int_zero, half_zero) in [(false, false), (true, true), (false, true), (true, false)] {
            for reverse in [false, true] {
                let integral = Operand::new(
                    integer,
                    if int_zero { &[] } else { &[3] },
                    &[boundary, 0.0, 2.0],
                );
                let floating = Operand::new(
                    half,
                    if half_zero { &[] } else { &[3] },
                    &[threshold, -0.0, 3.0],
                );
                let name =
                    format!("{prefix}_{integer}_{half}_z{int_zero}_z{half_zero}_reverse{reverse}");

                let (left, right) = if reverse {
                    (floating, integral)
                } else {
                    (integral, floating)
                };

                rows.push(scenario(comparison, name, left, right));
            }
        }
    }

    rows
}

fn floating_rows(comparison: Comparison, half: &'static str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    let prefix = comparison.prefix();

    for other in ["f16", "bf16", "f32", "f64"] {
        for (first_zero, second_zero) in
            [(false, false), (true, true), (false, true), (true, false)]
        {
            for reverse in [false, true] {
                let left =
                    Operand::new(half, if first_zero { &[] } else { &[3] }, &[0.1, 0.0, 1.0]);
                let right = Operand::new(
                    other,
                    if second_zero { &[] } else { &[3] },
                    &[0.1, -0.0, 2.0],
                );
                let name = format!(
                    "{prefix}_{half}_{other}_z{first_zero}_z{second_zero}_reverse{reverse}"
                );

                let (left, right) = if reverse {
                    (right, left)
                } else {
                    (left, right)
                };

                rows.push(scenario(comparison, name, left, right));
            }
        }
    }

    rows
}

fn boundary_rows(comparison: Comparison, half: &'static str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    let prefix = comparison.prefix();

    for count in [0, 1, 7, 8, 9, 15, 16, 17, 33, 65] {
        let values = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            decode(1, half == "bf16"),
            1.0,
        ];
        rows.push(scenario(
            comparison,
            format!("{prefix}_{half}_ieee_tail{count}"),
            Operand::new(half, &[count], &values),
            Operand::new(half, &[count], &values),
        ));
    }

    for shape in [vec![0, 3], vec![2, 3], vec![1, 1, 1, 1, 1, 1, 1, 2, 3]] {
        rows.push(scenario(
            comparison,
            format!("{prefix}_{half}_broadcast_{shape:?}"),
            Operand::new(half, &shape, &[0.0, 1.0, 2.0]),
            Operand::new(half, &[1, 3], &[-0.0, 2.0, 2.0]),
        ));
    }

    rows
}

fn midpoint_rows(comparison: Comparison, half: &'static str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    let prefix = comparison.prefix();

    for integer in ["i64", "u64", "i128", "u128"] {
        let power = if matches!(integer, "i128" | "u128") {
            100
        } else {
            55
        };
        let precision = if half == "f16" { 11 } else { 8 };
        let midpoint = (1u128 << power) + (1u128 << (power - precision));
        let width = FixtureDtype::named(integer).unwrap().width;

        let mut integral = Operand::new(integer, &[3], &[0.0]);
        integral.bytes = [midpoint - 1, midpoint, midpoint + 1]
            .iter()
            .flat_map(|value| value.to_le_bytes()[..width].to_vec())
            .collect();

        let upper = (1u128 << power) + (1u128 << (power - precision + 1));
        let floating = Operand::new(half, &[3], &[upper as f64]);

        rows.push(scenario(
            comparison,
            format!("{prefix}_{integer}_{half}_exact_integer_midpoint"),
            integral,
            floating,
        ));
    }

    rows
}

fn layout_rows(comparison: Comparison, half: &'static str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    let prefix = comparison.prefix();

    for recipe in [
        ViewRecipe::Slice {
            dim: 0,
            start: 1,
            end: 18,
        },
        ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        ViewRecipe::Expand { shape: vec![2, 3] },
    ] {
        let shape: &[usize] = if matches!(recipe, ViewRecipe::Slice { .. }) {
            &[17]
        } else {
            &[2, 3]
        };

        let row = scenario(
            comparison,
            format!("{prefix}_{half}_layout_{recipe:?}"),
            Operand::new(half, shape, &[0.0, 1.0, 2.0]),
            Operand::new(half, shape, &[-0.0, 2.0, 2.0]),
        );

        rows.push(with_layout(row, recipe));
    }

    rows
}

fn with_layout(mut row: Scenario, recipe: ViewRecipe) -> Scenario {
    row.fixture = laid_out(&row.fixture, 0, recipe);
    row
}

/// The fixture with operand `slot` re-laid as a slice at a one-element byte offset, a transpose
/// or an expansion of the same logical values, in the operand's own element width.
pub(super) fn laid_out(fixture: &Fixture, slot: usize, recipe: ViewRecipe) -> Fixture {
    let source = &fixture.bases()[slot];
    let name = fixture.tensors()[slot].name().to_string();
    let width = FixtureDtype::named(source.dtype()).unwrap().width;
    let stride = width as isize;

    let (base_shape, bytes, strides, offset) = match recipe {
        ViewRecipe::Slice { .. } => {
            // One element of padding precedes the payload, so the view starts at a nonzero byte offset.
            let mut bytes = vec![0x55; width];
            bytes.extend_from_slice(source.bytes());
            (vec![18], bytes, vec![stride], width)
        }
        ViewRecipe::Transpose { .. } => {
            let mut bytes = vec![0; 6 * width];
            // Values are stored column-major so the strides [1, 2] read them back in row-major order.
            for row in 0..2 {
                for column in 0..3 {
                    let from = (row * 3 + column) * width;
                    let to = (column * 2 + row) * width;
                    bytes[to..to + width].copy_from_slice(&source.bytes()[from..from + width]);
                }
            }
            (vec![3, 2], bytes, vec![stride, 2 * stride], 0)
        }
        ViewRecipe::Expand { .. } => (
            vec![1, 3],
            source.bytes()[..3 * width].to_vec(),
            vec![0, stride],
            0,
        ),
        _ => unreachable!("three selected layout risks"),
    };

    let base = StorageBase::typed(name.clone(), source.dtype(), (base_shape, bytes));
    let tensor = FixtureTensor::new(
        name.clone(),
        TensorLayout {
            shape: fixture.tensors()[slot].shape().to_vec(),
            byte_strides: strides,
            byte_offset: offset,
        },
        TensorIdentity {
            base_id: name,
            leaf_id: None,
            view_recipe: recipe,
        },
    );

    let mut bases = fixture.bases().to_vec();
    let mut tensors = fixture.tensors().to_vec();
    bases[slot] = base;
    tensors[slot] = tensor;

    Fixture::new(bases, tensors)
}

/// Dtype is checked separately because EncodedTensor intentionally stores only shape and bytes.
pub fn matches(expected: &EncodedTensor, dtype: &str, actual: &EncodedTensor) -> bool {
    dtype == "bool" && actual.shape() == expected.shape() && actual.bytes() == expected.bytes()
}
