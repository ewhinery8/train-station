//! Bool-input matrix of the `all` and `any` mask reductions, filed under the Bool column of the ledger.
//!
//! The expectation of every row is the F64 oracle's (`any`/`all` over `value != 0`), not the
//! kernel's. A Bool element is a stored 0 or 1 byte, so there is no NaN or signed-zero row: the
//! F32 truth policy has no Bool counterpart. The rows cover every tail of the 16-, 32- and
//! 64-lane scans, both reduction directions, empty and zero-output domains, column-slice and
//! transposed layouts, rank zero, rank five, and the refused axes. The multi-axis refusal got an
//! inconclusive verdict ("two failed workers ... without typed operation errors"), so its Shape
//! kind is pinned by the core tests `tests/all_bool.rs` and `tests/any_bool.rs` instead.

use train_station::{ErrorKind, ReduceOptions};

use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{OrderSpec, SeedCase, order_case};
use crate::correctness::seed_graphs::{packed_bool, packed_bool_one};
use crate::correctness::shipping::{ERROR_CHECKS, FORWARD_CHECKS, VALUES_ONLY, supported_typed};
use crate::correctness::{CheckKind, LedgerRow};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ViewRecipe,
};

/// Ledger dtype column of every row of this matrix.
const DTYPE: &str = "bool";

/// Lane counts that straddle the 16-, 32- and 64-byte scan widths.
const TAILS: [usize; 10] = [1, 15, 16, 17, 31, 32, 33, 63, 64, 65];

/// Scenario names in ledger order. `scenarios` builds one case per name.
pub(in crate::correctness) const SCENARIOS: &[&str] = &[
    "bool_truth",
    "bool_all_true",
    "bool_all_false",
    "bool_axis_0",
    "bool_keepdim",
    "bool_empty_identity",
    "bool_empty_all",
    "bool_zero_output",
    "bool_strided_columns",
    "bool_strided_transposed",
    "bool_scalar",
    "bool_keepdim_all",
    "bool_rank0_true",
    "bool_rank0_false",
    "bool_high_rank_axis",
    "bool_high_rank_keepdim_all",
    "bool_tail_1",
    "bool_tail_15",
    "bool_tail_16",
    "bool_tail_17",
    "bool_tail_31",
    "bool_tail_32",
    "bool_tail_33",
    "bool_tail_63",
    "bool_tail_64",
    "bool_tail_65",
    "bool_lane_independent_15",
    "bool_lane_independent_16",
    "bool_lane_independent_17",
    "bool_lane_independent_31",
    "bool_lane_independent_32",
    "bool_lane_independent_33",
    "bool_lane_independent_offset",
    "bool_large_rows",
    "bool_large_true",
    "bool_large_last_zero",
    "bool_error_axis_outside",
    "bool_error_axis_below",
];

fn checks_of(scenario: &str) -> &'static [CheckKind] {
    match scenario {
        "bool_zero_output" => VALUES_ONLY,
        name if name.starts_with("bool_error_") => ERROR_CHECKS,
        _ => FORWARD_CHECKS,
    }
}

fn ledger_row(family: &str, path: &str, scenario: &str) -> LedgerRow {
    supported_typed((family, 0, path, scenario, DTYPE), checks_of(scenario))
}

/// Required ledger rows of one family's Bool matrix.
pub(in crate::correctness) fn ledger_rows(family: &str, path: &str) -> Vec<LedgerRow> {
    SCENARIOS
        .iter()
        .map(|scenario| ledger_row(family, path, scenario))
        .collect()
}

fn options(dims: &[isize], keepdim: bool) -> Vec<u8> {
    ReduceOptions::new(dims.to_vec(), keepdim).encode()
}

/// Which family a matrix is built for. The fixtures are written as `all` sees them (true lanes
/// with one false element, false lanes) and `any` takes their complements, so by De Morgan
/// (`any(x) = not all(not x)`) the one-decisive-element and uniform lanes land on the opposite
/// truth values and every first-, last- and tail-lane position is decisive for both families.
#[derive(Clone, Copy)]
struct Polarity {
    complement: bool,
}

impl Polarity {
    /// The stored byte of an `all`-side truth value under this polarity.
    fn byte(self, value: bool) -> u8 {
        u8::from(value != self.complement)
    }

    /// A Bool tensor of `shape` whose element `index` is `pattern(index)`.
    fn filled(
        self,
        shape: &[usize],
        pattern: impl Fn(usize) -> bool,
    ) -> Result<Fixture, ValidationError> {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..count).map(|index| self.byte(pattern(index))).collect();
        packed_bool_one("input", shape, &bytes)
    }
}

/// A Bool base of `base_shape` seen through a layout of `shape`, `strides` and `offset` (bytes).
fn view(
    base: (&[usize], &[u8]),
    layout: (&[usize], &[isize], usize),
    recipe: ViewRecipe,
) -> Result<Fixture, ValidationError> {
    let (storage, _) = packed_bool("input", base)?;
    let (shape, strides, offset) = layout;
    let view = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: shape.to_vec(),
            byte_strides: strides.to_vec(),
            byte_offset: offset,
        },
        TensorIdentity {
            base_id: "input".to_string(),
            leaf_id: None,
            view_recipe: recipe,
        },
    );

    Ok(Fixture::new(vec![storage], vec![view]))
}

/// Rows of `[3, n]`: all true, true but the last lane, and false from the first lane.
fn tail(polarity: Polarity, lanes: usize) -> Result<Fixture, ValidationError> {
    polarity.filled(&[3, lanes], |index| match index / lanes {
        0 => true,
        1 => index % lanes != lanes - 1,
        _ => false,
    })
}

fn fixtures(family: &str) -> Result<Vec<(String, Fixture, Vec<u8>)>, ValidationError> {
    let polarity = Polarity {
        complement: family == "any",
    };
    let last = options(&[-1], false);
    let whole = options(&[], false);
    let kept_whole = options(&[], true);
    let rows = vec![
        (
            "bool_truth",
            // Rows: all true, one false lane, all false.
            polarity.filled(&[3, 4], |index| {
                index / 4 == 0 || (index / 4 == 1 && index != 5)
            })?,
            last.clone(),
        ),
        (
            "bool_all_true",
            polarity.filled(&[5], |_| true)?,
            whole.clone(),
        ),
        (
            "bool_all_false",
            polarity.filled(&[5], |_| false)?,
            whole.clone(),
        ),
        (
            "bool_axis_0",
            // Columns: all true, false at the last row, false at the first row, all false.
            polarity.filled(&[3, 4], |index| match index % 4 {
                0 => true,
                1 => index / 4 != 2,
                2 => index / 4 != 0,
                _ => false,
            })?,
            options(&[0], false),
        ),
        (
            "bool_keepdim",
            polarity.filled(&[2, 3], |index| index != 4)?,
            options(&[-1], true),
        ),
        (
            "bool_empty_identity",
            packed_bool_one("input", &[0, 3], &[])?,
            options(&[0], false),
        ),
        (
            "bool_empty_all",
            packed_bool_one("input", &[0], &[])?,
            whole.clone(),
        ),
        (
            "bool_zero_output",
            packed_bool_one("input", &[2, 0], &[])?,
            options(&[0], false),
        ),
        (
            // Columns 1..9 of a `[3, 16]` base: every row is contiguous, the outer stride is not.
            // The excluded columns are false and the first kept column of row 2 is false.
            "bool_strided_columns",
            {
                let bytes: Vec<u8> = (0..48)
                    .map(|index| polarity.byte(index % 16 != 0 && index != 33))
                    .collect();
                view(
                    (&[3, 16], &bytes),
                    (&[3, 8], &[16, 1], 1),
                    ViewRecipe::Slice {
                        dim: 1,
                        start: 1,
                        end: 9,
                    },
                )?
            },
            last.clone(),
        ),
        (
            // A `[3, 5]` base read as `[5, 3]`: the reduced axis has stride 5.
            "bool_strided_transposed",
            {
                let bytes: Vec<u8> = (0..15).map(|index| polarity.byte(index != 7)).collect();
                view(
                    (&[3, 5], &bytes),
                    (&[5, 3], &[1, 5], 0),
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 },
                )?
            },
            last.clone(),
        ),
        (
            "bool_scalar",
            polarity.filled(&[2, 3], |index| index != 4)?,
            whole.clone(),
        ),
        (
            "bool_keepdim_all",
            polarity.filled(&[2, 3], |_| true)?,
            kept_whole.clone(),
        ),
        (
            "bool_rank0_true",
            polarity.filled(&[], |_| true)?,
            whole.clone(),
        ),
        (
            "bool_rank0_false",
            polarity.filled(&[], |_| false)?,
            whole.clone(),
        ),
        (
            "bool_high_rank_axis",
            polarity.filled(&[2, 3, 2, 2, 3], |index| index % 11 != 3 && index % 29 != 4)?,
            options(&[2], false),
        ),
        (
            "bool_high_rank_keepdim_all",
            polarity.filled(&[2, 3, 2, 2, 3], |_| true)?,
            kept_whole,
        ),
    ];
    let mut owned: Vec<(String, Fixture, Vec<u8>)> = rows
        .into_iter()
        .map(|(name, fixture, attributes)| (name.to_string(), fixture, attributes))
        .collect();
    for lanes in TAILS {
        owned.push((
            format!("bool_tail_{lanes}"),
            tail(polarity, lanes)?,
            last.clone(),
        ));
    }

    for columns in [15, 16, 17, 31, 32, 33] {
        owned.push((
            format!("bool_lane_independent_{columns}"),
            polarity.filled(&[17, columns], |index| match index % columns % 4 {
                0 => true,
                1 => index / columns != 16,
                2 => index / columns != 0,
                _ => false,
            })?,
            options(&[0], false),
        ));
    }

    let bytes: Vec<u8> = (0..17 * 35)
        .map(|index| polarity.byte(index % 5 != 0))
        .collect();
    owned.push((
        "bool_lane_independent_offset".into(),
        view(
            (&[17, 35], &bytes),
            (&[17, 33], &[35, 1], 1),
            ViewRecipe::Slice {
                dim: 1,
                start: 1,
                end: 34,
            },
        )?,
        options(&[0], false),
    ));
    owned.push((
        "bool_large_rows".to_string(),
        // Four rows of 256 lanes, every 17th lane false in the first two rows.
        polarity.filled(&[4, 256], |index| index / 256 >= 2 || index % 17 != 0)?,
        last.clone(),
    ));
    owned.push((
        "bool_large_true".to_string(),
        polarity.filled(&[100_003], |_| true)?,
        whole.clone(),
    ));
    owned.push((
        "bool_large_last_zero".to_string(),
        polarity.filled(&[100_003], |index| index != 100_002)?,
        whole,
    ));

    let grid = polarity.filled(&[2, 3], |index| index != 4)?;
    owned.push((
        "bool_error_axis_outside".to_string(),
        grid.clone(),
        options(&[2], false),
    ));
    owned.push((
        "bool_error_axis_below".to_string(),
        grid,
        options(&[-3], false),
    ));

    Ok(owned)
}

fn error_kind(scenario: &str) -> Option<ErrorKind> {
    scenario
        .starts_with("bool_error_")
        .then_some(ErrorKind::Index)
}

/// One seed case per scenario of the Bool matrix of `family`.
pub(in crate::correctness) fn scenarios(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    fixtures(family)?
        .into_iter()
        .map(|(scenario, fixture, attributes)| {
            let kind = error_kind(&scenario);
            let mut case = order_case(
                contract,
                (family, path, &scenario),
                OrderSpec {
                    fixture: &fixture,
                    attributes,
                    derivative_order: 0,
                    seed: None,
                    expected_error: kind.is_some(),
                    checks: checks_of(&scenario),
                    equivalence: EquivalenceKind::Direct,
                },
            );
            case.expected_error_kind = kind;
            case.obligation_ids = vec![ledger_row(family, path, &scenario).id().to_string()];

            Ok(case)
        })
        .collect()
}

#[cfg(test)]
mod tests;
