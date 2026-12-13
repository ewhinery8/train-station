//! Direct native observations of F16/BF16 floor `remainder` (`at::remainder`, recipe 120) per
//! operand class and CPU lane, before any independent model of the remainder exists.
//!
//! PyTorch v2.14.0 `cpu/BinaryOpsKernel.cpp::remainder_kernel` runs a BF16 pair through a body that
//! widens both operands to float, runs `std::fmod`, adds the divisor in float when the modulus is
//! nonzero and its sign differs, and narrows once. Every other float dtype, `Half` included, runs
//! the same sequence on `Half` scalars (`mod += b` rounds to half) and on `Vectorized<Half>`
//! (`fmod`, `operator+` and `blendv`). There is no single-element-divisor lane: the iterator
//! converts both operands to the common dtype first. The probe records, for each element, which
//! lane produced it (full `2 * Vectorized<half>::size()` chunks, the remainder tail, or a layout
//! whose inner loop the flat count does not describe) and which of three hypotheses its native
//! bits equal. The hypotheses classify observations; they are not an oracle, and no candidate or
//! ledger claim is made. The chunk width is the AVX2 width of the recorded host.

use std::collections::BTreeMap;

use self::views::{View, broadcast_shape, fixture_views, run_fixture};
use super::half_div_floor::{CHUNK, DIVIDEND_PERIOD, dividend_row, general_divisors};
use super::half_div_floor_hypotheses::{FORMATS, Format};
use super::shaped;
use crate::correctness::half_fmod::scenarios;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, run_typed_in};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

/// Which kind of loop produced an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Lane {
    Vector,
    Tail,
    /// A broadcast, transposed or high-rank layout: the inner loop is not the flat count.
    Unattributed,
}

/// Where a row came from: the shared half operand fixtures or the specials cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Source {
    Fixture,
    Cycle,
    HighRank,
}

/// Hypothesis S: the F32 body, `fmod`, sign correction and one narrowing.
fn single_rounding(format: Format, dividend: f32, divisor: f32) -> u16 {
    let mut modulus = dividend % divisor;
    if modulus != 0.0 && ((divisor < 0.0) != (modulus < 0.0)) {
        modulus += divisor;
    }

    format.narrow(modulus)
}

/// Hypothesis T: the `Half` scalar body, the modulus stored to a half before the corrected sum
/// rounds to half again.
fn stepwise_rounding(format: Format, dividend: f32, divisor: f32) -> u16 {
    let mut modulus = format.round(dividend % divisor);
    if modulus != 0.0 && ((divisor < 0.0) != (modulus < 0.0)) {
        modulus = format.round(modulus + divisor);
    }

    format.narrow(modulus)
}

/// Elements per mask, per source, half and lane. Mask bit 0: equals S; bit 1: equals T; bit 2:
/// native NaN where S is not (the vector `fmod` quotient-overflow defect). Any NaN equals any NaN.
type Table = BTreeMap<(Source, &'static str, Lane), [usize; 8]>;

fn same(format: Format, left: u16, right: u16) -> bool {
    left == right || (format.widen(left).is_nan() && format.widen(right).is_nan())
}

/// One result element's operands and native bits.
struct Element {
    format: Format,
    operands: (f32, f32),
    native: u16,
}

impl Element {
    fn mask(&self) -> usize {
        let (dividend, divisor) = self.operands;
        let single = single_rounding(self.format, dividend, divisor);
        let stepwise = stepwise_rounding(self.format, dividend, divisor);
        let defect = self.format.widen(self.native).is_nan() && !self.format.widen(single).is_nan();

        usize::from(same(self.format, single, self.native))
            | usize::from(same(self.format, stepwise, self.native)) << 1
            | usize::from(defect) << 2
    }
}

/// The result dtype, shape agreement and elements of one half row.
fn elements(
    format: Format,
    views: &[View; 2],
    (dtype, bytes): (&str, &[u8]),
) -> (Vec<Element>, bool) {
    assert_eq!(dtype, format.name, "result dtype");

    let result_shape = broadcast_shape([&views[0].shape, &views[1].shape]);
    let [dividends, divisors] = [0, 1].map(|slot| views[slot].broadcast(&result_shape));
    let natives: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect();
    assert_eq!(natives.len(), dividends.len(), "result length");
    let flat = views.iter().all(|view| view.is_flat(&result_shape));
    let elements = natives
        .iter()
        .enumerate()
        .map(|(index, &native)| Element {
            format,
            operands: (dividends[index], divisors[index]),
            native,
        })
        .collect();

    (elements, flat)
}

fn record(table: &mut Table, (source, format): (Source, Format), row: (Vec<Element>, bool)) {
    let (elements, flat) = row;
    let vector_end = elements.len() / CHUNK * CHUNK;
    for (index, element) in elements.iter().enumerate() {
        let lane = match (flat, index < vector_end) {
            (false, _) => Lane::Unattributed,
            (true, true) => Lane::Vector,
            (true, false) => Lane::Tail,
        };
        let mask = element.mask();
        if mask & 4 != 0 {
            // The defect is confined to finite pairs whose F32 quotient overflows.
            let (dividend, divisor) = element.operands;
            assert!(
                dividend.is_finite() && divisor.is_finite() && (dividend / divisor).is_infinite(),
                "{} {dividend:?} % {divisor:?}",
                format.name
            );
        }

        table.entry((source, format.name, lane)).or_default()[mask] += 1;
    }
}

/// Rows of the shared half fixtures: every operand class and layout the other half operations use.
fn fixture_rows(context: &NativeContext, table: &mut Table) -> usize {
    let rows = scenarios();
    let mut observed = 0;

    for row in &rows {
        // The native ABI has no I128/U128 scalar type.
        if row
            .fixture
            .bases()
            .iter()
            .any(|base| matches!(base.dtype(), "i128" | "u128"))
        {
            continue;
        }

        let format = FORMATS[usize::from(row.half == "bf16")];
        let views = fixture_views(&row.fixture, format);
        let (dtype, bytes) = run_fixture(context, &row.fixture);

        record(
            table,
            (Source::Fixture, format),
            elements(format, &views, (dtype, &bytes)),
        );
        observed += 1;
    }

    observed
}

/// Half remainder divisors: the shared specials plus signed extremes and exact multiples.
pub(super) fn divisors(format: Format) -> Vec<f32> {
    let mut values = general_divisors(format);
    values.extend([
        -format.widen(1),
        format.widen(format.maximum()),
        -format.widen(format.maximum()),
        0.5,
        -0.5,
        1.0e-30,
    ]);

    values
}

/// A contiguous half row as the operand bytes, and the same row as a view.
fn half_operand(format: Format, shape: &[usize], values: &[f32]) -> (Packed, View) {
    let dims: Vec<i64> = shape.iter().map(|&extent| extent as i64).collect();
    let packed = shaped(format.name, &dims, format.bytes(values));
    let view = View::contiguous(
        shape,
        values
            .iter()
            .map(|&value| format.widen(format.narrow(value)))
            .collect(),
    );

    (packed, view)
}

fn run_pair(context: &NativeContext, format: Format, pair: [Packed; 2]) -> (u32, Vec<u8>) {
    let (code, bytes) = run_typed_in(context, (RecipeId::Remainder, &pair, &[])).unwrap();
    assert_eq!(code, code_of(format.name), "result dtype code");

    (code, bytes)
}

/// Dividend/divisor cycles over a long row, 31-element rows, and counts at one, two and three
/// chunks plus a tail, so each lane and every pair of the cycle is met.
fn cycle_rows(context: &NativeContext, table: &mut Table, format: Format) -> usize {
    let divisors = divisors(format);
    let cycle = DIVIDEND_PERIOD * divisors.len();
    let mut layouts = vec![(cycle, 0), (CHUNK, 0), (2 * CHUNK, 5), (3 * CHUNK + 5, 11)];
    layouts.extend(
        (0..cycle)
            .step_by(CHUNK - 1)
            .map(|offset| (CHUNK - 1, offset)),
    );

    for &(count, offset) in &layouts {
        let dividends = dividend_row(format, (count, offset));
        let divisor_values: Vec<f32> = (0..count)
            .map(|index| divisors[(index + offset) % divisors.len()])
            .collect();

        let (left, left_view) = half_operand(format, &[count], &dividends);
        let (right, right_view) = half_operand(format, &[count], &divisor_values);
        let (code, bytes) = run_pair(context, format, [left, right]);
        let dtype = FORMATS
            .iter()
            .find(|format| code_of(format.name) == code)
            .unwrap()
            .name;

        record(
            table,
            (Source::Cycle, format),
            elements(format, &[left_view, right_view], (dtype, &bytes)),
        );
    }

    layouts.len()
}

/// A rank-six result over the specials cycle: a same-shape divisor, then one whose leading axes
/// broadcast.
fn high_rank_rows(context: &NativeContext, table: &mut Table, format: Format) -> usize {
    let divisors = divisors(format);
    let result_shape = [2usize, 3, 1, 2, 1, 2];
    let dividends = dividend_row(format, (result_shape.iter().product(), 3));
    let divisor_shapes: [&[usize]; 2] = [&result_shape, &[3, 1, 2, 1, 1]];

    for shape in divisor_shapes {
        let extent: usize = shape.iter().product();
        let divisor_values: Vec<f32> = (0..extent)
            .map(|index| divisors[index % divisors.len()])
            .collect();

        let (left, left_view) = half_operand(format, &result_shape, &dividends);
        let (right, right_view) = half_operand(format, shape, &divisor_values);
        let (code, bytes) = run_pair(context, format, [left, right]);
        let dtype = FORMATS
            .iter()
            .find(|format| code_of(format.name) == code)
            .unwrap()
            .name;

        record(
            table,
            (Source::HighRank, format),
            elements(format, &[left_view, right_view], (dtype, &bytes)),
        );
    }

    divisor_shapes.len()
}

/// An empty pair answers an empty half result of the pair's dtype.
fn empty_rows(context: &NativeContext) {
    for format in FORMATS {
        let (left, _) = half_operand(format, &[0], &[]);
        let (right, _) = half_operand(format, &[0], &[]);
        let (_, bytes) = run_pair(context, format, [left, right]);
        assert!(bytes.is_empty(), "{} empty result", format.name);
    }
}

#[allow(clippy::print_stdout)]
fn observe(workers: u32) -> Table {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut table = Table::new();
    let fixtures = fixture_rows(&context, &mut table);
    let mut rows = 0;
    for format in FORMATS {
        rows += cycle_rows(&context, &mut table, format);
        rows += high_rank_rows(&context, &mut table, format);
    }

    empty_rows(&context);
    println!("half remainder native workers={workers}: fixture rows={fixtures} probe rows={rows}");
    for ((source, half, lane), counts) in &table {
        println!(
            "half remainder native workers={workers} {source:?} {half} {lane:?} by S/T/defect mask 0..7 {counts:?}"
        );
    }

    table
}

/// The observation table is identical at one and four workers and is the pinned fact k02 models.
#[test]
fn half_remainder_native_per_class_and_lane_observations() {
    let tables = [1, 4].map(observe);

    assert_eq!(tables[0], tables[1]);
    let observed: Vec<_> = tables[0]
        .iter()
        .map(|(&(source, half, lane), &counts)| (source, half, lane, counts))
        .collect();
    assert_eq!(observed, EXPECTED_TABLE);
}

/// Elements per mask 0..7 (bit 0 S single rounding, bit 1 T stepwise rounding, bit 2 native NaN
/// where S is not). Every element equals S and T (mask 3) except 364 BF16 vector-lane elements,
/// native NaN where the F32 quotient of a finite pair overflows (mask 4, the `fmod` lane defect);
/// F16 has none and no tail element has one. S and T agree everywhere, so the `Half` scalar body,
/// the `Vectorized<Half>` body and the BF16 F32-staged body are not distinguished by any cell.
const EXPECTED_TABLE: [(Source, &str, Lane, [usize; 8]); 14] = [
    (
        Source::Fixture,
        "bf16",
        Lane::Vector,
        [0, 0, 0, 807, 217, 0, 0, 0],
    ),
    (
        Source::Fixture,
        "bf16",
        Lane::Tail,
        [0, 0, 0, 665, 0, 0, 0, 0],
    ),
    (
        Source::Fixture,
        "bf16",
        Lane::Unattributed,
        [0, 0, 0, 209, 0, 0, 0, 0],
    ),
    (
        Source::Fixture,
        "f16",
        Lane::Vector,
        [0, 0, 0, 1024, 0, 0, 0, 0],
    ),
    (
        Source::Fixture,
        "f16",
        Lane::Tail,
        [0, 0, 0, 735, 0, 0, 0, 0],
    ),
    (
        Source::Fixture,
        "f16",
        Lane::Unattributed,
        [0, 0, 0, 219, 0, 0, 0, 0],
    ),
    (
        Source::Cycle,
        "bf16",
        Lane::Vector,
        [0, 0, 0, 1773, 147, 0, 0, 0],
    ),
    (
        Source::Cycle,
        "bf16",
        Lane::Tail,
        [0, 0, 0, 1790, 0, 0, 0, 0],
    ),
    (
        Source::Cycle,
        "f16",
        Lane::Vector,
        [0, 0, 0, 1920, 0, 0, 0, 0],
    ),
    (
        Source::Cycle,
        "f16",
        Lane::Tail,
        [0, 0, 0, 1790, 0, 0, 0, 0],
    ),
    (
        Source::HighRank,
        "bf16",
        Lane::Tail,
        [0, 0, 0, 24, 0, 0, 0, 0],
    ),
    (
        Source::HighRank,
        "bf16",
        Lane::Unattributed,
        [0, 0, 0, 24, 0, 0, 0, 0],
    ),
    (
        Source::HighRank,
        "f16",
        Lane::Tail,
        [0, 0, 0, 24, 0, 0, 0, 0],
    ),
    (
        Source::HighRank,
        "f16",
        Lane::Unattributed,
        [0, 0, 0, 24, 0, 0, 0, 0],
    ),
];

mod views;

mod wider;

mod oracle;

mod gradient;

mod pin;
