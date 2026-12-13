//! The independent half `remainder` oracle against native `at::remainder` (recipe 120): every
//! element of the oracle fixtures, the specials cycle and the rank-six rows that the k01
//! observation table covers equals the oracle, except the named native-only exception, a BF16
//! vector-lane NaN where the F32 quotient of a finite pair overflows. The exception set is
//! asserted in both directions: every such element in a full-vector flat row is NaN natively, and
//! no other element differs.

use super::views::{fixture_views, run_fixture};
use super::{CHUNK, DIVIDEND_PERIOD, divisors, elements, half_operand, run_pair};
use super::{FORMATS, Format, dividend_row};
use crate::correctness::half_floor_remainder::{
    Scenario, element, overflowing_quotient, scenarios,
};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

/// Elements compared, and the elements that are the named exception.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    compared: usize,
    exceptions: usize,
}

impl Tally {
    fn add(&mut self, other: Self) {
        self.compared += other.compared;
        self.exceptions += other.exceptions;
    }
}

/// Compares native `bytes` with `expected` over the logical operands of `views`: every element
/// equals it, or is the exception at a full-vector position of a flat row.
fn compare(
    (format, label): (Format, &str),
    expected: &[u16],
    (views, bytes): (&[super::views::View; 2], &[u8]),
) -> Tally {
    let (rows, flat) = elements(format, views, (format.name, bytes));

    assert_eq!(rows.len(), expected.len(), "{label} length");
    let vector_end = rows.len() / CHUNK * CHUNK;
    let mut tally = Tally::default();

    for (index, (row, &want)) in rows.iter().zip(expected).enumerate() {
        let (dividend, divisor) = row.operands;
        let native_nan = format.widen(row.native).is_nan();
        let want_nan = format.widen(want).is_nan();
        let in_exception = format.name == "bf16"
            && flat
            && index < vector_end
            && overflowing_quotient(f64::from(dividend), f64::from(divisor));

        tally.compared += 1;
        if in_exception {
            assert!(
                native_nan,
                "{label}[{index}] {dividend:?} % {divisor:?} native lane"
            );
            tally.exceptions += 1;
        } else {
            assert!(
                row.native == want || (native_nan && want_nan),
                "{label}[{index}] {} {dividend:?} % {divisor:?}: native {:#06x} oracle {want:#06x}",
                format.name,
                row.native,
            );
        }
    }

    tally
}

/// The half bits of a result tensor.
fn bits_of(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

fn fixture_rows(context: &NativeContext, rows: &[Scenario]) -> (Tally, Tally) {
    let mut totals = [Tally::default(); 2];

    for row in rows {
        let Some(native) = &row.native else { continue };
        let format = FORMATS[usize::from(row.half == "bf16")];
        let views = fixture_views(&row.fixture, format);
        let (dtype, bytes) = run_fixture(context, &row.fixture);

        assert_eq!(dtype, row.half, "{} result dtype", row.name);
        let tally = compare(
            (format, &row.name),
            &bits_of(native.bytes()),
            (&views, &bytes),
        );
        totals[usize::from(row.half == "bf16")].add(tally);
    }

    (totals[0], totals[1])
}

/// The oracle over the same layouts as the k01 cycle: dividends and divisors cycled over a long
/// row, 31-element slices, and counts at one, two and three chunks plus a tail.
fn cycle_rows(context: &NativeContext, format: Format, rule: fn(&str, f64, f64) -> u16) -> Tally {
    let divisors = divisors(format);
    let cycle = DIVIDEND_PERIOD * divisors.len();
    let mut layouts = vec![(cycle, 0), (CHUNK, 0), (2 * CHUNK, 5), (3 * CHUNK + 5, 11)];
    layouts.extend(
        (0..cycle)
            .step_by(CHUNK - 1)
            .map(|offset| (CHUNK - 1, offset)),
    );
    let mut tally = Tally::default();
    for &(count, offset) in &layouts {
        let dividends = dividend_row(format, (count, offset));
        let divisor_values: Vec<f32> = (0..count)
            .map(|index| divisors[(index + offset) % divisors.len()])
            .collect();

        let (left, left_view) = half_operand(format, &[count], &dividends);
        let (right, right_view) = half_operand(format, &[count], &divisor_values);
        let (_, bytes) = run_pair(context, format, [left, right]);
        let views = [left_view, right_view];

        let expected: Vec<u16> = views[0]
            .storage
            .iter()
            .zip(&views[1].storage)
            .map(|(&dividend, &divisor)| rule(format.name, f64::from(dividend), f64::from(divisor)))
            .collect();

        tally.add(compare(
            (format, &format!("cycle {count}+{offset}")),
            &expected,
            (&views, &bytes),
        ));
    }

    tally
}

fn observe(workers: u32) -> [(Tally, Tally); 2] {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let fixtures = fixture_rows(&context, &scenarios());
    let cycles = [FORMATS[0], FORMATS[1]].map(|format| cycle_rows(&context, format, element));

    [fixtures, (cycles[0], cycles[1])]
}

/// The oracle reproduces native on every compared element at one and four workers; the exception
/// counts are the independent flat-row classification, equal for both worker counts.
#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_oracle_reproduces_native_except_the_named_lane_defect() {
    let observed = [1, 4].map(observe);

    assert_eq!(observed[0], observed[1]);

    let [fixtures, cycles] = observed[0];
    println!("half remainder oracle fixtures f16/bf16 {fixtures:?} cycles f16/bf16 {cycles:?}");

    assert_eq!(fixtures.0.exceptions, 0, "F16 has no lane defect");
    assert_eq!(cycles.0.exceptions, 0, "F16 has no lane defect");
    assert_eq!(cycles.1.exceptions, 147, "the k01 cycle table");
    assert_eq!(fixtures.1.exceptions, 217, "the k01 shared-fixture table");
    assert!(fixtures.0.compared > 1700 && cycles.0.compared > 3700);
}

/// An oracle without the sign correction disagrees with native on a cycle row: the comparison
/// rejects a planted fault rather than passing vacuously.
#[test]
#[should_panic(expected = "native")]
fn half_remainder_oracle_comparison_rejects_a_missing_sign_correction() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let plain = |half: &str, dividend: f64, divisor: f64| {
        FORMATS[usize::from(half == "bf16")].narrow((dividend % divisor) as f32)
    };

    cycle_rows(&context, FORMATS[0], plain);
}
