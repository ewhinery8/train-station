//! The shipped typed `randint` scenario set and the recorded disposition of the native
//! `at::randint(low, high, {n}, generator, kLong)` result for each scenario.
//!
//! The oracle owns what every scenario must produce. The native class is what the pinned
//! LibTorch 2.14 shim returned when the set was recorded: identical
//! bytes or the same typed error kind make a reference-parity obligation, and a different
//! payload inside `[low, high)` whose bucket fractions sit in the width-derived window (which
//! includes the exact skew of ATen's plain `%` reduction) is the same distribution contract;
//! everything else is a workspace divergence. A run fails when the live native result stops
//! matching its recorded class. ATen draws from its own generator keyed by `seed ^ counter`, so
//! payloads differ by design, the counter is never range-checked there, and its `%` reduction
//! is biased: no row claims payload equality or an unbiased native sample.
use std::sync::OnceLock;

use super::RandintScenario;
use crate::contract::RangeKind;
use crate::correctness::arange_typed::NativeOutcome;
use crate::correctness::randint_typed::dtypes::SampleDtype;
use crate::worker::WorkerOutcome;

const MIN: i64 = i64::MIN;
const MAX: i64 = i64::MAX;

/// Seed and counter, `[low, high)`, count and the recorded native class.
type Row = ((u64, u64), (i64, i64), u64, NativeOutcome);

fn rows() -> Vec<Row> {
    use NativeOutcome::{Agrees, DifferentRefusal, OtherValues, SameDistribution};

    vec![
        // Identical bytes: an empty output (also at counter u64::MAX and over the full span) and
        // width one, where every lane is `low` in both.
        ((23, 7), (-7, 6), 0, Agrees),
        ((3, u64::MAX), (0, 10), 0, Agrees),
        ((2, 2), (MIN, MAX), 0, Agrees),
        ((1, 2), (0, 1), 1, Agrees),
        ((1, 3), (0, 1), 33, Agrees),
        ((1, 4), (MAX - 1, MAX), 17, Agrees),
        ((1, 5), (MIN, MIN + 1), 5, Agrees),
        ((1, 6), (-1, 0), 3, Agrees),
        // Refusals of the range: the same typed Shape kind in both, also for an empty output and
        // beside a count ATen cannot size (`from < to` is checked first here, the storage there).
        ((7, 13), (4, 4), 5, Agrees),
        ((7, 14), (4, 4), 0, Agrees),
        ((7, 15), (9, -9), 3, Agrees),
        ((7, 16), (MAX, MIN), 2, Agrees),
        ((23, 7), (0, 0), u64::MAX, Agrees),
        ((23, 7), (5, 5), 1 << 63, Agrees),
        ((23, 7), (5, -5), 1 << 62, Agrees),
        // Another stream with the same distribution: the legacy range at growing counts and many
        // widths (small, power of two, either side of ATen's 32-bit/64-bit word boundary at
        // 2^28, wide, full span); bucket windows are judged at 65,537 lanes, a smaller population
        // has the range bound only.
        ((23, 7), (-7, 6), 1, SameDistribution),
        ((23, 7), (-7, 6), 3, SameDistribution),
        ((24, 7), (-7, 6), 17, SameDistribution),
        ((25, 7), (-7, 6), 1000, SameDistribution),
        ((26, 7), (-7, 6), 65_537, SameDistribution),
        ((27, 1), (0, 2), 65_537, SameDistribution),
        ((28, 1), (0, 7), 65_537, SameDistribution),
        ((29, 1), (0, 10), 65_537, SameDistribution),
        ((30, 1), (-1, 2), 17, SameDistribution),
        ((31, 1), (0, 256), 65_537, SameDistribution),
        ((32, 1), (-524_288, 524_288), 65_537, SameDistribution),
        ((33, 1), (0, 1 << 27), 65_537, SameDistribution),
        ((34, 1), (0, (1 << 28) - 1), 65_537, SameDistribution),
        ((35, 1), (0, 1 << 28), 65_537, SameDistribution),
        ((36, 1), (0, (1 << 28) + 1), 65_537, SameDistribution),
        ((37, 1), (0, 3 << 30), 65_537, SameDistribution),
        ((38, 1), (0, (1 << 32) + 1), 65_537, SameDistribution),
        ((39, 1), (-(1 << 40), 1 << 40), 65_537, SameDistribution),
        ((40, 1), (MAX - 3, MAX), 33, SameDistribution),
        ((41, 1), (MAX - 6, MAX), 65_537, SameDistribution),
        ((42, 1), (MIN, MIN + 3), 33, SameDistribution),
        ((43, 1), (MIN, MAX), 17, SameDistribution),
        ((44, 1), (MIN, MAX), 65_537, SameDistribution),
        ((45, 1), (MIN, 0), 65_537, SameDistribution),
        // Width 2^63 + 1, the candidate's maximum rejection threshold: ATen's remainder keeps
        // it almost uniform, so the native sample is inside the window.
        ((46, 1), (MIN, 1), 1000, SameDistribution),
        ((47, 1), (MIN, 1), 65_537, SameDistribution),
        // Width 1.5 * 2^63: ATen's plain `%` gives the lowest third of the offsets twice the
        // weight, so only the range bound is judged at 1,000 lanes.
        ((48, 1), (MIN, 1 << 62), 1000, SameDistribution),
        ((0, 0), (-7, 6), 17, SameDistribution),
        ((u64::MAX, 0), (-100, 100), 17, SameDistribution),
        ((9, 0), (0, 1000), 65, SameDistribution),
        ((9, 1), (0, 1000), 65, SameDistribution),
        // The last accepted counter ranges.
        ((3, u64::MAX - 8), (-7, 6), 8, SameDistribution),
        ((3, u64::MAX - 17), (0, 1000), 17, SameDistribution),
        // ATen's skew beyond the unbiased window: the same width at 65,537 lanes leaves the
        // declared uniform distribution (the lowest third has weight 2/3 of the mass).
        ((49, 1), (MIN, 1 << 62), 65_537, OtherValues),
        // A counter range that leaves no next coordinate: Shape here, values in ATen, which
        // folds the counter into its seed.
        ((3, u64::MAX - 16), (0, 1000), 17, OtherValues),
        ((3, u64::MAX - 7), (-7, 6), 8, OtherValues),
        ((3, u64::MAX), (0, 9), 1, OtherValues),
        ((5, u64::MAX - 3), (MIN, MAX), 17, OtherValues),
        // Counts the layout cannot address (eight-byte elements, from 2^61): Layout here, even
        // beyond the counter range; ATen refuses the storage overflow or a negative count as the
        // shared Shape kind.
        ((23, 7), (-7, 6), 1 << 61, DifferentRefusal),
        ((23, 7), (-7, 6), 1 << 62, DifferentRefusal),
        ((23, 7), (-7, 6), 1 << 63, DifferentRefusal),
        ((23, 7), (-7, 6), u64::MAX, DifferentRefusal),
        ((23, u64::MAX), (-7, 6), 1 << 62, DifferentRefusal),
    ]
}

/// The shipped scenarios with their recorded native disposition, built once.
pub(crate) fn shipped() -> &'static [(RandintScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(RandintScenario, NativeOutcome)>> = OnceLock::new();

    SET.get_or_init(|| {
        rows()
            .into_iter()
            .map(|(key, range, count, native)| {
                let scenario = RandintScenario::new(key, range, count).expect("judged count");

                (scenario, native)
            })
            .collect()
    })
}

/// The recorded native class of a shipped scenario; `None` for any other request.
pub(crate) fn native_of(scenario: &RandintScenario) -> Option<NativeOutcome> {
    shipped()
        .iter()
        .chain(super::dtypes::shipped())
        .chain(super::dtypes::answered_shipped())
        .find(|(candidate, _)| candidate == scenario)
        .map(|(_, native)| *native)
}

impl RandintScenario {
    /// True when the live native outcome is the recorded `class` for this scenario. A random
    /// sampler's payload is judged by the declared range and the width-derived windows; the
    /// other classes are bytes or typed kinds against the oracle.
    pub(crate) fn native_holds(&self, class: NativeOutcome, native: &WorkerOutcome) -> bool {
        match class {
            NativeOutcome::SameDistribution => {
                // I64 keeps its recorded payload inequality; new dtype cells check the law
                // without assuming that two independently seeded libraries cannot coincide.
                self.judge_distribution(native)
                    && (self.kind != SampleDtype::Numeric(RangeKind::I64) || !self.judge(native))
            }
            _ => class.holds(&self.expected, native),
        }
    }
}
