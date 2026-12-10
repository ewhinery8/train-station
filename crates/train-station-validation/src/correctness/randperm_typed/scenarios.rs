//! The shipped typed `randperm` scenario set and the recorded disposition of the native
//! `at::randperm(n, generator, kLong)` result for each scenario.
//!
//! The oracle owns what every scenario must produce. The native class is what the pinned
//! LibTorch 2.14 shim returned when the set was recorded: identical
//! bytes or the same typed error kind make a reference-parity obligation, and a different
//! payload that is an exact bijection of `0..n` with position/value counts inside the uniform
//! permutation law's window is the same distribution contract; everything else is a workspace
//! divergence. A run fails when the live native result stops matching its recorded class. ATen
//! draws from its own generator keyed by `seed ^ counter` and shuffles with a different
//! Fisher-Yates (32-bit `%` words), so payloads differ by design and the counter is never
//! range-checked there: no row claims payload equality between the libraries. Small counts whose
//! two outputs happen to coincide for a key are not shipped as parity (the chance of an equal
//! permutation is not a contract); only `n = 0` and `n = 1`, whose output is forced, are.
use std::sync::OnceLock;

use super::RandpermScenario;
use crate::correctness::arange_typed::NativeOutcome;
use crate::worker::WorkerOutcome;

const MAX: u64 = u64::MAX;

/// Seed and counter, count and the recorded native class.
type Row = ((u64, u64), u64, NativeOutcome);

fn rows() -> Vec<Row> {
    use NativeOutcome::{Agrees, DifferentRefusal, OtherValues, SameDistribution};

    vec![
        // Identical bytes: an empty output and a singleton (the only permutation), also at
        // counter u64::MAX where the candidate reserves no sample.
        ((23, 7), 0, Agrees),
        ((3, MAX), 0, Agrees),
        ((0, 0), 0, Agrees),
        ((23, 7), 1, Agrees),
        ((3, MAX), 1, Agrees),
        ((MAX, 0), 1, Agrees),
        // Counts above i64::MAX: Shape first here ("randperm indices exceed I64"), also beside an
        // exhausted counter; ATen sees a negative count (Shape).
        ((23, 7), 1 << 63, Agrees),
        ((23, 7), (1 << 63) + 1, Agrees),
        ((23, 7), MAX, Agrees),
        ((23, MAX), 1 << 63, Agrees),
        ((23, MAX), MAX, Agrees),
        // Another shuffle of the same law: every output is an exact bijection of `0..n`. From
        // 65,536 elements the 16 x 16 position/value cells are also inside seven standard errors
        // of the hypergeometric mean (observed worst 2.6 to 3.2).
        ((1, 1), 2, SameDistribution),
        ((2, 1), 2, SameDistribution),
        ((5, 1), 3, SameDistribution),
        ((6, 1), 3, SameDistribution),
        ((7, 1), 4, SameDistribution),
        ((8, 1), 4, SameDistribution),
        ((9, 1), 5, SameDistribution),
        ((10, 1), 7, SameDistribution),
        ((23, 7), 8, SameDistribution),
        ((11, 1), 17, SameDistribution),
        ((12, 1), 64, SameDistribution),
        ((9, 0), 65, SameDistribution),
        ((9, 1), 65, SameDistribution),
        ((13, 1), 1000, SameDistribution),
        ((0, 0), 1000, SameDistribution),
        ((MAX, 0), 1000, SameDistribution),
        ((14, 1), 65_535, SameDistribution),
        ((15, 1), 65_536, SameDistribution),
        ((16, 1), 65_537, SameDistribution),
        ((17, 1), 65_537, SameDistribution),
        ((18, 1), 131_072, SameDistribution),
        ((19, 1), 262_145, SameDistribution),
        ((20, 1), 1 << 20, SameDistribution),
        // The last accepted counters: `counter + (n - 1) = u64::MAX`.
        ((3, MAX - 2), 3, SameDistribution),
        ((3, MAX - 16), 17, SameDistribution),
        // A counter range that leaves no next coordinate (`counter + (n - 1) > u64::MAX`): Shape
        // here, a valid permutation in ATen, which folds the counter into its seed.
        ((3, MAX), 2, OtherValues),
        ((3, MAX - 1), 3, OtherValues),
        ((3, MAX - 15), 17, OtherValues),
        ((5, MAX - 500), 1000, OtherValues),
        // Counts the layout cannot address (eight-byte elements, from 2^61) up to i64::MAX:
        // Layout here, even beyond the counter range; ATen refuses the storage overflow as Shape.
        ((23, 7), 1 << 61, DifferentRefusal),
        ((23, 7), 1 << 62, DifferentRefusal),
        ((23, 7), i64::MAX as u64, DifferentRefusal),
        ((23, MAX), 1 << 62, DifferentRefusal),
    ]
}

/// The shipped scenarios with their recorded native disposition, built once.
pub(crate) fn shipped() -> &'static [(RandpermScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(RandpermScenario, NativeOutcome)>> = OnceLock::new();

    SET.get_or_init(|| {
        rows()
            .into_iter()
            .map(|(key, count, native)| {
                let scenario = RandpermScenario::new(key, count).expect("judged count");

                (scenario, native)
            })
            .collect()
    })
}

/// The recorded native class of a shipped scenario; `None` for any other request.
pub(crate) fn native_of(scenario: &RandpermScenario) -> Option<NativeOutcome> {
    shipped()
        .iter()
        .chain(super::dtypes::shipped())
        .chain(super::dtypes::answered_shipped())
        .find(|(candidate, _)| candidate == scenario)
        .map(|(_, native)| *native)
}

impl RandpermScenario {
    /// True when the live native outcome is the recorded `class` for this scenario. Another
    /// library's shuffle is judged as an exact bijection with the position/value windows of the
    /// uniform permutation law and must differ from the oracle's bytes; the other classes are
    /// bytes or typed kinds against the oracle.
    pub(crate) fn native_holds(&self, class: NativeOutcome, native: &WorkerOutcome) -> bool {
        match class {
            NativeOutcome::SameDistribution => {
                // I64 keeps its recorded payload inequality; new dtype cells check the law
                // without assuming that two independently seeded libraries cannot coincide.
                self.judge_distribution(native)
                    && (self.kind != crate::contract::RangeKind::I64 || !self.judge(native))
            }
            _ => class.holds(&self.expected, native),
        }
    }
}
