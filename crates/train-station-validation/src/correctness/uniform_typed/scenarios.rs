//! The shipped typed `uniform` scenario set and the recorded disposition of the native
//! `at::empty({n}, kFloat).uniform_(loc, loc + scale, generator)` result for each scenario.
//!
//! The oracle owns what every scenario must produce. The native class is what the pinned
//! LibTorch 2.14 shim returned when the set was recorded: identical
//! bytes or the same typed error kind make a reference-parity obligation, and a different
//! payload that still samples the declared interval (and its moments where the population
//! resolves them) is the same distribution; everything else is a workspace divergence. A run
//! fails when the live native result stops matching its recorded class. ATen draws from its own
//! generator keyed by `seed ^ counter`, so payloads differ by design and the counter is never
//! range-checked there.
use std::sync::OnceLock;

use super::UniformScenario;
use crate::correctness::arange_typed::NativeOutcome;
use crate::worker::WorkerOutcome;

const ONE: f32 = 1.0;

/// Seed and counter, `loc` and `scale`, count and the recorded native class.
type Row = ((u64, u64), (f32, f32), u64, NativeOutcome);

fn rows() -> Vec<Row> {
    use NativeOutcome::{Agrees, DifferentRefusal, OtherValues, SameDistribution};

    let subnormal = f32::from_bits(1);
    let max = f32::MAX;

    vec![
        // Identical bytes: an empty output, intervals narrower than half an F32 step at `loc`
        // (every lane is `loc`), zero scale at either sign of zero, `-0.0` scale, and
        // `loc = MAX, scale = 1`, which ATen accepts as the candidate does.
        ((23, 7), (0.0, ONE), 0, Agrees),
        ((6, 77), (16_777_216.0, 1.5), 257, Agrees),
        ((6, 78), (1e20, 1e10), 33, Agrees),
        ((3, 3), (0.0, subnormal), 65, Agrees),
        ((13, 13), (ONE, f32::EPSILON), 257, Agrees),
        ((1, 2), (5.0, 0.0), 33, Agrees),
        ((1, 3), (-0.0, 0.0), 9, Agrees),
        ((1, 4), (0.0, 0.0), 9, Agrees),
        ((1, 5), (ONE, -0.0), 5, Agrees),
        ((1, 6), (-2.5, 0.0), 3, Agrees),
        ((2, 2), (max, ONE), 3, Agrees),
        ((2, 2), (max, ONE), 0, Agrees),
        ((3, u64::MAX), (0.0, ONE), 0, Agrees),
        // Other payloads inside the declared interval; moments are judged at 65,537 lanes.
        ((5, 0), (0.0, ONE), 1, SameDistribution),
        ((99, 1000), (0.0, ONE), 17, SameDistribution),
        ((11, 3), (-3.0, 6.0), 1000, SameDistribution),
        ((11, 3), (-3.0, 6.0), 65_537, SameDistribution),
        ((17, 3881), (17.0, 3864.0), 65_537, SameDistribution),
        ((4, 4), (-1000.5, 0.25), 4097, SameDistribution),
        ((8, 9), (-max, max), 65_537, SameDistribution),
        ((8, 9), (-max, max), 33, SameDistribution),
        ((2, 4), (-max, max), 3, SameDistribution),
        ((3, u64::MAX - 8), (0.0, ONE), 8, SameDistribution),
        // Intervals too coarse for a moment window: the lanes differ and no distribution is
        // claimed (the zero sign at `-0.0`; a two-step interval).
        ((3, 4), (-0.0, subnormal), 65, OtherValues),
        ((12, 12), (ONE, 2.0 * f32::EPSILON), 1025, OtherValues),
        // Refusals of the distribution: the same typed Shape kind in both.
        ((2, 2), (max, max), 3, Agrees),
        ((2, 3), (3.0e38, 3.0e38), 3, Agrees),
        ((7, 7), (f32::NAN, ONE), 3, Agrees),
        ((7, 7), (f32::NAN, ONE), 0, Agrees),
        ((7, 8), (f32::INFINITY, ONE), 1, Agrees),
        ((7, 9), (f32::NEG_INFINITY, ONE), 17, Agrees),
        ((7, 10), (0.0, f32::NAN), 3, Agrees),
        ((7, 11), (0.0, f32::INFINITY), 1, Agrees),
        ((7, 12), (0.0, f32::NEG_INFINITY), 5, Agrees),
        ((7, 13), (0.0, -ONE), 5, Agrees),
        ((7, 13), (0.0, -ONE), 0, Agrees),
        ((7, 14), (0.0, -subnormal), 2, Agrees),
        ((7, 15), (f32::NAN, 0.0), 1, Agrees),
        // The distribution check wins over the counter and over the count here and in ATen.
        ((3, u64::MAX), (f32::NAN, ONE), 3, Agrees),
        ((23, 7), (f32::NAN, ONE), 1 << 63, Agrees),
        ((23, 7), (0.0, -ONE), u64::MAX, Agrees),
        // A counter range that leaves no next coordinate: Shape here, values in ATen, which
        // folds the counter into its seed.
        ((3, u64::MAX - 7), (0.0, ONE), 8, OtherValues),
        ((3, u64::MAX), (0.0, ONE), 1, OtherValues),
        ((5, u64::MAX - 3), (-4.0, 8.0), 17, OtherValues),
        // Counts the layout cannot address: Layout here, even beyond the counter range; ATen
        // refuses a storage overflow or a negative count as the shared Shape kind.
        ((23, 7), (0.0, ONE), 1 << 62, DifferentRefusal),
        ((23, 7), (0.0, ONE), 1 << 63, DifferentRefusal),
        ((23, 7), (0.0, ONE), u64::MAX, DifferentRefusal),
        ((23, u64::MAX), (0.0, ONE), 1 << 62, DifferentRefusal),
    ]
}

/// The shipped scenarios with their recorded native disposition, built once.
pub(crate) fn shipped() -> &'static [(UniformScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(UniformScenario, NativeOutcome)>> = OnceLock::new();

    SET.get_or_init(|| {
        rows()
            .into_iter()
            .map(|(key, (loc, scale), count, native)| {
                let scenario = UniformScenario::new(key, (loc.to_bits(), scale.to_bits()), count)
                    .expect("judged count");

                (scenario, native)
            })
            .collect()
    })
}

/// The recorded native class of a shipped scenario; `None` for any other request.
pub(crate) fn native_of(scenario: &UniformScenario) -> Option<NativeOutcome> {
    shipped()
        .iter()
        .find(|(candidate, _)| candidate == scenario)
        .map(|(_, native)| *native)
}

impl UniformScenario {
    /// True when the live native outcome is the recorded `class` for this scenario. A random
    /// sampler's payload is judged against the declared interval and moments; the other classes
    /// are bytes or typed kinds against the oracle.
    pub(crate) fn native_holds(&self, class: NativeOutcome, native: &WorkerOutcome) -> bool {
        match class {
            NativeOutcome::SameDistribution => {
                self.judge_distribution(native) && !self.judge(native)
            }
            _ => class.holds(&self.expected, native),
        }
    }
}
