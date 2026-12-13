//! The shipped typed `normal` scenario set and the recorded disposition of the native
//! `at::normal(loc, scale, {n}, generator, kFloat)` result for each scenario.
//!
//! The oracle owns what every scenario must produce. The native class is what the pinned
//! LibTorch 2.14 shim returned when the set was recorded: identical
//! bytes or the same typed error kind make a reference-parity obligation, and a different
//! payload that satisfies the declared `(loc, scale)` (the standard-value bound, overflow and,
//! where the population resolves them, the moments) is the same distribution; everything else
//! is a workspace divergence. A run fails when the live native result stops matching its
//! recorded class. ATen draws from its own generator keyed by `seed ^ counter` and its own
//! Box-Muller blocks, so payloads differ by design, the counter is never range-checked there,
//! and it accepts a NaN or infinite `loc` and an infinite `scale` that this stream refuses.
use std::sync::OnceLock;

use super::NormalScenario;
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
        // Identical bytes: an empty output, zero scale (every lane is `loc`; also `-0.0` scale), a
        // scale below half an F32 step at `loc` (every lane is `loc`), `loc = MAX, scale = 1`.
        ((23, 7), (0.0, ONE), 0, Agrees),
        ((3, u64::MAX), (0.0, ONE), 0, Agrees),
        ((2, 2), (max, ONE), 0, Agrees),
        ((1, 2), (5.0, 0.0), 33, Agrees),
        ((1, 7), (5.0, 0.0), 1, Agrees),
        ((1, 8), (5.0, 0.0), 17, Agrees),
        ((1, 4), (0.0, 0.0), 9, Agrees),
        ((1, 5), (ONE, -0.0), 5, Agrees),
        ((1, 10), (ONE, -0.0), 33, Agrees),
        ((1, 6), (-2.5, 0.0), 3, Agrees),
        ((6, 78), (1e20, 1e10), 33, Agrees),
        ((2, 2), (max, ONE), 3, Agrees),
        ((2, 2), (max, ONE), 33, Agrees),
        // Zero scale at `loc = -0.0`: this stream keeps the `-0.0` bits, ATen's sampler adds a
        // random-signed zero, so the lanes mix both zero signs.
        ((1, 3), (-0.0, 0.0), 9, OtherValues),
        ((1, 9), (-0.0, 0.0), 33, OtherValues),
        // Another stream with the same distribution: the unit normal and a shifted, scaled and
        // narrow one; moments are judged at 65,537 lanes, a smaller population has the range
        // bound only.
        ((5, 0), (0.0, ONE), 1, SameDistribution),
        ((7, 31), (0.0, ONE), 15, SameDistribution),
        ((7, 32), (0.0, ONE), 16, SameDistribution),
        ((99, 1000), (0.0, ONE), 17, SameDistribution),
        ((11, 3), (0.0, ONE), 1000, SameDistribution),
        ((11, 3), (0.0, ONE), 65_537, SameDistribution),
        ((11, 4), (-3.0, 6.0), 1000, SameDistribution),
        ((11, 4), (-3.0, 6.0), 65_537, SameDistribution),
        ((17, 3881), (17.0, 3864.0), 65_537, SameDistribution),
        ((4, 4), (-1000.5, 0.25), 4097, SameDistribution),
        ((14, 14), (0.0, 1e-30), 65_537, SameDistribution),
        ((15, 15), (0.0, 3e37), 65_537, SameDistribution),
        // Scales under 256 F32 steps at `loc` (the lanes are a few steps wide): the range bound
        // only, the payloads differ.
        ((6, 77), (16_777_216.0, 1.5), 257, SameDistribution),
        ((3, 3), (0.0, subnormal), 65, SameDistribution),
        ((3, 4), (-0.0, subnormal), 65, SameDistribution),
        ((3, 5), (0.0, subnormal), 3, SameDistribution),
        ((3, 6), (0.0, subnormal), 65_537, SameDistribution),
        ((13, 13), (ONE, f32::EPSILON), 257, SameDistribution),
        ((12, 12), (ONE, 2.0 * f32::EPSILON), 1025, SameDistribution),
        ((13, 14), (ONE, f32::EPSILON), 65_537, SameDistribution),
        // Overflow to an infinity of the matching sign in both (no endpoint-sum guard); no moment
        // window applies once a lane overflows.
        ((2, 2), (max, max), 3, SameDistribution),
        ((2, 6), (max, max), 33, SameDistribution),
        ((2, 7), (max, max), 65_537, SameDistribution),
        ((2, 4), (-max, max), 3, SameDistribution),
        ((2, 8), (-max, max), 65_537, SameDistribution),
        ((2, 3), (3.0e38, 3.0e38), 3, SameDistribution),
        ((2, 9), (0.0, max), 65_537, SameDistribution),
        ((2, 10), (0.0, 1e38), 65_537, SameDistribution),
        // The last accepted counter ranges.
        ((3, u64::MAX - 8), (0.0, ONE), 8, SameDistribution),
        ((3, u64::MAX - 17), (0.0, ONE), 17, SameDistribution),
        // Refusals of the distribution: the same typed Shape kind in both, also beside a count
        // ATen cannot size (`at::empty` fails first there, as Shape).
        ((7, 13), (0.0, -ONE), 5, Agrees),
        ((7, 13), (0.0, -ONE), 0, Agrees),
        ((7, 14), (0.0, -subnormal), 2, Agrees),
        ((7, 10), (0.0, f32::NAN), 3, Agrees),
        ((7, 16), (0.0, f32::NAN), 0, Agrees),
        ((7, 12), (0.0, f32::NEG_INFINITY), 5, Agrees),
        ((23, 7), (0.0, -ONE), u64::MAX, Agrees),
        ((23, 7), (f32::NAN, ONE), 1 << 62, Agrees),
        ((23, 7), (f32::NAN, ONE), 1 << 63, Agrees),
        // ATen accepts a NaN or infinite `loc` and an infinite `scale` (its payload is NaN or an
        // infinity); this stream refuses them as Shape, also before the counter.
        ((7, 7), (f32::NAN, ONE), 3, OtherValues),
        ((7, 7), (f32::NAN, ONE), 0, OtherValues),
        ((7, 17), (f32::NAN, ONE), 33, OtherValues),
        ((7, 8), (f32::INFINITY, ONE), 1, OtherValues),
        ((7, 9), (f32::NEG_INFINITY, ONE), 17, OtherValues),
        ((7, 11), (0.0, f32::INFINITY), 1, OtherValues),
        ((7, 18), (0.0, f32::INFINITY), 33, OtherValues),
        ((7, 15), (f32::NAN, 0.0), 1, OtherValues),
        ((7, 19), (f32::INFINITY, 0.0), 17, OtherValues),
        ((3, u64::MAX), (f32::NAN, ONE), 3, OtherValues),
        // A counter range that leaves no next coordinate: Shape here, values in ATen, which
        // folds the counter into its seed.
        ((3, u64::MAX - 7), (0.0, ONE), 8, OtherValues),
        ((3, u64::MAX - 16), (0.0, ONE), 17, OtherValues),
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
pub(crate) fn shipped() -> &'static [(NormalScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(NormalScenario, NativeOutcome)>> = OnceLock::new();

    SET.get_or_init(|| {
        rows()
            .into_iter()
            .map(|(key, (loc, scale), count, native)| {
                let scenario = NormalScenario::new(key, (loc.to_bits(), scale.to_bits()), count)
                    .expect("judged count");

                (scenario, native)
            })
            .collect()
    })
}

/// The recorded native class of a shipped scenario; `None` for any other request.
pub(crate) fn native_of(scenario: &NormalScenario) -> Option<NativeOutcome> {
    shipped()
        .iter()
        .find(|(candidate, _)| candidate == scenario)
        .map(|(_, native)| *native)
}

impl NormalScenario {
    /// True when the live native outcome is the recorded `class` for this scenario. A random
    /// sampler's payload is judged against the declared parameters' reach and moments; the other
    /// classes are bytes or typed kinds against the oracle.
    pub(crate) fn native_holds(&self, class: NativeOutcome, native: &WorkerOutcome) -> bool {
        match class {
            NativeOutcome::SameDistribution => {
                self.judge_distribution(native) && !self.judge(native)
            }
            _ => class.holds(&self.expected, native),
        }
    }
}
