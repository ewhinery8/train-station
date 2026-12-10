//! The shipped typed `linspace` scenario set and the recorded disposition of the native
//! `at::linspace(float, float, steps, kFloat)` result for each scenario.
//!
//! The oracle owns what every scenario must produce. The native class is what the pinned LibTorch
//! 2.14 shim returned when the set was recorded: bit-identical bytes or
//! the same typed error kind make a reference-parity obligation; everything else is a workspace
//! divergence, and a run fails when the live native result stops matching its recorded class.
//! ATen interpolates in F32 from both ends and never checks the endpoints, the candidate
//! interpolates in F64 from the start with one rounding and refuses nonfinite endpoints, so the
//! two differ in interior ulps, zero signs, `+-MAX` spans and nonfinite endpoints by design.
use std::sync::OnceLock;

use super::LinspaceScenario;
use crate::correctness::arange_typed::NativeOutcome;

const ONE: f32 = 1.0;

/// Start, end, count and the recorded native class.
type Row = (f32, f32, u64, NativeOutcome);

fn rows() -> Vec<Row> {
    use NativeOutcome::{Agrees, DifferentRefusal, OtherValues};

    let subnormal = f32::from_bits(1);

    vec![
        // Bit-identical to ATen: step counts 0 to 3, exact binary fractions, equal and descending
        // endpoints with exact steps, and two subnormal rows without a rounding tie.
        (-ONE, ONE, 5, Agrees),
        (-ONE, ONE, 0, Agrees),
        (3.0, 9.0, 1, Agrees),
        (-0.0, 5.0, 1, Agrees),
        (-2.5, 7.5, 2, Agrees),
        (0.0, ONE, 3, Agrees),
        (0.0, 10.0, 11, Agrees),
        (4.0, -4.0, 9, Agrees),
        (2.5, 2.5, 5, Agrees),
        (0.0, 0.0, 5, Agrees),
        (subnormal, f32::from_bits(5), 4, Agrees),
        (-subnormal, subnormal, 3, Agrees),
        (0.0, f32::MAX, 4, Agrees),
        (f32::MAX, f32::MAX, 3, Agrees),
        (-ONE, ONE, 33, Agrees),
        (-ONE, ONE, 65_537, Agrees),
        // Interior lanes: one rounding of an F64 value against ATen's F32 two-sided steps.
        (0.0, ONE, 7, OtherValues),
        (0.0, ONE, 8, OtherValues),
        (0.0, 0.1, 11, OtherValues),
        (-1.0 / 3.0, 7.0 / 3.0, 17, OtherValues),
        (ONE, 0.0, 7, OtherValues),
        (0.0, ONE, 1001, OtherValues),
        // Zero signs: interior zeros are `+0` here, ATen keeps the sign of its F32 step.
        (-0.0, 0.0, 5, OtherValues),
        (0.0, -0.0, 5, OtherValues),
        (-0.0, -0.0, 5, OtherValues),
        // A subnormal tie rounds to even here and away in ATen's F32 step.
        (0.0, subnormal, 5, OtherValues),
        // `end - start` overflows in ATen's F32 step; the F64 interpolation is finite.
        (-f32::MAX, f32::MAX, 3, OtherValues),
        (-f32::MAX, f32::MAX, 5, OtherValues),
        // Nonfinite endpoints are refused here; ATen returns NaN or infinite lanes.
        (f32::NAN, ONE, 3, OtherValues),
        (0.0, f32::NAN, 0, OtherValues),
        (0.0, f32::INFINITY, 2, OtherValues),
        (f32::NEG_INFINITY, 0.0, 1, OtherValues),
        (f32::NEG_INFINITY, f32::INFINITY, 3, OtherValues),
        // Counts the layout cannot address: Layout here; ATen refuses a storage overflow or a
        // negative count (the wire count cast to `int64`) as the shared Shape kind.
        (-ONE, ONE, 1 << 62, DifferentRefusal),
        (-ONE, ONE, 1 << 63, DifferentRefusal),
        (-ONE, ONE, u64::MAX, DifferentRefusal),
        // The endpoint check wins over the count here and in ATen's count refusal: Shape twice.
        (f32::NAN, ONE, 1 << 63, Agrees),
    ]
}

/// The shipped scenarios with their recorded native disposition, built once.
pub(crate) fn shipped() -> &'static [(LinspaceScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(LinspaceScenario, NativeOutcome)>> = OnceLock::new();

    SET.get_or_init(|| {
        rows()
            .into_iter()
            .map(|(start, end, count, native)| {
                let scenario = LinspaceScenario::new((start.to_bits(), end.to_bits()), count)
                    .expect("judged count");

                (scenario, native)
            })
            .collect()
    })
}

/// The recorded native class of a shipped scenario; `None` for any other request.
pub(crate) fn native_of(scenario: &LinspaceScenario) -> Option<NativeOutcome> {
    shipped()
        .iter()
        .find(|(candidate, _)| candidate == scenario)
        .map(|(_, native)| *native)
}
