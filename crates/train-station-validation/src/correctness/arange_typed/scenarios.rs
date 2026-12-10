//! The shipped typed `arange` scenario set and the recorded disposition of the native
//! `at::arange(Scalar, Scalar, Scalar, TensorOptions)` result for each scenario.
//!
//! The oracle owns what every scenario must produce. The native disposition is what the pinned
//! LibTorch 2.14 shim returned when the set was recorded:
//! it decides whether a scenario is a reference-parity obligation or a workspace
//! divergence, and a run fails when the live native result stops matching its recorded class.
use std::sync::OnceLock;

use train_station::ErrorKind;

use super::{ArangeScenario, Expected};
use crate::ValidationErrorKind;
use crate::contract::{RangeKind, RangePlacement, TypedArange};
use crate::worker::WorkerOutcome;

/// How the native reference answers a scenario, relative to the oracle.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum NativeOutcome {
    /// Identical shape and bytes, or the same typed error kind.
    Agrees,
    /// The native call refuses with a `Shape` error where the oracle prescribes values.
    Refuses,
    /// The native call returns values the oracle does not prescribe (a different dtype or
    /// element count, truncation or wrap), or values where the oracle prescribes an error.
    OtherValues,
    /// The native shim has no analogue (128-bit integers, an unregistered device).
    NoAnalogue,
    /// The native call refuses where the oracle prescribes an error too, but with another typed
    /// kind (a layout refusal here, a native shape refusal there).
    DifferentRefusal,
    /// A random sampler: the native values differ from the oracle's stream and satisfy the same
    /// distribution contract (declared interval, moments where the population resolves them).
    /// Only the scenario that knows its interval can judge this class; `holds` is false for it.
    SameDistribution,
}

impl NativeOutcome {
    /// True when the live native outcome is this recorded class for `expected`.
    pub(crate) fn holds(self, expected: &Expected, native: &WorkerOutcome) -> bool {
        let values = match native {
            WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs
                .first()
                .map(|output| (output.shape().to_vec(), output.bytes().to_vec())),
            _ => None,
        };
        let refusal = match native {
            WorkerOutcome::Failure {
                kind: ValidationErrorKind::Operation,
                operation_kind,
                ..
            } => *operation_kind,
            _ => None,
        };
        let setup_refusal = matches!(
            native,
            WorkerOutcome::Failure {
                kind: ValidationErrorKind::Setup,
                ..
            }
        );

        match (self, expected) {
            (Self::Agrees, Expected::Values { count, bytes }) => {
                values.is_some_and(|(shape, actual)| shape == [*count as u64] && &actual == bytes)
            }
            (Self::Agrees, Expected::Error(kind)) => refusal == Some(*kind),
            (Self::Refuses, Expected::Values { .. }) => refusal == Some(ErrorKind::Shape),
            (Self::OtherValues, Expected::Values { count, bytes }) => {
                values.is_some_and(|(shape, actual)| shape != [*count as u64] || &actual != bytes)
            }
            (Self::OtherValues, Expected::Error(_)) => values.is_some(),
            (Self::DifferentRefusal, Expected::Error(kind)) => {
                refusal.is_some_and(|actual| actual != *kind)
            }
            (Self::NoAnalogue, _) => setup_refusal,
            _ => false,
        }
    }
}

type Row = (
    RangeKind,
    [u128; 3],
    (Option<RangeKind>, RangePlacement),
    NativeOutcome,
);

fn signed(value: i128) -> u128 {
    value as u128
}

fn f64_bits(value: f64) -> u128 {
    u128::from(value.to_bits())
}

fn f32_bits(value: f32) -> u128 {
    u128::from(value.to_bits())
}

fn rows() -> Vec<Row> {
    use NativeOutcome::{Agrees, NoAnalogue, OtherValues, Refuses};
    use RangeKind::{Bf16, F16, F32, F64, I8, I16, I32, I64, I128, U8, U16, U32, U64, U128};
    use RangePlacement::{RegisteredCpu, Unplaced, UnregisteredDevice};

    let i64_max = i128::from(i64::MAX);
    let i64_min = i128::from(i64::MIN);
    let u64_max = u128::from(u64::MAX);

    vec![
        // Integer sources into their own and wider integer outputs.
        (
            I64,
            [signed(-7), signed(3), 1],
            (Some(I64), Unplaced),
            Agrees,
        ),
        (
            I64,
            [signed(-7), signed(3), 1],
            (Some(I64), RegisteredCpu),
            Agrees,
        ),
        (
            I64,
            [5, signed(-4), signed(-3)],
            (Some(I64), Unplaced),
            Agrees,
        ),
        (I64, [0, 5, 1], (None, Unplaced), Agrees),
        (I64, [0, 5, 1], (Some(F64), Unplaced), Agrees),
        (I8, [signed(-3), 4, 2], (Some(F32), Unplaced), Agrees),
        (I8, [signed(-3), 4, 2], (Some(F16), Unplaced), Agrees),
        (I16, [signed(-9), 9, 4], (Some(I16), Unplaced), Agrees),
        (I32, [signed(-2), 6, 3], (Some(I64), Unplaced), Agrees),
        (U8, [0, 9, 2], (Some(U8), Unplaced), Agrees),
        (U16, [1, 9, 3], (Some(I32), Unplaced), Agrees),
        (U16, [1, 9, 3], (Some(U16), Unplaced), Refuses),
        (I64, [0, 65_537, 1], (Some(I64), Unplaced), Agrees),
        // Native no-dtype inference differs from the source kind the candidate keeps.
        (I8, [0, 4, 1], (None, Unplaced), OtherValues),
        (I32, [0, 4, 1], (None, Unplaced), OtherValues),
        // ATen CPU has no UInt32/UInt64 arange kernel.
        (U64, [0, 5, 1], (Some(U64), Unplaced), Refuses),
        (U32, [3, 9, 2], (Some(U32), Unplaced), Refuses),
        // Real sources.
        (
            F32,
            [f32_bits(0.0), f32_bits(1.0), f32_bits(0.25)],
            (Some(F32), Unplaced),
            Agrees,
        ),
        (
            F32,
            [f32_bits(0.0), f32_bits(3.0), f32_bits(1.0)],
            (None, Unplaced),
            Agrees,
        ),
        (
            F64,
            [f64_bits(0.0), f64_bits(1.0), f64_bits(0.1)],
            (Some(F64), Unplaced),
            Agrees,
        ),
        (
            F64,
            [f64_bits(0.0), f64_bits(1.0), f64_bits(0.1)],
            (Some(F32), Unplaced),
            Agrees,
        ),
        (
            F64,
            [f64_bits(0.0), f64_bits(3.0), f64_bits(1.0)],
            (None, Unplaced),
            OtherValues,
        ),
        (F16, [0, 0x4400, 0x3800], (Some(F16), Unplaced), Agrees),
        (F16, [0, 0x4400, 0x3800], (Some(F32), Unplaced), Agrees),
        (Bf16, [0, 0x4080, 0x3F80], (Some(Bf16), Unplaced), Agrees),
        (
            F32,
            [f32_bits(-f32::MAX), f32_bits(f32::MAX), f32_bits(f32::MAX)],
            (Some(F32), Unplaced),
            Agrees,
        ),
        // Empty ranges bypass value validation; a wrong direction is a native Shape error.
        (I64, [5, 5, 1], (Some(I64), Unplaced), Agrees),
        (I64, [5, 0, 1], (Some(I64), Unplaced), Refuses),
        (I64, [0, 5, signed(-1)], (Some(I64), Unplaced), Refuses),
        (
            F64,
            [f64_bits(1.0), f64_bits(0.0), f64_bits(0.5)],
            (Some(F64), Unplaced),
            Refuses,
        ),
        // Zero and nonfinite steps and endpoints are Shape errors on both sides.
        (I64, [0, 4, 0], (Some(I64), Unplaced), Agrees),
        (
            F64,
            [f64_bits(0.0), f64_bits(4.0), f64_bits(0.0)],
            (Some(F64), Unplaced),
            Agrees,
        ),
        (
            F64,
            [f64_bits(0.0), f64_bits(4.0), f64_bits(f64::NAN)],
            (Some(F64), Unplaced),
            Agrees,
        ),
        (
            F32,
            [f32_bits(0.0), f32_bits(f32::INFINITY), f32_bits(1.0)],
            (Some(F32), Unplaced),
            Agrees,
        ),
        (
            F64,
            [f64_bits(f64::NAN), f64_bits(4.0), f64_bits(1.0)],
            (Some(F64), Unplaced),
            Agrees,
        ),
        // Fractional real-to-integer start and step: the candidate refuses, the native truncates.
        (
            F64,
            [f64_bits(0.5), f64_bits(4.0), f64_bits(1.0)],
            (Some(I64), Unplaced),
            OtherValues,
        ),
        (
            F64,
            [f64_bits(0.0), f64_bits(4.0), f64_bits(0.5)],
            (Some(I32), Unplaced),
            OtherValues,
        ),
        (
            F64,
            [f64_bits(0.0), f64_bits(3.5), f64_bits(1.0)],
            (Some(I64), Unplaced),
            Agrees,
        ),
        // Integer output limits.
        (
            I64,
            [signed(-128), signed(128), 64],
            (Some(I8), Unplaced),
            Agrees,
        ),
        (I64, [0, 300, 100], (Some(I8), Unplaced), OtherValues),
        (
            I64,
            [signed(-129), signed(-120), 3],
            (Some(I8), Unplaced),
            OtherValues,
        ),
        (U64, [250, 256, 3], (Some(U8), Unplaced), Agrees),
        (U64, [250, 260, 5], (Some(U8), Unplaced), Agrees),
        (I64, [signed(-2), 3, 1], (Some(U8), Unplaced), OtherValues),
        (
            I64,
            [signed(i64_max - 2), signed(i64_max), 1],
            (Some(I64), Unplaced),
            Agrees,
        ),
        (
            I64,
            [signed(i64_min), signed(i64_min + 2), 1],
            (Some(I64), Unplaced),
            Agrees,
        ),
        (
            U64,
            [u64_max - 2, u64_max, 1],
            (Some(U64), Unplaced),
            Refuses,
        ),
        (
            U64,
            [u64_max - 2, u64_max, 1],
            (Some(F64), Unplaced),
            OtherValues,
        ),
        // No native scalar type for 128-bit integers; the oracle is exact through 128 bits.
        (I128, [0, 3, 1], (Some(I64), Unplaced), NoAnalogue),
        (I64, [0, 3, 1], (Some(I128), Unplaced), NoAnalogue),
        (
            I128,
            [signed(i64_max), signed(i64_max + 3), 1],
            (Some(I128), Unplaced),
            NoAnalogue,
        ),
        (
            U128,
            [u64_max, u64_max + 3, 1],
            (Some(U128), Unplaced),
            NoAnalogue,
        ),
        (U128, [0, 3, 1], (Some(U64), RegisteredCpu), NoAnalogue),
        (I128, [0, 3, 0], (Some(I128), Unplaced), NoAnalogue),
        // An unregistered device is a Device error after the values are validated.
        (I64, [0, 3, 1], (Some(I64), UnregisteredDevice), NoAnalogue),
        (I64, [0, 3, 0], (Some(I64), UnregisteredDevice), NoAnalogue),
    ]
}

/// The shipped scenarios with their recorded native disposition, built once.
pub(crate) fn shipped() -> &'static [(ArangeScenario, NativeOutcome)] {
    static SET: OnceLock<Vec<(ArangeScenario, NativeOutcome)>> = OnceLock::new();

    SET.get_or_init(|| {
        rows()
            .into_iter()
            .map(|(source, bounds, options, native)| {
                let request =
                    TypedArange::try_new(source, bounds, options).expect("canonical bounds");

                (ArangeScenario::new(request).expect("judged count"), native)
            })
            .collect()
    })
}

/// The recorded native class of a shipped scenario; `None` for any other request.
pub(crate) fn native_of(scenario: &ArangeScenario) -> Option<NativeOutcome> {
    shipped()
        .iter()
        .find(|(candidate, _)| candidate == scenario)
        .map(|(_, native)| *native)
}
