//! The recorded native disposition of every cast-gradient scenario: what the pinned LibTorch
//! 2.14 shim (`Tensor::to` and its autograd backward, recipe 107) returned for the scenario's
//! seeded request when the set was recorded for each source dtype. The
//! oracle owns what every scenario must
//! produce; the class decides whether a scenario is a reference-parity obligation or a
//! workspace divergence, and a run fails when the live native result leaves its class.
use super::{CastGradientScenario, Expected};
use crate::ValidationErrorKind;
use crate::correctness::oracle::int_cast::Mode;
use crate::worker::{GradSlot, WorkerOutcome};

/// How the native reference answers a scenario, relative to the oracle.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum NativeClass {
    /// A differentiable target: the native gradient equals the independent expectation bit for
    /// bit (any NaN equals any NaN), in every mode, special value and layout of the table.
    Agrees,
    /// A half (F16 or BF16) leaf's F64 or C128 cotangent where one rounding and LibTorch's two
    /// differ: the native gradient is the cotangent narrowed to F32 and then rounded to the half
    /// format (a `c10::Half` and a `c10::BFloat16` are built from a float), so it differs from
    /// the single rounding the workspace returns on a lane the F32 step moves (a value just below a tie or below the overflow
    /// midpoint). The workspace is correct; the native gradient equals the two-step expectation
    /// bit for bit.
    DoubleRounds,
    /// A Bool or integer target LibTorch converts (the `Truncate` mode, which is `Tensor::to`):
    /// the result does not require grad, so the native run returns the converted tensor and no
    /// gradient where the workspace refuses the backward pass with the typed gradient error.
    NoGradient,
    /// The native shim cannot answer: `Exact` and `Saturate` have no ATen counterpart for a
    /// float source and an integer target, and 128-bit integers have no LibTorch scalar type.
    NoAnalogue,
}

impl NativeClass {
    /// The recorded class of a scenario, from the observation of every request of the F32, F64,
    /// F16, BF16, C64 and C128 tables (the answer depends on the target and the mode, not on
    /// the source dtype).
    pub(crate) fn of(scenario: &CastGradientScenario) -> Self {
        match scenario.expected() {
            Expected::Gradient { .. } if scenario.narrowed_through_f32().is_some() => {
                Self::DoubleRounds
            }
            Expected::Gradient { .. } => Self::Agrees,
            Expected::Refused(_)
                if matches!(scenario.target(), "i128" | "u128")
                    || scenario.mode() != Mode::Truncate =>
            {
                Self::NoAnalogue
            }
            Expected::Refused(_) => Self::NoGradient,
        }
    }

    /// True when the live native outcome is this class for `scenario`.
    pub(crate) fn holds(self, scenario: &CastGradientScenario, native: &WorkerOutcome) -> bool {
        match (self, native) {
            (Self::Agrees, native) => {
                let verdict = scenario.judge(native);
                verdict.state.is_ok() && verdict.values.is_ok()
            }
            (Self::DoubleRounds, native) => {
                let expected = scenario
                    .narrowed_through_f32()
                    .expect("a double-rounding class has a two-step expectation");
                let verdict = scenario.judge_against(&expected, native);

                verdict.state.is_ok() && verdict.values.is_ok()
            }
            (Self::NoGradient, WorkerOutcome::Checked { outputs, grads, .. }) => {
                matches!(grads.as_slice(), [GradSlot::Unused]) && outputs.len() == 1
            }
            (Self::NoAnalogue, WorkerOutcome::Failure { kind, .. }) => {
                *kind == ValidationErrorKind::Setup
            }
            _ => false,
        }
    }

    /// Whether the native reference answers at all (the class has a reference to compare).
    pub(crate) const fn has_reference(self) -> bool {
        !matches!(self, Self::NoAnalogue)
    }
}
