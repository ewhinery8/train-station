//! Typed cast-gradient scenarios of an F16, BF16, F32, F64, C64 or C128 source on a seeded wire: one `cast` of a
//! tracked leaf to a target dtype and mode, a cotangent in the target's element type, and the
//! outcome the definitions prescribe. A differentiable target (an F32 source: F64, F16, BF16,
//! C64, C128; an F64 source: F32, F16, BF16, C64, C128; an F16 source: F32, F64, BF16, C64,
//! C128; a C64 source: F32, F64, F16, BF16, C128; a C128 source: F32, F64, F16, BF16, C64) returns the cotangent as a gradient of
//! the leaf in the source's own dtype, exact to the bit (a NaN lane matches any NaN); a Bool or
//! integer target is not differentiable, so its backward pass is refused with the typed
//! gradient error, or, when the mode rejects an element, the conversion itself fails with the
//! typed execution error. Expectations never call the library (see `oracle`). Every scenario
//! of the six tables is shipped with the native class recorded for it (see `native`):
//! reference parity where LibTorch's backward agrees, a workspace divergence where it returns
//! no gradient or cannot answer.
//! Other source dtypes add `SourceDtype` variants and rows, not another owner.
mod native;
mod oracle;
mod scenarios;
mod scenarios_bf16;
mod scenarios_c128;
mod scenarios_c64;
mod scenarios_f16;
mod scenarios_f64;
pub(in crate::correctness) mod seeds;
#[cfg(test)]
mod tests;
mod wire;

use train_station::ErrorKind;

use crate::contract::{CastIntValidation, ValidationOperation};
use crate::correctness::oracle::int_cast::Mode;
use crate::fixture::FixtureDtype;
use crate::worker::{CaseRequest, GradSlot, RunKind, WorkerOutcome};
use crate::{Fixture, ValidationError, ValidationErrorKind};
pub(crate) use native::NativeClass;
use oracle::{ComplexLane, WideComplexLane};
pub(in crate::correctness) use scenarios::named;
pub(in crate::correctness) use seeds::{cases, ledger_rows};
pub(crate) use wire::{Seed, Source, SourceDtype, View, result_width};

/// Scenario names of the typed cast gradient start with this.
pub(crate) const SCENARIO_PREFIX: &str = "cast_gradient_typed_";

/// What the scenario's call must produce.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Expected {
    /// The gradient of the leaf in the source's dtype: its shape and the exact bits of every
    /// lane (an F16 or F32 lane fills the low 16 or 32 bits of its word).
    Gradient { shape: Vec<usize>, bits: Vec<u64> },
    /// The call fails, atomically, with this typed kind: `Gradient` for the refused backward
    /// pass of a detached result, `Execution` for a conversion the mode rejects.
    Refused(ErrorKind),
}

/// The verdicts of the two checks of a scenario: the outcome has the prescribed state, and its
/// values equal the prescribed values (for a refusal, the same fact).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Judgement {
    pub state: Result<(), String>,
    pub values: Result<(), String>,
}

/// One cast of the source to `target` in `mode`, with its cotangent and expected outcome.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CastGradientScenario {
    label: String,
    target: &'static str,
    mode: Mode,
    source: Source,
    seed: Option<Seed>,
    expected: Expected,
}

impl CastGradientScenario {
    /// A differentiable target: the cotangent's own type names the target and the expected
    /// gradient is the oracle's scatter of its cast-back to the source dtype through the view.
    /// The cotangent is never the source's own dtype (that cast returns early). An empty F64
    /// cotangent has no dtype on the worker wire (zero bytes), so it is refused.
    pub(crate) fn differentiable(
        label: &str,
        (mode, source): (Mode, Source),
        seed: Seed,
    ) -> Result<Self, ValidationError> {
        if seed.len() != source.lanes() {
            return Err(wire::setup(
                "the cotangent does not have one element per result lane",
            ));
        }
        if seed.target() == source.dtype.name() {
            return Err(wire::setup(
                "a cast to the source's own dtype returns the source",
            ));
        }
        if matches!(seed, Seed::F64(_)) && source.lanes() == 0 {
            return Err(wire::setup(
                "an empty F64 cotangent has no dtype on the worker wire",
            ));
        }
        if source.dtype == SourceDtype::F64 && matches!(source.view, View::Offset(_)) {
            return Err(wire::setup(
                "a slice of a tracked F64 leaf has an F32-only view adjoint",
            ));
        }
        if source.view != View::Identity && !source.is_finite() {
            return Err(wire::setup("a viewed source holds finite elements"));
        }

        let (shape, bits) = match source.dtype {
            SourceDtype::F16 => {
                let (shape, lanes) = oracle::leaf_gradient(&source, &oracle::cast_back_half(&seed));

                (shape, lanes.iter().map(|lane| u64::from(lane.0)).collect())
            }
            SourceDtype::Bf16 => {
                let (shape, lanes) = oracle::leaf_gradient(&source, &oracle::cast_back_bf16(&seed));

                (shape, lanes.iter().map(|lane| u64::from(lane.0)).collect())
            }
            SourceDtype::F32 => {
                let (shape, lanes) = oracle::leaf_gradient(&source, &oracle::cast_back(&seed));
                let bits = lanes.iter().map(|lane| u64::from(lane.to_bits())).collect();

                (shape, bits)
            }
            SourceDtype::F64 => {
                let (shape, lanes) = oracle::leaf_gradient(&source, &oracle::cast_back_wide(&seed));

                (shape, lanes.iter().map(|lane| lane.to_bits()).collect())
            }
            SourceDtype::C64 => {
                let (shape, lanes) =
                    oracle::leaf_gradient(&source, &oracle::cast_back_complex(&seed));
                let bits = lanes
                    .iter()
                    .map(|&ComplexLane([real, imaginary])| {
                        u64::from(real.to_bits()) | (u64::from(imaginary.to_bits()) << 32)
                    })
                    .collect();

                (shape, bits)
            }
            SourceDtype::C128 => {
                let (shape, lanes) =
                    oracle::leaf_gradient(&source, &oracle::cast_back_wide_complex(&seed));
                let bits = lanes
                    .iter()
                    .flat_map(|&WideComplexLane([real, imaginary])| {
                        [real.to_bits(), imaginary.to_bits()]
                    })
                    .collect();

                (shape, bits)
            }
        };
        let expected = Expected::Gradient { shape, bits };

        Ok(Self {
            label: label.to_string(),
            target: seed.target(),
            mode,
            source,
            seed: Some(seed),
            expected,
        })
    }

    /// A Bool or integer target: the exact-integer oracle decides between the refused backward
    /// pass and the rejected conversion.
    pub(crate) fn detached(
        label: &str,
        target: &'static str,
        (mode, source): (Mode, Source),
    ) -> Result<Self, ValidationError> {
        if !scenarios::DETACHED.contains(&target) {
            return Err(wire::setup("a detached target is Bool or an integer dtype"));
        }
        let expected = oracle::detached(&source, target, mode);

        Ok(Self {
            label: label.to_string(),
            target,
            mode,
            source,
            seed: None,
            expected,
        })
    }

    /// Identity: source dtype, target, mode and label.
    pub(crate) fn name(&self) -> String {
        format!(
            "{SCENARIO_PREFIX}{}_{}_{}_{}",
            self.source.dtype.name(),
            self.target,
            self.mode.name(),
            self.label
        )
    }

    /// The cast attribute bytes: the target's fixture dtype code and the mode word.
    pub(crate) fn attributes(&self) -> Vec<u8> {
        let code = FixtureDtype::named(self.target)
            .expect("a fixture dtype")
            .code;

        [code.to_le_bytes(), self.mode.word().to_le_bytes()].concat()
    }

    /// The cotangent the request carries: the scenario's, or ones for a detached result (the
    /// refusal and the rejection both happen before the cotangent is read).
    pub(crate) fn seed_encoded(&self) -> crate::worker::EncodedTensor {
        let shape = self.source.view_shape();
        match &self.seed {
            Some(seed) => seed.encoded(&shape),
            None => crate::worker::EncodedTensor::new(
                shape.iter().map(|&extent| extent as u64).collect(),
                (0..self.source.lanes())
                    .flat_map(|_| 1f32.to_le_bytes())
                    .collect(),
            ),
        }
    }

    /// The fixture of the call: the one tracked F32 leaf viewed as declared.
    pub(crate) fn fixture(&self) -> Result<Fixture, ValidationError> {
        self.source.fixture()
    }

    /// The seeded VJP request of the cast on the shared `cast` contract.
    pub(crate) fn case_request(&self, case_id: &str) -> Result<CaseRequest, ValidationError> {
        let contract = CastIntValidation::contract();
        let fixture = self.fixture()?;

        Ok(CaseRequest::new(
            case_id,
            (contract.name(), contract.semantic_version()),
            (self.attributes(), fixture.encode()?),
        )
        .with_run_kind(RunKind::Vjp)
        .with_seed(self.seed_encoded()))
    }

    /// The gradient LibTorch returns where it differs from the expectation: a half leaf's wide
    /// cotangent rounds to the half format through F32 (see
    /// `oracle::HalfFormat::cast_back_through_f32`). `None` where the two single-step and
    /// two-step roundings agree on every lane.
    pub(crate) fn narrowed_through_f32(&self) -> Option<Expected> {
        let seed = self.seed.as_ref()?;

        let (shape, bits): (_, Vec<u64>) = match self.source.dtype {
            SourceDtype::F16 => {
                let lanes = oracle::BINARY16.cast_back_through_f32(seed)?;
                let lanes: Vec<_> = lanes.into_iter().map(oracle::HalfLane).collect();
                let (shape, leaf) = oracle::leaf_gradient(&self.source, &lanes);

                (shape, leaf.iter().map(|lane| u64::from(lane.0)).collect())
            }
            SourceDtype::Bf16 => {
                let lanes = oracle::BFLOAT16.cast_back_through_f32(seed)?;
                let lanes: Vec<_> = lanes.into_iter().map(oracle::Bf16Lane).collect();
                let (shape, leaf) = oracle::leaf_gradient(&self.source, &lanes);

                (shape, leaf.iter().map(|lane| u64::from(lane.0)).collect())
            }
            SourceDtype::F32 | SourceDtype::F64 | SourceDtype::C64 | SourceDtype::C128 => {
                return None;
            }
        };

        let Expected::Gradient { bits: single, .. } = &self.expected else {
            return None;
        };

        (&bits != single).then_some(Expected::Gradient { shape, bits })
    }

    /// Judges a worker outcome against the expectation, never with a tolerance.
    pub(crate) fn judge(&self, outcome: &WorkerOutcome) -> Judgement {
        self.judge_against(&self.expected, outcome)
    }

    /// Judges a worker outcome against `expected` instead of the scenario's own expectation.
    pub(crate) fn judge_against(&self, expected: &Expected, outcome: &WorkerOutcome) -> Judgement {
        match (expected, outcome) {
            (Expected::Gradient { shape, bits }, WorkerOutcome::Checked { outputs, grads, .. }) => {
                self.judge_gradient((shape, bits), (outputs, grads))
            }
            (
                Expected::Refused(kind),
                WorkerOutcome::Failure {
                    kind: ValidationErrorKind::Operation,
                    operation_kind,
                    mutation_atomic: true,
                    ..
                },
            ) if operation_kind == &Some(*kind) => Judgement::both(Ok(())),
            (expected, other) => Judgement::both(Err(format!(
                "expected {expected:?}, observed {}",
                describe(other)
            ))),
        }
    }

    fn judge_gradient(
        &self,
        (shape, bits): (&[usize], &[u64]),
        (outputs, grads): (&[crate::worker::EncodedTensor], &[GradSlot]),
    ) -> Judgement {
        let width = result_width(self.target).expect("a differentiable target");
        let result_ok = matches!(outputs, [output]
            if output.shape() == self.source.view_shape().iter().map(|&extent| extent as u64).collect::<Vec<_>>()
                && output.bytes().len() == self.source.lanes() * width);
        let width = self.source.dtype.word_width();
        let want_shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();

        let [GradSlot::Defined(grad)] = grads else {
            return Judgement::both(Err("no gradient was published for the leaf".to_string()));
        };

        let state = if !result_ok {
            Err("the result is not the target dtype's tensor of the view's shape".to_string())
        } else if grad.shape() != want_shape || grad.bytes().len() != bits.len() * width {
            Err(format!(
                "gradient shape {:?} with {} bytes, expected {want_shape:?} of {}",
                grad.shape(),
                grad.bytes().len(),
                self.source.dtype.name()
            ))
        } else {
            Ok(())
        };
        let values = if state.is_err() {
            Err("gradient state is wrong".to_string())
        } else {
            lanes_match(bits, grad.bytes(), self.source.dtype)
        };

        Judgement { state, values }
    }
}

impl CastGradientScenario {
    #[cfg(test)]
    pub(crate) const fn source(&self) -> &Source {
        &self.source
    }

    pub(crate) const fn source_dtype(&self) -> SourceDtype {
        self.source.dtype
    }

    pub(crate) const fn target(&self) -> &'static str {
        self.target
    }

    pub(crate) const fn mode(&self) -> Mode {
        self.mode
    }

    pub(crate) const fn expected(&self) -> &Expected {
        &self.expected
    }
}

impl Judgement {
    fn both(verdict: Result<(), String>) -> Self {
        Self {
            state: verdict.clone(),
            values: verdict,
        }
    }
}

/// Bit equality of every lane at the source's width, except that any NaN equals any NaN (a
/// payload is no part of the contract); a complex lane compares its real and imaginary component
/// each on its own, so a signed zero or a NaN in one never excuses the other.
fn lanes_match(expected: &[u64], actual: &[u8], dtype: SourceDtype) -> Result<(), String> {
    for (lane, (&want, got)) in expected
        .iter()
        .zip(actual.chunks_exact(dtype.word_width()))
        .enumerate()
    {
        let mut word = [0u8; 8];
        word[..got.len()].copy_from_slice(got);
        let got = u64::from_le_bytes(word);
        let same = match dtype {
            SourceDtype::C64 => [0, 32].into_iter().all(|shift| {
                let (want, got) = ((want >> shift) as u32, (got >> shift) as u32);

                got == want || (f32::from_bits(want).is_nan() && f32::from_bits(got).is_nan())
            }),
            _ => {
                let nan = |bits: u64| match dtype {
                    SourceDtype::F16 => bits & 0x7fff > 0x7c00,
                    SourceDtype::Bf16 => bits & 0x7fff > 0x7f80,
                    SourceDtype::F32 => f32::from_bits(bits as u32).is_nan(),
                    _ => f64::from_bits(bits).is_nan(),
                };

                got == want || (nan(want) && nan(got))
            }
        };

        if !same {
            return Err(format!("lane {lane}: got {got:#x}, want {want:#x}"));
        }
    }

    Ok(())
}

fn describe(outcome: &WorkerOutcome) -> String {
    match outcome {
        WorkerOutcome::Failure {
            kind,
            operation_kind,
            mutation_atomic,
            message,
        } => format!("failure {kind:?}/{operation_kind:?} atomic={mutation_atomic}: {message}"),
        WorkerOutcome::Checked { grads, .. } => {
            format!("checked with {} gradient slots", grads.len())
        }
        WorkerOutcome::Outputs(_) => "outputs without a gradient run".to_string(),
        WorkerOutcome::Timed { .. } => "a timed outcome".to_string(),
        WorkerOutcome::Completed { .. } => {
            "a lifecycle proof without an ordinary gradient run".to_string()
        }
    }
}
