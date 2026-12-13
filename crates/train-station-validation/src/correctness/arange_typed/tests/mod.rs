pub(super) mod format_tests;
pub(super) mod judge;
pub(super) mod real;
pub(super) mod seeds_tests;

use std::collections::HashSet;

use train_station::{Bf16, ErrorKind, F16};

use super::oracle::MAXIMUM_COUNT;
use super::{ArangeScenario, Expected, SCENARIO_PREFIX};
use crate::contract::{RangeKind, RangePlacement, TypedArange};
use crate::worker::process::encode_outputs;
use crate::worker::{CandidateCall, CandidateRegistry, WorkerOutcome};
use crate::{ValidationError, ValidationErrorKind};

/// The library's own run of one typed request, as the worker reports it.
pub(super) fn invoke(registry: &CandidateRegistry, request: &TypedArange) -> WorkerOutcome {
    let result = registry.invoke(CandidateCall {
        name: "arange",
        version: "typed-1.0.0",
        attributes: &request.encode(),
        inputs: &[],
    });

    match result {
        Ok(tensors) => encode_outputs(&tensors).unwrap(),
        Err(error) => failure(&error),
    }
}

pub(super) fn failure(error: &ValidationError) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: error.kind(),
        message: error.message().to_string(),
        operation_kind: error.operation_kind(),
        mutation_atomic: error.mutation_atomic(),
    }
}

/// Library encoding of a test bound into a source kind's canonical payload, `None` when the
/// kind cannot hold the number. The oracle decodes these bits itself.
fn payload(kind: RangeKind, value: f64) -> Option<u128> {
    let integral = value.fract() == 0.0;
    let bits = match kind {
        RangeKind::F16 => u128::from(F16::from_f64(value).to_bits()),
        RangeKind::Bf16 => u128::from(Bf16::from_f64(value).to_bits()),
        RangeKind::F32 => u128::from((value as f32).to_bits()),
        RangeKind::F64 => u128::from(value.to_bits()),
        _ if !integral => return None,
        _ => (value as i128) as u128,
    };

    kind.admits(bits).then_some(bits)
}

fn request(
    source: RangeKind,
    bounds: [f64; 3],
    (target, placement): (Option<RangeKind>, RangePlacement),
) -> Option<TypedArange> {
    let bits = [
        payload(source, bounds[0])?,
        payload(source, bounds[1])?,
        payload(source, bounds[2])?,
    ];
    let unsigned = matches!(
        source,
        RangeKind::U8 | RangeKind::U16 | RangeKind::U32 | RangeKind::U64 | RangeKind::U128
    );
    if unsigned && bounds.iter().any(|value| *value < 0.0) {
        return None;
    }

    TypedArange::try_new(source, bits, (target, placement)).ok()
}

pub(super) fn raw(source: RangeKind, bounds: [u128; 3], target: Option<RangeKind>) -> TypedArange {
    TypedArange::try_new(source, bounds, (target, RangePlacement::Unplaced)).unwrap()
}

pub(super) fn scenario(request: TypedArange) -> ArangeScenario {
    ArangeScenario::new(request).unwrap()
}

/// The oracle outcome and the library's agree on one request.
#[track_caller]
fn assert_agrees(registry: &CandidateRegistry, request: TypedArange) {
    let scenario = scenario(request);
    let outcome = invoke(registry, &request);

    assert!(
        scenario.judge(&outcome),
        "{}: expected {:?}, library {outcome:?}",
        scenario.name(),
        scenario.expected
    );
}

/// Triples of small integers, halves and non-dyadic steps, with wrong directions, zero steps
/// and single-element ranges.
const TRIPLES: [[f64; 3]; 14] = [
    [0.0, 5.0, 1.0],
    [1.0, 6.0, 2.0],
    [5.0, 0.0, -1.0],
    [-3.0, 4.0, 2.0],
    [0.0, 4.0, 0.0],
    [4.0, 0.0, 1.0],
    [0.0, 2.0, 0.5],
    [0.5, 3.5, 1.0],
    [0.0, 3.0, 0.7],
    [10.0, -10.0, -3.0],
    [7.0, 7.0, 1.0],
    [0.0, 1.0, 3.0],
    [-0.0, 3.0, 1.0],
    [2.0, 200.0, 17.0],
];

#[test]
fn construction_typed_oracle_agrees_with_the_library_on_every_source_target_pair() {
    let registry = CandidateRegistry::seed().unwrap();
    let targets = std::iter::once(None).chain(RangeKind::ALL.map(Some));
    let mut judged = 0;
    let mut errors = 0;

    for target in targets {
        for source in RangeKind::ALL {
            for bounds in TRIPLES {
                let Some(typed) = request(source, bounds, (target, RangePlacement::Unplaced))
                else {
                    continue;
                };
                assert_agrees(&registry, typed);
                judged += 1;
                errors += usize::from(scenario(typed).expected_error().is_some());
            }
        }
    }

    assert!(judged > 2_000, "{judged}");
    assert!(errors > 300, "{errors}");
}

#[test]
fn construction_typed_oracle_agrees_with_the_library_at_the_representable_limits() {
    let registry = CandidateRegistry::seed().unwrap();
    let signed = |value: i128| value as u128;
    let max = |bits: u32| (1i128 << (bits - 1)) - 1;
    let min = |bits: u32| -(1i128 << (bits - 1));
    let mut cases = Vec::new();

    for (source, bits) in [
        (RangeKind::I8, 8),
        (RangeKind::I16, 16),
        (RangeKind::I32, 32),
        (RangeKind::I64, 64),
    ] {
        cases.push((source, [signed(min(bits)), signed(min(bits) + 3), 1]));
        cases.push((source, [signed(max(bits) - 2), signed(max(bits)), 1]));
        cases.push((
            source,
            [signed(min(bits)), signed(max(bits)), signed(max(bits))],
        ));
        cases.push((
            source,
            [signed(max(bits)), signed(min(bits)), signed(-max(bits))],
        ));
    }
    cases.extend([
        (
            RangeKind::I128,
            [signed(i128::MIN), signed(i128::MIN + 3), 1],
        ),
        (
            RangeKind::I128,
            [signed(i128::MAX - 2), signed(i128::MAX), 1],
        ),
        (
            RangeKind::I128,
            [signed(i128::MIN), signed(i128::MAX), i128::MAX as u128],
        ),
        (
            RangeKind::I128,
            [signed(i128::MAX), signed(i128::MIN), signed(-i128::MAX)],
        ),
        (RangeKind::U128, [u128::MAX - 3, u128::MAX, 1]),
        (RangeKind::U128, [0, u128::MAX, u128::MAX]),
        (
            RangeKind::U128,
            [i128::MAX as u128 - 1, i128::MAX as u128 + 2, 1],
        ),
        (RangeKind::U64, [u64::MAX as u128 - 2, u64::MAX as u128, 1]),
        (RangeKind::U8, [253, 255, 1]),
        (RangeKind::U16, [65533, 65535, 1]),
        (RangeKind::U32, [u32::MAX as u128 - 2, u32::MAX as u128, 1]),
    ]);
    // A 128-bit integer far beyond F16 reaches infinity, and BF16's range holds i128::MAX.
    cases.push((RangeKind::I64, [0, 70_000, 33_000]));
    cases.push((RangeKind::U128, [u128::MAX - 2, u128::MAX, 1]));

    let mut judged = 0;
    for (source, bounds) in cases {
        for target in std::iter::once(None).chain(RangeKind::ALL.map(Some)) {
            assert_agrees(&registry, raw(source, bounds, target));
            judged += 1;
        }
    }
    assert!(judged > 400, "{judged}");
}

#[test]
fn construction_typed_oracle_agrees_with_the_library_on_extreme_real_ranges() {
    let registry = CandidateRegistry::seed().unwrap();
    let f64s = |bounds: [f64; 3]| bounds.map(|value| u128::from(value.to_bits()));
    let f32s = |bounds: [f32; 3]| bounds.map(|value| u128::from(value.to_bits()));
    let two_pow_127 = 2f64.powi(127);
    let mut cases = vec![
        // The span overflows F64, the step product overflows, the quotient underflows.
        (RangeKind::F64, f64s([-1.7e308, 1.7e308, 1e308])),
        (RangeKind::F64, f64s([0.0, 1e308, 4e307])),
        (RangeKind::F64, f64s([0.0, 5e-324, 1e300])),
        (RangeKind::F64, f64s([1e308, -1e308, -9e307])),
        (RangeKind::F64, f64s([0.0, 1e19, 1.0])),
        (
            RangeKind::F64,
            f64s([-two_pow_127, two_pow_127, two_pow_127]),
        ),
        (RangeKind::F64, f64s([-0.0, 0.0, 1.0])),
        (RangeKind::F64, f64s([0.0, 0.25, 0.5])),
        (RangeKind::F64, f64s([f64::NAN, 4.0, 1.0])),
        (RangeKind::F64, f64s([0.0, f64::INFINITY, 1.0])),
        (RangeKind::F64, f64s([0.0, 4.0, f64::NEG_INFINITY])),
        (RangeKind::F32, f32s([-3.0e38, 3.0e38, 1.5e38])),
        (RangeKind::F32, f32s([16_777_216.0, 16_777_220.0, 1.0])),
        (RangeKind::F32, f32s([0.0, 3.0, 0.1])),
        (RangeKind::F32, f32s([f32::NAN, 4.0, 1.0])),
    ];
    // Two integers beyond 2^24 into F32 and 2^53 into F64 round to the same neighbors.
    cases.push((
        RangeKind::I64,
        [9_007_199_254_740_992, 9_007_199_254_740_996, 1],
    ));
    cases.push((RangeKind::F16, [0, 0x7bff, 0x7bff]));
    cases.push((RangeKind::F16, [0, 0x7c00, 0x3c00]));
    cases.push((RangeKind::Bf16, [0x8000, 0x4000, 0x3f00]));

    let mut judged = 0;
    for (source, bounds) in cases {
        for target in std::iter::once(None).chain(RangeKind::ALL.map(Some)) {
            let typed = raw(source, bounds, target);
            if ArangeScenario::new(typed).is_ok() {
                assert_agrees(&registry, typed);
                judged += 1;
            }
        }
    }
    assert!(judged > 200, "{judged}");
}

#[test]
fn construction_typed_oracle_prescribes_the_documented_policy() {
    let value = |scenario: &ArangeScenario| match scenario.expected {
        Expected::Values { count, .. } => Ok(count),
        Expected::Error(kind) => Err(kind),
    };
    let new = |source, bounds, target| value(&scenario(raw(source, bounds, target)));
    let f64_bounds = |start: f64, end: f64, step: f64| {
        [start, end, step].map(|number| u128::from(number.to_bits()))
    };

    // A zero step, nonfinite bounds and a count past 64 bits are `Shape`.
    assert_eq!(new(RangeKind::I32, [0, 4, 0], None), Err(ErrorKind::Shape));
    assert_eq!(
        new(RangeKind::F64, f64_bounds(0.0, f64::INFINITY, 1.0), None),
        Err(ErrorKind::Shape)
    );
    assert_eq!(
        new(RangeKind::U128, [0, u128::MAX, 1], None),
        Err(ErrorKind::Shape)
    );
    // Wrong direction is an empty tensor, even where its values would be refused.
    assert_eq!(new(RangeKind::I32, [4, 0, 1], None), Ok(0));
    assert_eq!(
        new(
            RangeKind::F64,
            f64_bounds(-3.5, -9.5, 1.0),
            Some(RangeKind::U8)
        ),
        Ok(0)
    );
    // Real-to-integer needs integral start, step and last; a negative start has no unsigned output.
    assert_eq!(
        new(
            RangeKind::F64,
            f64_bounds(0.5, 3.5, 1.0),
            Some(RangeKind::I64)
        ),
        Err(ErrorKind::Shape)
    );
    assert_eq!(
        new(
            RangeKind::F64,
            f64_bounds(0.0, 3.0, 0.5),
            Some(RangeKind::I64)
        ),
        Err(ErrorKind::Shape)
    );
    // One integral element still needs an integral step.
    assert_eq!(
        new(
            RangeKind::F64,
            f64_bounds(0.0, 0.25, 0.5),
            Some(RangeKind::I64)
        ),
        Err(ErrorKind::Shape)
    );
    assert_eq!(new(RangeKind::F64, f64_bounds(0.0, 0.25, 0.5), None), Ok(1));
    assert_eq!(
        new(
            RangeKind::F64,
            f64_bounds(0.0, 3.0, 1.0),
            Some(RangeKind::I64)
        ),
        Ok(3)
    );
    assert_eq!(
        new(RangeKind::I8, [(-2i128) as u128, 2, 1], Some(RangeKind::U8)),
        Err(ErrorKind::Shape)
    );
}

#[test]
fn construction_typed_oracle_orders_value_errors_before_placement() {
    let foreign = |bounds, placement| {
        scenario(TypedArange::try_new(RangeKind::I32, bounds, (None, placement)).unwrap())
    };

    assert_eq!(
        foreign([0, 4, 1], RangePlacement::UnregisteredDevice).expected_error(),
        Some(ErrorKind::Device)
    );
    assert_eq!(
        foreign([4, 0, 1], RangePlacement::UnregisteredDevice).expected_error(),
        Some(ErrorKind::Device)
    );
    assert_eq!(
        foreign([0, 4, 0], RangePlacement::UnregisteredDevice).expected_error(),
        Some(ErrorKind::Shape)
    );
    for placement in [RangePlacement::Unplaced, RangePlacement::RegisteredCpu] {
        assert_eq!(foreign([0, 4, 1], placement).expected_error(), None);
    }
}

#[test]
fn construction_typed_oracle_does_not_judge_counts_it_cannot_materialize() {
    let huge = TypedArange::try_new(
        RangeKind::U64,
        [0, u128::from(MAXIMUM_COUNT) + 1, 1],
        (None, RangePlacement::Unplaced),
    )
    .unwrap();
    let refused = ArangeScenario::new(huge).unwrap_err();
    assert_eq!(refused.kind(), ValidationErrorKind::Setup);
    // The limit itself is judged, and a 64-bit layout count is not.
    let edge = TypedArange::try_new(
        RangeKind::U64,
        [0, u128::from(MAXIMUM_COUNT), 1],
        (Some(RangeKind::U32), RangePlacement::Unplaced),
    )
    .unwrap();
    assert!(matches!(
        ArangeScenario::new(edge).unwrap().expected,
        Expected::Values { count, .. } if count as u64 == MAXIMUM_COUNT
    ));
    let layout = raw(RangeKind::U64, [0, u128::from(u64::MAX), 1], None);
    assert!(ArangeScenario::new(layout).is_err());
}

#[test]
fn construction_typed_scenario_names_carry_the_request_and_outcome_uniquely() {
    let registry = CandidateRegistry::seed().unwrap();
    let mut names = HashSet::new();
    let mut total = 0;

    for target in std::iter::once(None).chain(RangeKind::ALL.map(Some)) {
        for source in RangeKind::ALL {
            for bounds in TRIPLES {
                for placement in [RangePlacement::Unplaced, RangePlacement::UnregisteredDevice] {
                    let Some(typed) = request(source, bounds, (target, placement)) else {
                        continue;
                    };
                    let scenario = scenario(typed);
                    let name = scenario.name();
                    assert!(name.starts_with(SCENARIO_PREFIX), "{name}");
                    names.insert(name);
                    total += 1;
                }
            }
        }
    }
    drop(registry);

    assert_eq!(names.len(), total);
    let typed = raw(
        RangeKind::I8,
        [(-2i128) as u128, 2, 1],
        Some(RangeKind::F32),
    );
    assert_eq!(
        scenario(typed).name(),
        "arange_typed_i8_f32_unplaced_fffffffffffffffffffffffffffffffe_2_1_count4"
    );
    let foreign = TypedArange::try_new(
        RangeKind::U16,
        [0, 3, 0],
        (None, RangePlacement::UnregisteredDevice),
    )
    .unwrap();
    assert_eq!(
        scenario(foreign).name(),
        "arange_typed_u16_native_foreign_0_3_0_errorshape"
    );
}
