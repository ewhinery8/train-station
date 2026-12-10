//! Native completed backward publication of the half `remainder` rows.
//!
//! The completed floor mode and its observation take recipe 120 beside recipe 121 when an operand
//! is a half, and leaf-gradient publication follows the completed mode. The independent
//! expectation is the census (result dtype, output and gradient bytes, output hash) and the
//! seeded VJP of the same prepared leaves with a ones cotangent of the result dtype: each requested
//! slot is published at its operand's dtype and shape with the VJP's bytes, an unrequested slot is
//! undefined, and every backing, including the prepared leaf slot, retires after the final handle
//! drops. The candidate refuses the half-result rows; nothing here samples it.

use std::{mem::size_of, ptr};

use crate::benchmark::{
    HalfRemainderFacts, floor_remainder_half_facts, floor_remainder_half_literal_requests,
};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    NativeResult, PART_METADATA, PART_TIMED_OBSERVATION, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{
    OwnedInputs, ShapePair, owned_half_inputs, owned_literal_inputs, owned_ones_of,
};
use crate::worker::observation::{ObservedOwners, TimedObservation};
use crate::worker::{
    CaseRequest, LITERAL_BINARY_TIMING_LIMITS, RecipeId, TimingMutant, WorkerOutcome,
    probe_native_timed,
};
use crate::{Fixture, ValidationErrorKind};

const BACKWARD_ROWS: usize = 1232;

fn backward_requests() -> Vec<CaseRequest> {
    floor_remainder_half_literal_requests(1, 0)
        .into_iter()
        .filter(|request| {
            request
                .timing()
                .is_some_and(|ticket| ticket.tracking() != 0)
        })
        .collect()
}

fn descriptor(inputs: &OwnedInputs) -> CaseDescriptor {
    CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: RecipeId::Remainder.as_u32(),
        input_count: inputs.descriptors.len() as u32,
        inputs: inputs.descriptors.as_ptr(),
        attributes: ptr::null(),
        attributes_bytes: 0,
    }
}

fn observe(case: &NativeCase, descriptor: RunDescriptor) -> TimedObservation {
    let result = case.run(&descriptor).unwrap();
    let bytes = result
        .export(ExportQuery {
            ordinal: 0,
            part: PART_TIMED_OBSERVATION,
        })
        .unwrap();
    drop(result);

    TimedObservation::decode(&bytes).unwrap()
}

/// A ones cotangent with the result's dtype and shape, which is what the native clock seeds.
fn ones_seed(result_dtype: &str, shape: &[usize]) -> OwnedInputs {
    assert!(shape.len() <= 3, "a census result has at most three axes");
    let mut dims = [1u32; 3];
    for (slot, &dimension) in dims.iter_mut().zip(shape) {
        *slot = dimension as u32;
    }
    let pair = ShapePair {
        left: (shape.len() as u8, dims),
        right: (shape.len() as u8, dims),
    };

    match result_dtype {
        "f16" => owned_half_inputs(&pair, (0, false), false),
        "bf16" => owned_half_inputs(&pair, (0, false), true),
        wide => owned_ones_of(&pair, (false, 0, false), wide == "f64"),
    }
    .unwrap()
}

/// The dtype code and values of exported gradient `ordinal`; `None` when the slot is undefined.
fn export_gradient(result: &NativeResult, ordinal: u32) -> Option<Vec<u8>> {
    let metadata = result
        .export(ExportQuery {
            ordinal,
            part: PART_METADATA,
        })
        .unwrap();
    if metadata == [0; 8] {
        return None;
    }

    Some(
        result
            .export(ExportQuery {
                ordinal,
                part: PART_VALUES,
            })
            .unwrap(),
    )
}

/// The seeded VJP gradient values of every requested slot.
fn vjp_gradients(
    case: &NativeCase,
    (fixture, facts): (&Fixture, &HalfRemainderFacts),
    tracking: u8,
) -> Vec<Option<Vec<u8>>> {
    let seed = ones_seed(facts.result_dtype(), &broadcast_shape(fixture));
    let result = case
        .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
        .unwrap();

    (0..2)
        .map(|slot| {
            if tracking & (1 << slot) == 0 {
                assert!(export_gradient(&result, slot as u32 + 1).is_none());
                return None;
            }
            Some(export_gradient(&result, slot as u32 + 1).expect("a requested slot is defined"))
        })
        .collect()
}

/// The broadcast result shape of a fixture's two operands.
fn broadcast_shape(fixture: &Fixture) -> Vec<usize> {
    let shapes = [fixture.tensors()[0].shape(), fixture.tensors()[1].shape()];
    let rank = shapes[0].len().max(shapes[1].len());

    (0..rank)
        .map(|axis| {
            shapes
                .iter()
                .map(|shape| {
                    let missing = rank - shape.len();
                    if axis < missing {
                        1
                    } else {
                        shape[axis - missing]
                    }
                })
                .max()
                .unwrap()
        })
        .collect()
}

/// Whether the completed observation is exactly the expectation: the census result dtype and
/// width, the VJP gradient of each requested slot at its operand's dtype and shape, an undefined
/// unrequested slot and full retirement. Returns the output bytes when it is.
fn verified(
    observed: &TimedObservation,
    (fixture, facts): (&Fixture, &HalfRemainderFacts),
    (tracking, alias, gradients): (u8, bool, &[Option<Vec<u8>>]),
) -> Option<Vec<u8>> {
    let published = 1 | (u32::from(tracking) << 1);
    let owners = ObservedOwners {
        leaf_before: 0,
        live_before: published,
        after_result: if alias { published } else { 0 },
        after_alias: 0,
        leaf_after: 0,
        after_leaf: None,
    };

    let result = FixtureDtype::named(facts.result_dtype())?;
    let output = observed.tensors.first()?.as_ref()?;

    let exact = observed.tensors.len() == 3
        && observed.owners == owners
        && observed.retained_alias == alias
        && output.dtype == result.code
        && output.shape == broadcast_shape(fixture)
        && output.bytes.len() as u64 == facts.output_bytes()
        && fixture
            .tensors()
            .iter()
            .zip(fixture.bases())
            .zip(gradients)
            .zip(&observed.tensors[1..])
            .all(
                |(((tensor, base), gradient), seen)| match (gradient, seen) {
                    (None, None) => true,
                    (Some(bytes), Some(seen)) => {
                        seen.dtype == FixtureDtype::named(base.dtype()).unwrap().code
                            && seen.shape == tensor.shape()
                            && &seen.bytes == bytes
                    }
                    _ => false,
                },
            );

    exact.then(|| output.bytes.clone())
}

#[test]
fn half_remainder_backward_rows_admit_with_the_completed_clock_selector() {
    let requests = backward_requests();
    assert_eq!(requests.len(), BACKWARD_ROWS);

    let mut names = std::collections::BTreeSet::new();

    for request in &requests {
        assert!(names.insert(request.case_id().to_owned()));
        let ticket = request.timing().unwrap();
        let fixture = super::super::super::literal_binary_fixture(request, ticket)
            .unwrap()
            .unwrap();
        assert_eq!(fixture.encode().unwrap(), request.fixture());
        assert!(super::super::super::equality::completes_half_floor(
            request, &fixture
        ));
        assert!(!super::super::super::equality::completes_mixed_floor(
            request, &fixture
        ));
        assert!(!super::super::super::equality::completes_div_trunc(request));

        for slot in 0..2 {
            let floating = matches!(
                fixture.bases()[slot].dtype(),
                "f16" | "bf16" | "f32" | "f64"
            );
            assert!(floating || !ticket.tracks(slot), "{}", request.case_id());
        }
    }
}

#[test]
fn half_remainder_completed_publication_matches_the_census_and_the_seeded_vjp() {
    let requests = backward_requests();
    let facts = floor_remainder_half_facts(&requests).unwrap();

    let contexts = [1u32, 4].map(|workers| {
        (
            workers,
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap(),
        )
    });

    let mut checked = 0;
    for (request, facts) in requests.iter().zip(&facts) {
        let ticket = request.timing().unwrap();
        let tracking = ticket.tracking();

        let fixture =
            Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
        let owned = owned_literal_inputs(&fixture, tracking).unwrap();
        let original = owned._bytes.clone();
        let context = &contexts
            .iter()
            .find(|(workers, _)| *workers == ticket.workers())
            .unwrap()
            .1;

        let case = context.prepare(&descriptor(&owned)).unwrap();
        // Before leaf preparation there is no published backward to complete.
        assert!(case.run(&RunDescriptor::mixed_floor_completed()).is_err());
        drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
        // The generic observation keeps recipe 120's functional gradients, so it has no leaf
        // publication to observe and declines.

        assert!(
            case.run(&RunDescriptor::timed_observation(false)).is_err(),
            "{}",
            request.case_id()
        );

        let gradients = vjp_gradients(&case, (&fixture, facts), tracking);
        let mut output = None;

        for _ in 0..2 {
            for alias in [false, true] {
                let observed = observe(&case, RunDescriptor::mixed_floor_observation(alias));
                let bytes = verified(&observed, (&fixture, facts), (tracking, alias, &gradients))
                    .unwrap_or_else(|| panic!("{} {observed:?}", request.case_id()));
                assert!(observed.owners.all_retired(), "{}", request.case_id());
                assert_eq!(output.get_or_insert_with(|| bytes.clone()), &bytes);
                checked += 1;
            }
        }

        assert!(
            facts.output_matches(&output.unwrap()),
            "{}",
            request.case_id()
        );
        assert_eq!(owned._bytes, original, "{}", request.case_id());
    }

    assert_eq!(checked, 4 * BACKWARD_ROWS);
}

#[test]
fn half_remainder_publication_checker_rejects_slot_width_owner_and_arity_faults() {
    let request = backward_requests()
        .into_iter()
        .find(|request| {
            request.timing().unwrap().tracking() == 3
                && request.case_id().contains("f16-f32")
                && request.case_id().contains("-n17")
        })
        .unwrap();

    let facts = floor_remainder_half_facts(std::slice::from_ref(&request))
        .unwrap()
        .remove(0);

    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let owned = owned_literal_inputs(&fixture, 3).unwrap();
    let case = context.prepare(&descriptor(&owned)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    let gradients = vjp_gradients(&case, (&fixture, &facts), 3);
    let correct = observe(&case, RunDescriptor::mixed_floor_observation(false));

    let check = |observed: &TimedObservation| {
        verified(observed, (&fixture, &facts), (3, false, &gradients))
    };

    assert!(check(&correct).is_some());

    let brain = FixtureDtype::named("bf16").unwrap().code;

    let mut faults = Vec::new();
    for slot in [0, 1, 2] {
        let mut absent = correct.clone();
        absent.tensors[slot] = None;
        faults.push(absent);
    }

    let mut swapped = correct.clone();
    swapped.tensors.swap(1, 2);
    faults.push(swapped);
    let mut narrow = correct.clone();
    narrow.tensors[2].as_mut().unwrap().dtype = brain;
    faults.push(narrow);
    let mut widened = correct.clone();
    widened.tensors[1].as_mut().unwrap().bytes.extend([0; 2]);
    faults.push(widened);
    let mut wrong_value = correct.clone();
    wrong_value.tensors[1].as_mut().unwrap().bytes[0] ^= 1;
    faults.push(wrong_value);
    let mut short_output = correct.clone();
    short_output.tensors[0].as_mut().unwrap().bytes.pop();
    faults.push(short_output);
    let mut arity = correct.clone();
    arity.tensors.pop();
    faults.push(arity);

    for owners in [
        ObservedOwners {
            leaf_after: 3,
            ..correct.owners
        },
        ObservedOwners {
            after_alias: 4,
            ..correct.owners
        },
        ObservedOwners {
            leaf_before: 1,
            ..correct.owners
        },
    ] {
        let mut retained = correct.clone();
        retained.owners = owners;
        faults.push(retained);
    }

    let mut aliased = correct.clone();
    aliased.retained_alias = true;
    faults.push(aliased);

    for fault in &faults {
        assert!(check(fault).is_none(), "{fault:?}");
    }
}

#[test]
fn half_remainder_completed_mode_refuses_malformed_requests_and_recovers() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let pair = ShapePair {
        left: (1, [4, 1, 1]),
        right: (1, [4, 1, 1]),
    };
    // An F32 remainder pair has no half operand, so the completed mode declines it with one or
    // two tracked leaves while the generic mode keeps its functional clock.
    for tracking in [1, 2, 3] {
        let owned = owned_ones_of(&pair, (false, tracking, false), false).unwrap();
        let case = context.prepare(&descriptor(&owned)).unwrap();
        assert!(case.run(&RunDescriptor::mixed_floor_completed()).is_err());
        drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());

        let error = case
            .run(&RunDescriptor::mixed_floor_completed())
            .err()
            .unwrap();

        assert!(matches!(
            error.kind(),
            ValidationErrorKind::Setup | ValidationErrorKind::Process
        ));

        drop(case.run(&RunDescriptor::forward_backward_timed()).unwrap());
    }
    // No tracked leaf, then a half row that completes after the earlier refusals.

    let requests = backward_requests();
    let request = &requests[0];
    let ticket = request.timing().unwrap();
    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();

    let untracked = owned_literal_inputs(&fixture, 0).unwrap();
    let case = context.prepare(&descriptor(&untracked)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    assert!(case.run(&RunDescriptor::mixed_floor_completed()).is_err());

    let tracked = owned_literal_inputs(&fixture, ticket.tracking()).unwrap();
    let case = context.prepare(&descriptor(&tracked)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());

    assert!(
        case.run(&RunDescriptor::mixed_floor_completed())
            .and_then(|result| result.export(ExportQuery {
                ordinal: 1,
                part: crate::worker::ffi::PART_METADATA,
            }))
            .is_ok()
    );
}

#[test]
fn half_remainder_native_backward_clock_reports_exact_exported_bytes_and_refuses_faults() {
    let requests = backward_requests();
    let facts = floor_remainder_half_facts(&requests).unwrap();

    let mut checked = 0;
    for (request, facts) in requests.iter().zip(&facts) {
        let ticket = request.timing().unwrap();
        let fixture =
            Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();

        let WorkerOutcome::Timed { facts: timed, .. } = probe_native_timed(request).unwrap() else {
            panic!("{} native clock", request.case_id());
        };
        // The output at the result dtype plus each requested gradient at its operand's dtype.
        assert_eq!(
            timed.output_bytes(),
            facts.output_bytes() + facts.gradient_bytes(),
            "{}",
            request.case_id()
        );

        assert!(timed.fence_observed(), "{}", request.case_id());
        checked += 1;

        if checked % 41 != 0 {
            continue;
        }

        assert!(probe_native_timed(&request.clone().with_timing(ticket.with_tracking(0))).is_err());

        for slot in 0..2 {
            if !matches!(
                fixture.bases()[slot].dtype(),
                "f16" | "bf16" | "f32" | "f64"
            ) {
                for tracking in [1 << slot, 3] {
                    let bad = request.clone().with_timing(ticket.with_tracking(tracking));
                    assert!(probe_native_timed(&bad).is_err(), "{}", request.case_id());
                }
            }
        }

        for mutant in [
            TimingMutant::SkipWork,
            TimingMutant::OmitFence,
            TimingMutant::ReuseReady,
            TimingMutant::MaterializeInsideTimer,
        ] {
            let faulty = request.clone().with_timing(ticket.with_mutant(mutant));
            assert!(
                probe_native_timed(&faulty).is_err(),
                "{} {mutant:?}",
                request.case_id()
            );
        }
    }
    assert_eq!(checked, BACKWARD_ROWS);
}
