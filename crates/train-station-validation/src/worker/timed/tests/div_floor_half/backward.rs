//! Native completed backward publication of the half `div_floor` rows.
//!
//! The candidate serves every half row, same-half and mixed. The independent
//! expectation is a published output of the promoted dtype and broadcast shape (equal to the
//! census and its oracle), a present positive zero of each requested floating operand's own dtype
//! and shape, an undefined unrequested slot, and the retirement of every backing, including the
//! prepared leaf slot, after the final handle drops.

use std::{mem::size_of, ptr};

use super::{broadcast_shape, promoted_of};
use crate::benchmark::{div_floor_half_literal_requests, half_div_floor_output_matches};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    PART_TIMED_OBSERVATION, RunDescriptor,
};
use crate::worker::native::{ShapePair, owned_literal_inputs, owned_ones_of};
use crate::worker::observation::{ObservedOwners, ObservedTensor, TimedObservation};
use crate::worker::{
    CaseRequest, LITERAL_BINARY_TIMING_LIMITS, RecipeId, WorkerOutcome, probe_native_timed,
};
use crate::{Fixture, ValidationErrorKind};

const BACKWARD_ROWS: usize = 1232;

fn backward_requests() -> Vec<CaseRequest> {
    div_floor_half_literal_requests(1, 0)
        .into_iter()
        .filter(|request| {
            request
                .timing()
                .is_some_and(|ticket| ticket.tracking() != 0)
        })
        .collect()
}

fn descriptor(inputs: &crate::worker::native::OwnedInputs) -> CaseDescriptor {
    CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: RecipeId::DivFloor.as_u32(),
        input_count: 2,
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

/// The independent expectation; the output's bytes are checked by [`verified`] against the census.
fn expected(fixture: &Fixture, (tracking, alias): (u8, bool), completed: bool) -> TimedObservation {
    let result = FixtureDtype::named(promoted_of(fixture)).unwrap();
    let mut tensors = vec![Some(ObservedTensor {
        dtype: result.code,
        shape: broadcast_shape(fixture),
        bytes: Vec::new(),
    })];

    for (slot, description) in fixture.tensors().iter().enumerate() {
        let dtype = FixtureDtype::named(fixture.bases()[slot].dtype()).unwrap();
        tensors.push((tracking & (1 << slot) != 0).then(|| ObservedTensor {
            dtype: dtype.code,
            shape: description.shape().to_vec(),
            bytes: vec![0; description.shape().iter().product::<usize>() * dtype.width],
        }));
    }

    let leaf = u32::from(tracking);
    let published = 1 | (leaf << 1);

    let owners = if completed {
        ObservedOwners {
            leaf_before: 0,
            live_before: published,
            after_result: if alias { published } else { 0 },
            after_alias: 0,
            leaf_after: 0,
            after_leaf: None,
        }
    } else {
        ObservedOwners {
            leaf_before: leaf,
            live_before: published,
            after_result: if alias { published } else { leaf << 1 },
            after_alias: leaf << 1,
            leaf_after: leaf,
            after_leaf: None,
        }
    };

    TimedObservation {
        retained_alias: alias,
        owners,
        tensors,
    }
}

/// The observed output bytes when everything but those bytes equals the expectation and the
/// output bytes have the expected width.
fn verified(observed: &TimedObservation, expected: &TimedObservation) -> Option<Vec<u8>> {
    let (Some(Some(seen)), Some(Some(wanted))) =
        (observed.tensors.first(), expected.tensors.first())
    else {
        return None;
    };

    let width = FixtureDtype::coded(wanted.dtype)?.width;
    let exact = observed.tensors.len() == expected.tensors.len()
        && observed.tensors[1..] == expected.tensors[1..]
        && observed.owners == expected.owners
        && observed.retained_alias == expected.retained_alias
        && seen.dtype == wanted.dtype
        && seen.shape == wanted.shape
        && seen.bytes.len() == wanted.shape.iter().product::<usize>() * width;

    exact.then(|| seen.bytes.clone())
}

/// The output plus every requested operand's bytes at its own dtype, from the fixture alone.
fn expected_completed_bytes(fixture: &Fixture, tracking: u8) -> u64 {
    let width = |dtype: &str| FixtureDtype::named(dtype).unwrap().width as u64;
    let output =
        broadcast_shape(fixture).iter().product::<usize>() as u64 * width(promoted_of(fixture));

    let gradients: u64 = fixture
        .tensors()
        .iter()
        .enumerate()
        .filter(|(slot, _)| tracking & (1 << slot) != 0)
        .map(|(slot, tensor)| {
            tensor.shape().iter().product::<usize>() as u64 * width(fixture.bases()[slot].dtype())
        })
        .sum();

    output + gradients
}

#[test]
fn half_div_floor_backward_rows_admit_with_the_completed_clock_selector() {
    let requests = backward_requests();
    assert_eq!(requests.len(), BACKWARD_ROWS);

    let mut names = std::collections::BTreeSet::new();
    for request in &requests {
        assert!(names.insert(request.case_id().to_owned()));
        let ticket = request.timing().unwrap();
        let fixture = super::literal_binary_fixture(request, ticket)
            .unwrap()
            .unwrap();

        assert_eq!(fixture.encode().unwrap(), request.fixture());
        assert!(super::super::super::equality::completes_half_floor(
            request, &fixture
        ));
        assert!(!super::super::super::equality::completes_mixed_floor(
            request, &fixture
        ));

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
fn half_div_floor_completed_floor_publication_matches_the_independent_expectation() {
    let contexts = [1u32, 4].map(|workers| {
        (
            workers,
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap(),
        )
    });

    let mut checked = 0;
    for request in backward_requests() {
        let ticket = request.timing().unwrap();
        let fixture =
            Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();

        let owned = owned_literal_inputs(&fixture, ticket.tracking()).unwrap();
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

        let mut output = None;
        let tracking = ticket.tracking();
        for round in 0..3 {
            for alias in [false, true] {
                // The generic public-backward mode keeps the last gradient owner on the prepared
                // leaf; the completed mode retires it. Only the completed mode may time a row.
                if round == 1 {
                    let generic = observe(&case, RunDescriptor::timed_observation(alias));
                    let wanted = expected(&fixture, (tracking, alias), false);
                    assert!(
                        verified(&generic, &wanted).is_some(),
                        "{}",
                        request.case_id()
                    );
                    assert!(!generic.owners.all_retired(), "{}", request.case_id());
                    continue;
                }

                let observed = observe(&case, RunDescriptor::mixed_floor_observation(alias));
                let wanted = expected(&fixture, (tracking, alias), true);
                let bytes = verified(&observed, &wanted)
                    .unwrap_or_else(|| panic!("{} {observed:?}", request.case_id()));
                assert!(observed.owners.all_retired(), "{}", request.case_id());
                assert_eq!(output.get_or_insert_with(|| bytes.clone()), &bytes);
                checked += 1;
            }
        }

        assert!(
            half_div_floor_output_matches(&request, &output.unwrap()).unwrap(),
            "{}",
            request.case_id()
        );
        assert_eq!(owned._bytes, original, "{}", request.case_id());
    }

    assert_eq!(checked, 4 * BACKWARD_ROWS);
}

#[test]
fn half_div_floor_publication_checker_rejects_slot_width_owner_and_arity_faults() {
    let request = backward_requests()
        .into_iter()
        .find(|request| {
            request.timing().unwrap().tracking() == 3
                && request.case_id().contains("f16-f32")
                && request.case_id().contains("-n17")
        })
        .unwrap();

    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let wanted = expected(&fixture, (3, false), true);
    let mut correct = wanted.clone();
    correct.tensors[0].as_mut().unwrap().bytes = vec![0; 68];
    assert!(verified(&correct, &wanted).is_some());

    let half = FixtureDtype::named("f16").unwrap().code;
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

    let mut nonzero = correct.clone();
    nonzero.tensors[1].as_mut().unwrap().bytes[1] = 0x3c;
    faults.push(nonzero);

    let mut result_dtype = correct.clone();
    result_dtype.tensors[0].as_mut().unwrap().dtype = half;
    faults.push(result_dtype);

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
        assert!(verified(fault, &wanted).is_none(), "{fault:?}");
    }

    // An unrequested slot may not be published.
    let single = expected(&fixture, (1, false), true);
    let mut extra = single.clone();
    extra.tensors[0].as_mut().unwrap().bytes = vec![0; 68];
    assert!(verified(&extra, &single).is_some());
    extra.tensors[2] = wanted.tensors[2].clone();
    assert!(verified(&extra, &single).is_none());
}

#[test]
fn half_div_floor_completed_floor_refuses_malformed_modes_and_recovers() {
    let pair = ShapePair {
        left: (1, [4, 1, 1]),
        right: (1, [4, 1, 1]),
    };
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();

    // A same-width F32 pair is not a half or integer/floating pair, so the completed floor mode
    // still refuses it, with one or two tracked leaves, and the generic mode still works.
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
fn half_div_floor_native_backward_clock_reports_exact_exported_bytes_and_refuses_faults() {
    let registry = super::CandidateRegistry::seed().unwrap();
    let mut checked = 0;
    for request in backward_requests() {
        let ticket = request.timing().unwrap();
        let fixture =
            Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
        let expected = expected_completed_bytes(&fixture, ticket.tracking());

        let WorkerOutcome::Timed { facts, .. } = probe_native_timed(&request).unwrap() else {
            panic!("{} native clock", request.case_id());
        };

        assert_eq!(facts.output_bytes(), expected, "{}", request.case_id());
        assert!(facts.fence_observed(), "{}", request.case_id());
        checked += 1;

        if checked % 41 != 0 {
            continue;
        }

        // The candidate serves every half row; malformed tickets have no native clock.
        assert!(
            super::super::super::execute(&registry, &request).is_ok(),
            "{} candidate",
            request.case_id()
        );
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
            crate::worker::TimingMutant::SkipWork,
            crate::worker::TimingMutant::OmitFence,
            crate::worker::TimingMutant::ReuseReady,
        ] {
            let faulty = request.clone().with_timing(ticket.with_mutant(mutant));
            assert!(
                probe_native_timed(&faulty).is_err(),
                "{}",
                request.case_id()
            );
        }
    }

    assert_eq!(checked, BACKWARD_ROWS);
}
