//! The diagnostic observes the real timed-publication path; the functional VJP is only a control.

use std::{mem::size_of, ptr};

use crate::correctness::floor_division_int::{Outcome, literal_expected};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    PART_METADATA, PART_TIMED_OBSERVATION, PART_VALUES, RunDescriptor,
};
use crate::worker::native::owned_literal_inputs;
use crate::worker::observation::{ObservedOwners, ObservedTensor, TimedObservation};
use crate::worker::{LITERAL_BINARY_TIMING_LIMITS, RecipeId};
use crate::{Fixture, ValidationErrorKind};

fn expected(fixture: &Fixture, (tracked, alias): (u8, bool)) -> TimedObservation {
    let Outcome::Value {
        dtype,
        shape,
        bytes,
        ..
    } = literal_expected(fixture)
    else {
        panic!("safe floor fixture")
    };
    let mut tensors = vec![Some(ObservedTensor {
        dtype: FixtureDtype::named(dtype).unwrap().code,
        shape,
        bytes,
    })];
    for (slot, description) in fixture.tensors().iter().enumerate() {
        let base = fixture
            .bases()
            .iter()
            .find(|base| base.id() == description.base_id())
            .unwrap();
        let dtype = FixtureDtype::named(base.dtype()).unwrap();
        tensors.push((tracked & (1 << slot) != 0).then(|| ObservedTensor {
            dtype: dtype.code,
            shape: description.shape().to_vec(),
            bytes: vec![0; description.shape().iter().product::<usize>() * dtype.width],
        }));
    }
    let leaf = u32::from(tracked);
    let published = 1 | (leaf << 1);
    TimedObservation {
        retained_alias: alias,
        owners: ObservedOwners {
            leaf_before: leaf,
            live_before: published,
            after_result: if alias { published } else { leaf << 1 },
            after_alias: leaf << 1,
            leaf_after: leaf,
            after_leaf: None,
        },
        tensors,
    }
}

fn observe(case: &NativeCase, alias: bool) -> TimedObservation {
    observe_with(case, RunDescriptor::timed_observation(alias))
}

fn observe_with(case: &NativeCase, descriptor: RunDescriptor) -> TimedObservation {
    let result = case.run(&descriptor).unwrap();
    let bytes = result
        .export(ExportQuery {
            ordinal: 0,
            part: PART_TIMED_OBSERVATION,
        })
        .unwrap();
    for part in [PART_METADATA, PART_VALUES] {
        assert!(result.export(ExportQuery { ordinal: 0, part }).is_err());
    }
    assert!(
        result
            .export(ExportQuery {
                ordinal: 1,
                part: PART_TIMED_OBSERVATION
            })
            .is_err()
    );
    drop(result);

    TimedObservation::decode(&bytes).unwrap()
}

fn completed_expected(fixture: &Fixture, tracked: u8, alias: bool) -> TimedObservation {
    let mut observation = expected(fixture, (tracked, alias));
    observation.owners = ObservedOwners {
        leaf_before: 0,
        live_before: 1 | (u32::from(tracked) << 1),
        after_result: if alias {
            1 | (u32::from(tracked) << 1)
        } else {
            0
        },
        after_alias: 0,
        leaf_after: 0,
        after_leaf: None,
    };
    observation
}

#[test]
#[allow(clippy::print_stdout)]
fn mixed_div_floor_completed_observes_all_values_publication_and_final_backing_retirement() {
    let mut checked = 0;
    for request in crate::benchmark::mixed_div_floor_backward_requests(2, 1) {
        let ticket = request.timing().unwrap();
        let fixture =
            Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
        let owned = owned_literal_inputs(&fixture, ticket.tracking()).unwrap();
        let original = owned._bytes.clone();
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(ticket.workers())).unwrap();
        let case = context.prepare(&descriptor(&owned)).unwrap();
        assert!(case.run(&RunDescriptor::mixed_floor_completed()).is_err());
        drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
        for _ in 0..2 {
            for alias in [false, true] {
                let observed = observe_with(&case, RunDescriptor::mixed_floor_observation(alias));
                assert_eq!(
                    observed,
                    completed_expected(&fixture, ticket.tracking(), alias),
                    "{}",
                    request.case_id()
                );
                assert!(observed.owners.all_retired());
                checked += 1;
            }
        }
        assert_eq!(owned._bytes, original);
        let crate::worker::WorkerOutcome::Timed { facts, .. } =
            crate::worker::probe_native_timed(&request).unwrap()
        else {
            panic!("completed clock")
        };
        let expected = completed_expected(&fixture, ticket.tracking(), false);
        let bytes: usize = expected
            .tensors
            .iter()
            .flatten()
            .map(|tensor| tensor.bytes.len())
            .sum();
        assert_eq!(facts.output_bytes(), bytes as u64);
        assert!(facts.fence_observed() && !facts.work_skipped());
    }
    assert_eq!(checked, 224);
    println!(
        "mixed_div_floor_completed\trows=56\tobservations={checked}\tworkers=1,4\trepeats=2\talias=0,1\tfinal_backing=0"
    );
}

#[test]
fn mixed_div_floor_completed_rejects_gradient_publication_and_owner_faults() {
    let request = crate::benchmark::mixed_div_floor_backward_requests(1, 0).remove(0);
    let ticket = request.timing().unwrap();
    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let owned = owned_literal_inputs(&fixture, ticket.tracking()).unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let case = context.prepare(&descriptor(&owned)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    let correct = observe_with(&case, RunDescriptor::mixed_floor_observation(true));
    assert_eq!(
        correct,
        completed_expected(&fixture, ticket.tracking(), true)
    );
    let slot = if ticket.tracking() == 1 { 1 } else { 2 };
    for fault in 0..10 {
        let mut wrong = correct.clone();
        match fault {
            0 => wrong.tensors[slot] = None,
            1 => wrong.tensors[slot].as_mut().unwrap().dtype = 4,
            2 => wrong.tensors[slot].as_mut().unwrap().shape.push(1),
            3 => wrong.tensors[slot].as_mut().unwrap().bytes[..4]
                .copy_from_slice(&(-0f32).to_le_bytes()),
            4 => wrong.tensors[slot].as_mut().unwrap().bytes[..4]
                .copy_from_slice(&1f32.to_le_bytes()),
            5 => wrong.owners.live_before = 0,
            6 => wrong.owners.after_result = 0,
            7 => wrong.owners.after_alias = 1 << slot,
            8 => wrong.owners.leaf_after = u32::from(ticket.tracking()),
            _ => wrong.tensors[3 - slot] = wrong.tensors[slot].clone(),
        }
        assert_ne!(wrong, correct, "fault {fault}");
    }
    // The legacy path is a real retained-leaf counterexample under the same prepared owner.
    let retained = observe(&case, false);
    assert!(!retained.owners.all_retired());
    assert_ne!(
        retained,
        completed_expected(&fixture, ticket.tracking(), false)
    );
    assert!(
        observe_with(&case, RunDescriptor::mixed_floor_observation(false))
            .owners
            .all_retired()
    );
}

#[test]
fn mixed_div_floor_completed_refuses_malformed_modes_and_recovers() {
    let request = crate::benchmark::mixed_div_floor_backward_requests(1, 0).remove(0);
    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let owned = owned_literal_inputs(&fixture, request.timing().unwrap().tracking()).unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let case = context.prepare(&descriptor(&owned)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    for original in [
        RunDescriptor::mixed_floor_completed(),
        RunDescriptor::mixed_floor_observation(false),
    ] {
        for fault in 0..4 {
            let mut malformed = original;
            match fault {
                0 => malformed.struct_size = 12,
                1 => malformed.seed_count = 2,
                2 => malformed.seeds = owned.descriptors.as_ptr(),
                _ => malformed.abi_version += 1,
            }
            assert!(
                case.run(&malformed).is_err(),
                "mode {} fault {fault}",
                original.mode
            );
        }
    }
    let mut wrong = descriptor(&owned);
    wrong.recipe_id = RecipeId::Add.as_u32();
    let unsupported = context.prepare(&wrong).unwrap();
    drop(unsupported.run(&RunDescriptor::prepare_tracked()).unwrap());
    assert!(
        unsupported
            .run(&RunDescriptor::mixed_floor_completed())
            .is_err()
    );
    assert!(
        unsupported
            .run(&RunDescriptor::mixed_floor_observation(false))
            .is_err()
    );
    drop(case.run(&RunDescriptor::mixed_floor_completed()).unwrap());
    assert!(
        observe_with(&case, RunDescriptor::mixed_floor_observation(false))
            .owners
            .all_retired()
    );
}

fn descriptor(owned: &crate::worker::native::OwnedInputs) -> CaseDescriptor {
    CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: RecipeId::DivFloor.as_u32(),
        input_count: 2,
        inputs: owned.descriptors.as_ptr(),
        attributes: ptr::null(),
        attributes_bytes: 0,
    }
}

#[test]
#[allow(clippy::print_stdout)]
fn mixed_div_floor_observation_timed_values_publication_and_retained_leaf_owner() {
    let mut checked = 0;
    for request in crate::benchmark::div_floor_integer_literal_requests(1, 0) {
        let name = request.case_id();
        let mixed = ["i32-f32", "f32-i32", "i64-f64", "f64-i64"]
            .iter()
            .any(|pair| name.contains(pair));
        let representative = ["-n9-", "-row-", "-left0-", "-right0-"]
            .iter()
            .any(|layout| name.contains(layout));

        if !mixed || !representative {
            continue;
        }
        let fixture =
            Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
        let tracked = if name.starts_with("div_floor-f") {
            1
        } else {
            2
        };
        let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(
            request.timing().unwrap().workers(),
        ))
        .unwrap();
        let owned = owned_literal_inputs(&fixture, tracked).unwrap();
        let original = owned._bytes.clone();
        let case = context.prepare(&descriptor(&owned)).unwrap();
        let refusal = case
            .run(&RunDescriptor::timed_observation(false))
            .err()
            .unwrap();
        assert_eq!(refusal.kind(), ValidationErrorKind::Setup);
        drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
        for _ in 0..2 {
            for alias in [false, true] {
                let observation = observe(&case, alias);
                assert_eq!(observation, expected(&fixture, (tracked, alias)), "{name}");
                assert!(
                    !observation.owners.all_retired(),
                    "prepared leaf still owns backing"
                );
                checked += 1;
            }
            let ordinary = case.run(&RunDescriptor::forward_backward_timed()).unwrap();
            assert!(
                ordinary
                    .export(ExportQuery {
                        ordinal: 0,
                        part: PART_VALUES
                    })
                    .is_err()
            );
            assert!(
                ordinary
                    .export(ExportQuery {
                        ordinal: 1,
                        part: PART_METADATA
                    })
                    .is_ok()
            );
            assert!(
                ordinary
                    .export(ExportQuery {
                        ordinal: 0,
                        part: PART_TIMED_OBSERVATION
                    })
                    .is_err()
            );
        }
        assert_eq!(owned._bytes, original, "{name} source preservation");
    }
    assert_eq!(checked, 128);
    println!(
        "mixed_div_floor_observation\tobservations={checked}\tworkers=1,4\trepeats=2\talias=0,1\tprepared-gradient-retained"
    );
}

#[test]
fn mixed_div_floor_observation_rejects_gradient_and_owner_false_certification() {
    let request = crate::benchmark::div_floor_integer_literal_requests(1, 0)
        .into_iter()
        .find(|row| row.case_id() == "div_floor-i32-f32-fw-n9-varied-serial")
        .unwrap();
    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let owned = owned_literal_inputs(&fixture, 2).unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let case = context.prepare(&descriptor(&owned)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    let observed = observe(&case, true);
    let expected = expected(&fixture, (2, true));
    assert_eq!(observed, expected);
    let mut faults = Vec::new();
    let mut absent = observed.clone();
    absent.tensors[2] = None;
    faults.push(absent);
    for fault in 0..4 {
        let mut wrong = observed.clone();
        let gradient = wrong.tensors[2].as_mut().unwrap();
        match fault {
            0 => gradient.dtype = 4,
            1 => gradient.shape = vec![1, 9],
            2 => gradient.bytes[..4].copy_from_slice(&(-0f32).to_le_bytes()),
            _ => gradient.bytes[..4].copy_from_slice(&1f32.to_le_bytes()),
        }
        faults.push(wrong);
    }
    for fault in 0..4 {
        let mut wrong = observed.clone();
        match fault {
            0 => wrong.owners.live_before = 0,
            1 => wrong.owners.after_result &= !1,
            2 => wrong.owners.after_alias = 0,
            _ => wrong.owners.leaf_after = 0,
        }
        faults.push(wrong);
    }
    for fault in faults {
        assert_ne!(fault, expected);
    }
}

#[test]
fn mixed_div_floor_observation_refuses_unsupported_recipe_and_recovers() {
    let request = crate::benchmark::div_floor_integer_literal_requests(1, 0)
        .into_iter()
        .find(|row| row.case_id() == "div_floor-i32-f32-fw-n9-varied-serial")
        .unwrap();
    let fixture = Fixture::decode_with(request.fixture(), LITERAL_BINARY_TIMING_LIMITS).unwrap();
    let owned = owned_literal_inputs(&fixture, 2).unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let mut wrong = descriptor(&owned);
    wrong.recipe_id = RecipeId::Add.as_u32();
    let case = context.prepare(&wrong).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    assert!(case.run(&RunDescriptor::timed_observation(false)).is_err());
    let case = context.prepare(&descriptor(&owned)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    for fault in 0..4 {
        let mut bad = RunDescriptor::timed_observation(false);
        match fault {
            0 => bad.struct_size = 12,
            1 => bad.seed_count = 2,
            2 => bad.seeds = owned.descriptors.as_ptr(),
            _ => bad.abi_version += 1,
        }
        assert!(case.run(&bad).is_err(), "malformed descriptor {fault}");
    }
    assert_eq!(observe(&case, false), expected(&fixture, (2, false)));
}
