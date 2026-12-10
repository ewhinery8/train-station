//! Recipe100's actual public publication and storage retirement, without latency admission.

use std::{mem::size_of, ptr};

use crate::correctness::half_quotient::{GradientScenario, gradient_scenarios};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    PART_METADATA, PART_TIMED_OBSERVATION, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{OwnedInputs, decode_shape, owned_literal_inputs};
use crate::worker::observation::{ObservedOwners, ObservedTensor, TimedObservation};
use crate::worker::{EncodedTensor, RecipeId};

fn descriptor(owned: &OwnedInputs) -> CaseDescriptor {
    CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: RecipeId::DivTrunc.as_u32(),
        input_count: owned.descriptors.len() as u32,
        inputs: owned.descriptors.as_ptr(),
        attributes: ptr::null(),
        attributes_bytes: 0,
    }
}

fn expected(row: &GradientScenario, tracked: u8, alias: bool) -> TimedObservation {
    let forward = row.native().unwrap();
    let mut tensors = vec![Some(ObservedTensor {
        dtype: FixtureDtype::named(row.dtype()).unwrap().code,
        shape: forward.shape().iter().map(|&dim| dim as usize).collect(),
        bytes: forward.bytes().to_vec(),
    })];
    let vjp = &row.vjps()[0];
    for (slot, cotangent) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
        tensors.push((tracked & (1 << slot) != 0).then(|| {
            let cotangent = cotangent.as_ref().unwrap();

            ObservedTensor {
                dtype: FixtureDtype::named(cotangent.dtype).unwrap().code,
                shape: cotangent
                    .expected
                    .shape()
                    .iter()
                    .map(|&dim| dim as usize)
                    .collect(),
                bytes: cotangent.expected.bytes().to_vec(),
            }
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
            after_leaf: Some(if alias { published } else { 0 }),
            after_alias: 0,
            leaf_after: 0,
        },
        tensors,
    }
}

fn agrees(
    row: &GradientScenario,
    observed: &TimedObservation,
    expected: &TimedObservation,
) -> bool {
    let Some(Some(output)) = observed.tensors.first() else {
        return false;
    };
    let dtype = FixtureDtype::coded(output.dtype).map_or("unknown", |dtype| dtype.name);
    let actual = EncodedTensor::new(
        output.shape.iter().map(|&dim| dim as u64).collect(),
        output.bytes.clone(),
    );
    let forward = if matches!(row.dtype(), "f16" | "bf16") {
        crate::correctness::half_quotient::matches(
            row.native().unwrap(),
            row.dtype(),
            dtype,
            &actual,
        )
    } else {
        crate::correctness::floor_remainder::div_floor::matches(
            row.native().unwrap(),
            (row.dtype(), dtype),
            &actual,
        )
    };

    // NaN payloads are unspecified for the forward result; every gradient bit is exact.
    forward
        && observed.retained_alias == expected.retained_alias
        && observed.owners == expected.owners
        && observed.tensors[1..] == expected.tensors[1..]
}

fn observe(case: &NativeCase, alias: bool) -> TimedObservation {
    let result = case
        .run(&RunDescriptor::div_trunc_observation(alias))
        .expect("current shim must implement recipe100 timed observation mode15");
    let bytes = result
        .export(ExportQuery {
            ordinal: 0,
            part: PART_TIMED_OBSERVATION,
        })
        .unwrap();
    for (ordinal, part) in [
        (0, PART_VALUES),
        (0, PART_METADATA),
        (1, PART_TIMED_OBSERVATION),
    ] {
        assert!(result.export(ExportQuery { ordinal, part }).is_err());
    }
    drop(result);

    TimedObservation::decode(&bytes).unwrap()
}

fn check_completed(case: &NativeCase, expected: &TimedObservation) {
    let result = case.run(&RunDescriptor::div_trunc_completed()).unwrap();
    for (ordinal, tensor) in expected.tensors.iter().enumerate() {
        let ordinal = ordinal as u32;
        let metadata = result
            .export(ExportQuery {
                ordinal,
                part: PART_METADATA,
            })
            .unwrap();
        if let Some(tensor) = tensor {
            assert_eq!(
                u32::from_le_bytes(metadata[..4].try_into().unwrap()),
                tensor.dtype
            );
            assert_eq!(
                decode_shape(&metadata).unwrap(),
                tensor
                    .shape
                    .iter()
                    .map(|&dim| dim as u64)
                    .collect::<Vec<_>>()
            );
        } else {
            assert_eq!(metadata, [0; 8]);
        }
        assert!(
            result
                .export(ExportQuery {
                    ordinal,
                    part: PART_VALUES
                })
                .is_err()
        );
    }
    assert!(
        result
            .export(ExportQuery {
                ordinal: 3,
                part: PART_METADATA
            })
            .is_err()
    );
}

#[test]
#[allow(clippy::print_stdout)]
fn div_trunc_timed_observation_checks_public_slots_and_each_retirement_boundary() {
    let rows = gradient_scenarios();
    let mut per_worker = Vec::new();
    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
        let mut counts = [0usize; 4];
        let mut dtypes = [0usize; 4];
        for row in &rows {
            if row.native().is_none() {
                counts[3] += 1;
                continue;
            }
            dtypes[["f32", "f64", "f16", "bf16"]
                .iter()
                .position(|&dtype| dtype == row.dtype())
                .unwrap()] += 1;
            for tracked in 1..=3 {
                if tracked & !row.gradient_slots() != 0 {
                    continue;
                }
                let owned = owned_literal_inputs(row.fixture(), tracked).unwrap();
                let before = owned._bytes.clone();
                let case = context.prepare(&descriptor(&owned)).unwrap();
                assert!(case.run(&RunDescriptor::div_trunc_completed()).is_err());
                drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
                for _ in 0..2 {
                    for alias in [false, true] {
                        let observation = observe(&case, alias);
                        assert!(
                            agrees(row, &observation, &expected(row, tracked, alias)),
                            "{} mask{tracked} alias{alias}",
                            row.name()
                        );
                        assert!(observation.owners.all_retired());
                        counts[0] += 1;
                        counts[1] += tracked.count_ones() as usize;
                        counts[2] += 2 - tracked.count_ones() as usize;
                    }
                    check_completed(&case, &expected(row, tracked, false));
                }
                assert_eq!(owned._bytes, before, "{} caller bytes", row.name());
            }
        }
        println!(
            "div_trunc_timed_observation workers={workers} observed,present,undefined,independent-only={counts:?} dtypes={dtypes:?}"
        );
        per_worker.push((counts, dtypes));
    }
    assert_eq!(per_worker[0], per_worker[1]);
    // The extent generators add [6, 4, 16, 16] two-leaf rows, each observed at all three demands.
    assert_eq!(per_worker[0].1, [44, 46, 152, 152]);
    assert_eq!(per_worker[0].0, [3288, 4144, 2432, 36]);
}

#[test]
fn div_trunc_timed_observation_rejects_slot_and_last_owner_faults() {
    let rows = gradient_scenarios();
    let row = rows
        .iter()
        .find(|row| {
            row.dtype() == "f16"
                && row.fixture().bases()[1].dtype() == "f32"
                && row.fixture().tensors()[1].shape().is_empty()
        })
        .unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    for tracked in [1, 2, 3] {
        let owned = owned_literal_inputs(row.fixture(), tracked).unwrap();
        let case = context.prepare(&descriptor(&owned)).unwrap();
        drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
        let observed = observe(&case, true);
        let expected = expected(row, tracked, true);
        assert!(agrees(row, &observed, &expected));
        let slot = if tracked == 2 { 2 } else { 1 };
        for fault in 0..11 {
            let mut wrong = observed.clone();
            match fault {
                0 => wrong.tensors[slot] = None,
                1 => wrong.tensors.swap(1, 2),
                2 => wrong.tensors[slot].as_mut().unwrap().dtype = 3,
                3 => wrong.tensors[slot].as_mut().unwrap().shape.push(1),
                4 => {
                    *wrong.tensors[slot]
                        .as_mut()
                        .unwrap()
                        .bytes
                        .last_mut()
                        .unwrap() = 128
                }
                5 => wrong.owners.after_alias = 1 << slot,
                6 => wrong.owners.after_leaf = Some(0),
                7 => wrong.owners.leaf_before = 0,
                8 => wrong.owners.leaf_after = u32::from(tracked),
                9 => wrong.tensors[0].as_mut().unwrap().bytes.fill(0),
                _ => wrong.owners.after_result = 0,
            }
            assert!(
                !agrees(row, &wrong, &expected),
                "mask{tracked} fault{fault}"
            );
        }
    }
}

fn refuse_input_domains(context: &NativeContext, row: &GradientScenario) {
    for tracked in [0, 3] {
        for fault in 0..6 {
            let mut owned = owned_literal_inputs(row.fixture(), tracked).unwrap();
            let mut bad = descriptor(&owned);
            if fault < 2 {
                bad.input_count = fault as u32;
            } else if fault == 2 {
                owned.descriptors[1].leaf_key = owned.descriptors[0].leaf_key;
            } else if fault == 3 {
                owned.descriptors[1].storage_key = owned.descriptors[0].storage_key;
            } else if fault == 4 {
                owned._strides[0][0] = 0;
            } else {
                owned.descriptors.push(owned.descriptors[1]);
                bad = descriptor(&owned);
            }
            let other = context.prepare(&bad).unwrap();
            if (2..5).contains(&fault) {
                drop(other.run(&RunDescriptor::prepare_tracked()).unwrap());
            }
            assert!(
                other
                    .run(&RunDescriptor::div_trunc_observation(false))
                    .is_err()
            );
            assert!(other.run(&RunDescriptor::div_trunc_completed()).is_err());
        }
    }
}

#[test]
fn div_trunc_timed_observation_refuses_malformed_domains_and_recovers() {
    let rows = gradient_scenarios();
    let row = rows
        .iter()
        .find(|row| row.dtype() == "f32" && row.expected().shape() == [10])
        .unwrap();
    let owned = owned_literal_inputs(row.fixture(), 3).unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    let case = context.prepare(&descriptor(&owned)).unwrap();
    drop(case.run(&RunDescriptor::prepare_tracked()).unwrap());
    for original in [
        RunDescriptor::div_trunc_completed(),
        RunDescriptor::div_trunc_observation(false),
    ] {
        for fault in 0..4 {
            let mut bad = original;
            match fault {
                0 => bad.struct_size = 12,
                1 => bad.seed_count = 2,
                2 => bad.seeds = owned.descriptors.as_ptr(),
                _ => bad.abi_version += 1,
            }
            assert!(
                case.run(&bad).is_err(),
                "mode{} fault{fault}",
                original.mode
            );
        }
    }
    for recipe in [RecipeId::Add, RecipeId::DivFloor] {
        let mut bad = descriptor(&owned);
        bad.recipe_id = recipe.as_u32();
        let other = context.prepare(&bad).unwrap();
        drop(other.run(&RunDescriptor::prepare_tracked()).unwrap());
        assert!(other.run(&RunDescriptor::div_trunc_completed()).is_err());
        assert!(
            other
                .run(&RunDescriptor::div_trunc_observation(false))
                .is_err()
        );
    }
    refuse_input_domains(&context, row);
    assert!(agrees(
        row,
        &observe(&case, false),
        &expected(row, 3, false)
    ));
    check_completed(&case, &expected(row, 3, false));
    let legacy = case.run(&RunDescriptor::forward_backward_timed()).unwrap();
    assert!(
        legacy
            .export(ExportQuery {
                ordinal: 0,
                part: PART_METADATA
            })
            .is_ok()
    );
    assert!(
        legacy
            .export(ExportQuery {
                ordinal: 1,
                part: PART_METADATA
            })
            .is_err()
    );
    let mut unknown = RunDescriptor::div_trunc_completed();
    unknown.mode = 16;
    assert!(case.run(&unknown).is_err());
    assert!(agrees(
        row,
        &observe(&case, false),
        &expected(row, 3, false)
    ));
}
