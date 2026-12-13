//! Native retirement of the literal `add`/`sub`/`mul`/true-`div` backward clock.
//!
//! The timed path drops the output and every requested gradient inside the clock. A separate
//! seeded call checks those bytes against the ones-seed oracle. Untracked slots stay at
//! their fixed ordinals and export as undefined.

use std::mem::size_of;

use super::{backward, catalog, representative};
use crate::correctness::half_arithmetic::{Scenario, Vjp};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext, NativeResult,
    PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::owned_literal_inputs;
use crate::worker::{RecipeId, TimingMutant, WorkerOutcome};

fn recipe(operation: &str) -> RecipeId {
    match operation {
        "add" => RecipeId::Add,
        "sub" => RecipeId::Sub,
        "mul" => RecipeId::Mul,
        "div" => RecipeId::Div,
        _ => unreachable!("{operation}"),
    }
}

/// Dtype name and values of exported tensor `ordinal`. Eight zero metadata bytes are undefined.
fn export(result: &NativeResult, ordinal: u32) -> Option<(String, Vec<u8>)> {
    let metadata = result
        .export(ExportQuery {
            ordinal,
            part: PART_METADATA,
        })
        .unwrap();

    if metadata == [0; 8] {
        return None;
    }

    let code = u32::from_le_bytes(metadata[..4].try_into().unwrap());
    let values = result
        .export(ExportQuery {
            ordinal,
            part: PART_VALUES,
        })
        .unwrap();

    Some((FixtureDtype::coded(code).unwrap().name.to_string(), values))
}

#[test]
fn native_arithmetic_backward_retires_the_oracle_gradients() {
    let catalog = catalog();
    for half in ["f16", "bf16"] {
        for (operation, row) in representative(half, &catalog) {
            let clock = row.clock.as_ref().unwrap();
            let tracking = row.gradient_slots();
            for workers in [1, 4] {
                let request = backward(operation, row, (tracking, workers));
                let label = format!("{} {operation} {workers}", row.name);

                let WorkerOutcome::Timed { facts, .. } =
                    crate::worker::probe_native_timed(&request).unwrap()
                else {
                    panic!("native backward {label}");
                };

                let gradients: usize = [clock.first.as_ref(), clock.second.as_ref()]
                    .into_iter()
                    .enumerate()
                    .filter(|(index, _)| tracking & (1 << index) != 0)
                    .map(|(_, cotangent)| cotangent.unwrap().expected.bytes().len())
                    .sum();
                let bytes = row.expected.as_ref().unwrap().bytes().len() + gradients;

                assert_eq!(facts.output_bytes(), bytes as u64, "{label}");
                assert!(facts.fence_observed(), "{label}");

                let faulty = request.clone().with_timing(
                    request
                        .timing()
                        .unwrap()
                        .with_mutant(TimingMutant::SkipWork),
                );
                assert!(
                    crate::worker::probe_native_timed(&faulty).is_err(),
                    "{label}"
                );

                check_published((&label, operation, row), (clock, tracking, workers));
            }
        }
    }
}

/// Compares the forward output and every fixed gradient ordinal with the ones-seed oracle.
fn check_published(
    (label, operation, row): (&str, &str, &Scenario),
    (clock, tracking, workers): (&Vjp, u8, u32),
) {
    let owned = owned_literal_inputs(&row.fixture, tracking).unwrap();
    let seed = owned_literal_inputs(&clock.seed_fixture(row.half), 0).unwrap();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: recipe(operation).as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: std::ptr::null(),
            attributes_bytes: 0,
        })
        .unwrap();
    let result = case
        .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
        .unwrap();

    assert_eq!(
        export(&result, 0),
        Some((
            row.half.to_string(),
            row.expected.as_ref().unwrap().bytes().to_vec()
        )),
        "{label}"
    );

    for (index, cotangent) in [clock.first.as_ref(), clock.second.as_ref()]
        .into_iter()
        .enumerate()
    {
        let observed = export(&result, index as u32 + 1);

        if tracking & (1 << index) == 0 {
            assert!(observed.is_none(), "{label} slot {index}");
            continue;
        }

        let cotangent = cotangent.unwrap();
        assert_eq!(
            observed,
            Some((
                cotangent.dtype.to_string(),
                cotangent.expected.bytes().to_vec()
            )),
            "{label} slot {index}"
        );
    }
}
