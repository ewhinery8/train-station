//! Direct native Eq, Ne, Lt, Le, Gt and Ge observations, distinct from candidate
//! support and promotion parity.

use std::{mem::size_of, ptr};

use crate::correctness::half_equality::{
    Comparison, Scenario, matches, order_scenarios, scenarios_for,
};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext, NativeResult,
    PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{decode_shape, owned_literal_inputs};
use crate::worker::{EncodedTensor, RecipeId};

#[test]
fn half_equality_native_exact_pairs_and_detached_state() {
    let counts = observe(scenarios_for(Comparison::Eq), RecipeId::Eq);
    assert_eq!(counts, (976, 488, 36, [16, 16, 18]));
}

#[test]
fn half_inequality_native_exact_pairs_and_detached_state() {
    let counts = observe(scenarios_for(Comparison::Ne), RecipeId::Ne);
    assert_eq!(counts, (976, 488, 36, [16, 16, 18]));
}

#[test]
fn half_lt_native_exact_pairs_and_detached_state() {
    let counts = observe(scenarios_for(Comparison::Lt), RecipeId::Lt);
    assert_eq!(counts, (976, 488, 36, [16, 16, 18]));
}

#[test]
fn half_lt_native_operand_order_cells_and_detached_state() {
    let rows = order_scenarios(Comparison::Lt);
    assert_eq!(rows.len(), 36);
    let counts = observe(rows, RecipeId::Lt);
    assert_eq!(counts, (112, 56, 8, [4, 4, 4]));
}

#[test]
fn half_le_native_exact_pairs_and_detached_state() {
    let counts = observe(scenarios_for(Comparison::Le), RecipeId::Le);
    assert_eq!(counts, (976, 488, 36, [16, 16, 18]));
}

#[test]
fn half_le_native_operand_order_cells_and_detached_state() {
    let rows = order_scenarios(Comparison::Le);
    assert_eq!(rows.len(), 36);
    let counts = observe(rows, RecipeId::Le);
    assert_eq!(counts, (112, 56, 8, [4, 4, 4]));
}

#[test]
fn half_gt_native_exact_pairs_and_detached_state() {
    let counts = observe(scenarios_for(Comparison::Gt), RecipeId::Gt);
    assert_eq!(counts, (976, 488, 36, [16, 16, 18]));
}

#[test]
fn half_gt_native_operand_order_cells_and_detached_state() {
    let rows = order_scenarios(Comparison::Gt);
    assert_eq!(rows.len(), 36);
    let counts = observe(rows, RecipeId::Gt);
    assert_eq!(counts, (112, 56, 8, [4, 4, 4]));
}

#[test]
fn half_ge_native_exact_pairs_and_detached_state() {
    let counts = observe(scenarios_for(Comparison::Ge), RecipeId::Ge);
    assert_eq!(counts, (976, 488, 36, [16, 16, 18]));
}

#[test]
fn half_ge_native_operand_order_cells_and_detached_state() {
    let rows = order_scenarios(Comparison::Ge);
    assert_eq!(rows.len(), 36);
    let counts = observe(rows, RecipeId::Ge);
    assert_eq!(counts, (112, 56, 8, [4, 4, 4]));
}

#[allow(clippy::print_stdout)]
fn observe(rows: Vec<Scenario>, recipe: RecipeId) -> (usize, usize, usize, [usize; 3]) {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let mut observations = 0;
    let mut unsupported = 0;
    let mut unsigned = [0usize; 3];
    let mut detached = 0;

    for row in rows {
        // The native ABI has no I128/U128 scalar type. Their exact expectations and
        // incumbent checks run independently; they are never native parity passes.
        if row.native.is_none() {
            unsupported += 1;
            continue;
        }

        let tracking = row
            .fixture
            .bases()
            .iter()
            .enumerate()
            .fold(0u8, |mask, (index, base)| {
                mask | if matches!(base.dtype(), "f16" | "bf16" | "f32" | "f64") {
                    1 << index
                } else {
                    0
                }
            });

        println!(
            "native_half_comparison\t{}\texpected_native={:?}\tmathematical={:?}",
            row.name,
            row.native.as_ref().unwrap().bytes(),
            row.mathematical.bytes()
        );

        for tracked in [0, tracking] {
            let owned = owned_literal_inputs(&row.fixture, tracked).unwrap();
            let before = owned._bytes.clone();
            let case = context
                .prepare(&CaseDescriptor {
                    abi_version: ABI_VERSION,
                    struct_size: size_of::<CaseDescriptor>() as u32,
                    recipe_id: recipe.as_u32(),
                    input_count: owned.descriptors.len() as u32,
                    inputs: owned.descriptors.as_ptr(),
                    attributes: ptr::null(),
                    attributes_bytes: 0,
                })
                .unwrap_or_else(|error| panic!("{} prepare: {error}", row.name));

            // One seed is required by the ABI even for detached outputs. No derivative
            // or Bool tracking is fabricated: the shim reports every input slot unused.
            let descriptor = if tracked == 0 {
                RunDescriptor::forward()
            } else {
                RunDescriptor::vjp(owned.descriptors.as_ptr(), 1)
            };

            for _ in 0..2 {
                let result = case
                    .run(&descriptor)
                    .unwrap_or_else(|error| panic!("{} run: {error}", row.name));
                check_result(&row, &result, tracked != 0);
                detached += usize::from(tracked != 0);
                assert_eq!(owned._bytes, before, "{} source state", row.name);
                observations += 1;
            }
        }

        for (slot, dtype) in ["u16", "u32", "u64"].iter().enumerate() {
            if row
                .fixture
                .bases()
                .iter()
                .any(|base| base.dtype() == *dtype)
            {
                unsigned[slot] += 1;
            }
        }
    }

    println!(
        "half comparison {recipe:?} native: observations={observations} detached={detached} independent_only={unsupported} UInt16_32_64={unsigned:?}"
    );
    (observations, detached, unsupported, unsigned)
}

fn check_result(row: &Scenario, result: &NativeResult, tracked: bool) {
    let metadata = result
        .export(ExportQuery {
            ordinal: 0,
            part: PART_METADATA,
        })
        .unwrap();

    let code = u32::from_le_bytes(metadata[..4].try_into().unwrap());
    let dtype = FixtureDtype::coded(code).unwrap().name;
    let shape = decode_shape(&metadata).unwrap();
    let bytes = result
        .export(ExportQuery {
            ordinal: 0,
            part: PART_VALUES,
        })
        .unwrap();

    assert!(
        matches(
            row.native.as_ref().unwrap(),
            dtype,
            &EncodedTensor::new(shape, bytes)
        ),
        "{}",
        row.name
    );

    if tracked {
        for ordinal in 1..=2 {
            assert_eq!(
                result
                    .export(ExportQuery {
                        ordinal,
                        part: PART_METADATA
                    })
                    .unwrap(),
                [0; 8],
                "{} grad {ordinal}",
                row.name
            );
        }
    }
}
