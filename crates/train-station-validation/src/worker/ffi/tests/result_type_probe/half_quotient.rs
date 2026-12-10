//! Direct native observations of half `div_trunc`, distinct from candidate
//! support and promotion parity.

use std::{mem::size_of, ptr};

use crate::correctness::half_fmod::{Vjp, matches_cotangent};
use crate::correctness::half_quotient::{GradientScenario, existing_gradient, gradient_scenarios};
use crate::correctness::half_quotient::{Rounding, Scenario, matches, scenarios};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    NativeResult, PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{decode_shape, owned_literal_inputs};
use crate::worker::{EncodedTensor, RecipeId};

fn seed_fixture(seed: &EncodedTensor, dtype: &'static str) -> crate::Fixture {
    Vjp {
        seed_name: "existing-gradient",
        seed: seed.clone(),
        dividend: None,
        divisor: None,
    }
    .seed_fixture(dtype)
}

/// Observations per worker count, then rows judged by the independent expectation alone and the
/// rows that carry u16/u32/u64 operands.
#[test]
#[allow(clippy::print_stdout)]
fn half_quotient_native_per_class_and_lane_observations() {
    let rows = scenarios();
    let general = rows
        .iter()
        .filter(|row| row.rounding == Rounding::General)
        .count();

    let counts: Vec<_> = [1, 4].map(|workers| observe(&rows, workers)).to_vec();
    println!(
        "half div_trunc native: rows={} general={general} counts={counts:?}",
        rows.len()
    );

    assert_eq!(counts[0], counts[1]);
    assert_eq!(counts[0], EXPECTED_COUNTS);
}

pub(super) fn with_gradient_case<T>(
    context: &NativeContext,
    (row, tracked, recipe): (&GradientScenario, u8, RecipeId),
    body: impl FnOnce(&NativeCase) -> T,
) -> T {
    let owned = owned_literal_inputs(row.fixture(), tracked).unwrap();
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
        .unwrap();

    let result = body(&case);
    assert_eq!(owned._bytes, before, "{} caller input bytes", row.name());

    result
}

fn check_gradient_forward(row: &GradientScenario, result: &NativeResult) {
    let (dtype, actual) = super::div_floor::export(result, 0).expect("defined result");
    let expected = row.native().unwrap();
    let agrees = if matches!(row.dtype(), "f16" | "bf16") {
        matches(expected, row.dtype(), dtype, &actual)
    } else {
        crate::correctness::floor_remainder::div_floor::matches(
            expected,
            (row.dtype(), dtype),
            &actual,
        )
    };

    assert!(agrees, "{} native forward", row.name());
}

pub(super) fn check_gradient_slots(
    result: &NativeResult,
    (row, vjp): (&GradientScenario, &Vjp),
    (tracked, populated): (u8, bool),
) -> (usize, usize) {
    let (mut present, mut undefined) = (0, 0);

    for (slot, cotangent) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
        let actual = super::div_floor::export(result, slot as u32 + 1);
        if tracked & (1 << slot) == 0 {
            assert!(actual.is_none(), "{} unrequested slot {slot}", row.name());
            undefined += 1;
            continue;
        }
        let (dtype, actual) =
            actual.unwrap_or_else(|| panic!("{} requested slot {slot} is absent", row.name()));
        let expected = cotangent.as_ref().unwrap();

        if populated {
            assert_eq!(dtype, expected.dtype, "{} accumulated dtype", row.name());
            assert_eq!(
                actual,
                existing_gradient(expected),
                "{} accumulated slot {slot} {}",
                row.name(),
                vjp.seed_name
            );
        } else {
            assert!(
                matches_cotangent(expected, dtype, &actual),
                "{} slot {slot} {} expected +0",
                row.name(),
                vjp.seed_name
            );
        }

        present += 1;
    }

    (present, undefined)
}

/// Both worker budgets observe every demand subset, signed/nonfinite seeds, and actual backward
/// into prepopulated leaf gradients. Functional VJP and accumulating backward remain separate.
#[test]
#[allow(clippy::print_stdout)]
fn div_trunc_gradient_native_present_zero_and_accumulation_observations() {
    let rows = gradient_scenarios();
    let mut all_counts = Vec::new();
    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
        let mut counts = [0usize; 6];
        for row in &rows {
            if row.native().is_none() {
                counts[5] += 1;
                continue;
            }
            for vjp in row.vjps() {
                let seed = owned_literal_inputs(&vjp.seed_fixture(row.dtype()), 0).unwrap();
                let initial: Vec<_> = [&vjp.dividend, &vjp.divisor]
                    .into_iter()
                    .map(|cotangent| {
                        let (dtype, tensor) = cotangent
                            .as_ref()
                            .map(|cotangent| (cotangent.dtype, existing_gradient(cotangent)))
                            .unwrap_or((row.dtype(), vjp.seed.clone()));
                        owned_literal_inputs(&seed_fixture(&tensor, dtype), 0).unwrap()
                    })
                    .collect();
                let descriptors = [
                    seed.descriptors[0],
                    initial[0].descriptors[0],
                    initial[1].descriptors[0],
                ];

                for tracked in (0..=3).filter(|tracked| tracked & !row.gradient_slots() == 0) {
                    with_gradient_case(&context, (row, tracked, RecipeId::DivTrunc), |case| {
                        let functional = case
                            .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                            .unwrap_or_else(|error| {
                                panic!("{} functional tracked={tracked}: {error}", row.name())
                            });
                        check_gradient_forward(row, &functional);
                        let (present, undefined) =
                            check_gradient_slots(&functional, (row, vjp), (tracked, false));
                        counts[0] += 1;
                        counts[1] += present;
                        counts[2] += undefined;

                        for _ in 0..2 {
                            let accumulated = case
                                .run(&RunDescriptor::div_trunc_accumulate(
                                    descriptors.as_ptr(),
                                    3,
                                ))
                                .unwrap_or_else(|error| {
                                    panic!("{} accumulating tracked={tracked}: {error}", row.name())
                                });
                            check_gradient_forward(row, &accumulated);
                            let (present, undefined) =
                                check_gradient_slots(&accumulated, (row, vjp), (tracked, true));
                            counts[3] += present;
                            counts[4] += undefined;
                        }
                    });
                }
            }
        }

        println!(
            "div_trunc_gradient native workers={workers} functional,present,undefined,accumulated,unrequested,independent-only={counts:?}"
        );
        all_counts.push(counts);
    }

    assert_eq!(all_counts[0], all_counts[1]);
    // The 32 half and 10 real extent rows each add two seeds over all four demand subsets.
    assert_eq!(all_counts[0], [2432, 2072, 2792, 4144, 5584, 36]);
}

/// A stale shim declines mode13. Wrong recipe, descriptor arity and initial gradient metadata
/// must decline rather than silently becoming a functional or shape-converted observation.
#[test]
fn div_trunc_gradient_native_accumulation_rejects_incompatible_requests() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let rows = gradient_scenarios();
    let row = rows
        .iter()
        .find(|row| row.dtype() == "f32" && row.expected().shape() == [10])
        .unwrap();
    let vjp = &row.vjps()[0];
    let seed = owned_literal_inputs(&vjp.seed_fixture(row.dtype()), 0).unwrap();
    let cotangent = vjp.dividend.as_ref().unwrap();
    let initial = owned_literal_inputs(
        &seed_fixture(&existing_gradient(cotangent), cotangent.dtype),
        0,
    )
    .unwrap();
    let descriptors = [
        seed.descriptors[0],
        initial.descriptors[0],
        initial.descriptors[0],
    ];

    with_gradient_case(&context, (row, 3, RecipeId::DivTrunc), |case| {
        let result = case
            .run(&RunDescriptor::div_trunc_accumulate(
                descriptors.as_ptr(),
                3,
            ))
            .expect("current shim must implement mode13");
        check_gradient_slots(&result, (row, vjp), (3, true));
        let mut double = cotangent.clone();
        double.dtype = "f64";
        let wrong_dtype =
            owned_literal_inputs(&seed_fixture(&existing_gradient(&double), "f64"), 0).unwrap();
        let mut fault = descriptors;
        fault[1] = wrong_dtype.descriptors[0];
        assert!(
            case.run(&RunDescriptor::div_trunc_accumulate(fault.as_ptr(), 3))
                .is_err()
        );

        let wrong_shape = owned_literal_inputs(
            &seed_fixture(
                &EncodedTensor::new(vec![1], 1.0f32.to_le_bytes().to_vec()),
                "f32",
            ),
            0,
        )
        .unwrap();
        fault[1] = wrong_shape.descriptors[0];
        assert!(
            case.run(&RunDescriptor::div_trunc_accumulate(fault.as_ptr(), 3))
                .is_err()
        );
        assert!(
            case.run(&RunDescriptor::div_trunc_accumulate(
                descriptors.as_ptr(),
                1
            ))
            .is_err()
        );
    });

    with_gradient_case(&context, (row, 3, RecipeId::DivFloor), |case| {
        assert!(
            case.run(&RunDescriptor::div_trunc_accumulate(
                descriptors.as_ptr(),
                3
            ))
            .is_err()
        );
    });
}

#[test]
fn div_trunc_gradient_native_accumulation_declines_shared_and_view_leaves() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let rows = gradient_scenarios();
    let row = rows
        .iter()
        .find(|row| row.dtype() == "f32" && row.expected().shape() == [10])
        .unwrap();
    let seed = owned_literal_inputs(&row.vjps()[0].seed_fixture(row.dtype()), 0).unwrap();
    let descriptors = [seed.descriptors[0]; 3];

    for fault in 0..3 {
        let mut owned = owned_literal_inputs(row.fixture(), 3).unwrap();

        match fault {
            0 => owned.descriptors[1].leaf_key = owned.descriptors[0].leaf_key,
            1 => owned.descriptors[1].storage_key = owned.descriptors[0].storage_key,
            _ => {
                // A valid repeated-stride view is outside the whole-leaf observation domain.
                owned._strides[0][0] = 0;
            }
        }

        let case = context
            .prepare(&CaseDescriptor {
                abi_version: ABI_VERSION,
                struct_size: size_of::<CaseDescriptor>() as u32,
                recipe_id: RecipeId::DivTrunc.as_u32(),
                input_count: 2,
                inputs: owned.descriptors.as_ptr(),
                attributes: ptr::null(),
                attributes_bytes: 0,
            })
            .unwrap();

        let error = case
            .run(&RunDescriptor::div_trunc_accumulate(
                descriptors.as_ptr(),
                3,
            ))
            .err()
            .expect("unsupported diagnostic domain");

        assert_eq!(error.kind(), crate::ValidationErrorKind::Setup);
        assert!(error.to_string().contains("native status 2"));
    }
}

const EXPECTED_COUNTS: (usize, usize, [usize; 3]) = (632, 42, [16, 16, 28]);

#[allow(clippy::print_stdout)]
fn observe(rows: &[Scenario], workers: u32) -> (usize, usize, [usize; 3]) {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut observations = 0;
    let mut unsupported = 0;
    let mut unsigned = [0usize; 3];

    for row in rows {
        // The native ABI has no I128/U128 scalar type: those rows stay independent-only.
        let Some(native) = &row.native else {
            unsupported += 1;
            continue;
        };

        let owned = owned_literal_inputs(&row.fixture, 0).unwrap();
        let before = owned._bytes.clone();
        let case = context
            .prepare(&CaseDescriptor {
                abi_version: ABI_VERSION,
                struct_size: size_of::<CaseDescriptor>() as u32,
                recipe_id: RecipeId::DivTrunc.as_u32(),
                input_count: owned.descriptors.len() as u32,
                inputs: owned.descriptors.as_ptr(),
                attributes: ptr::null(),
                attributes_bytes: 0,
            })
            .unwrap_or_else(|error| panic!("{} prepare: {error}", row.name));

        for _ in 0..2 {
            let result = case
                .run(&RunDescriptor::forward())
                .unwrap_or_else(|error| panic!("{} run: {error}", row.name));
            check_result(row, native, &result);
            assert_eq!(owned._bytes, before, "{} source state", row.name);
            observations += 1;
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
        "half div_trunc native workers={workers}: observations={observations} independent_only={unsupported} UInt16_32_64={unsigned:?}"
    );
    (observations, unsupported, unsigned)
}

fn check_result(row: &Scenario, native: &EncodedTensor, result: &NativeResult) {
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
    let actual = EncodedTensor::new(shape, bytes);

    assert!(
        matches(native, row.half, dtype, &actual),
        "{} ({:?}): native {dtype} {:?} expected {:?} independent {:?}",
        row.name,
        row.rounding,
        actual.bytes(),
        native.bytes(),
        row.expected.bytes()
    );
}
