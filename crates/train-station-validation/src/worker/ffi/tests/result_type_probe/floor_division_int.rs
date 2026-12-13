//! Direct recipe121 native observations, separating import/setup, operation errors and values.

use std::{mem::size_of, ptr};

use train_station::ErrorKind;

use crate::correctness::floor_division_int::{Outcome, Row, matches, rows};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    NativeResult, PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{decode_shape, owned_literal_inputs};
use crate::worker::{EncodedTensor, RecipeId};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError,
    ValidationErrorKind, ViewRecipe,
};

#[derive(Debug, Default, Eq, PartialEq)]
struct Counts {
    values: usize,
    refused: usize,
    missing_kernel: usize,
    unsupported_promotion: usize,
    native_zero_refused: usize,
    independent_only: usize,
    wrapped_minimum: usize,
    i16_promotion: usize,
    gradients: usize,
    undefined: usize,
}

fn export(result: &NativeResult, ordinal: u32) -> Option<(&'static str, EncodedTensor)> {
    let metadata = result
        .export(ExportQuery {
            ordinal,
            part: PART_METADATA,
        })
        .unwrap();
    if metadata == [0; 8] {
        return None;
    }

    let dtype = FixtureDtype::coded(u32::from_le_bytes(metadata[..4].try_into().unwrap()))
        .unwrap()
        .name;
    let shape = decode_shape(&metadata).unwrap();
    let bytes = result
        .export(ExportQuery {
            ordinal,
            part: PART_VALUES,
        })
        .unwrap();

    Some((dtype, EncodedTensor::new(shape, bytes)))
}

fn descriptor(owned: &crate::worker::native::OwnedInputs) -> CaseDescriptor {
    CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: RecipeId::DivFloor.as_u32(),
        input_count: owned.descriptors.len() as u32,
        inputs: owned.descriptors.as_ptr(),
        attributes: ptr::null(),
        attributes_bytes: 0,
    }
}

fn seed_fixture(dtype: &'static str, shape: &[usize], special: bool) -> Fixture {
    let pattern = if special {
        [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 1.0]
    } else {
        [1.3, -2.7, 0.35, 3.1, -0.9]
    };
    let width = FixtureDtype::named(dtype).unwrap().width;

    let bytes = (0..shape.iter().product())
        .flat_map(|index| {
            let value = pattern[index % pattern.len()];
            if dtype == "f32" {
                (value as f32).to_le_bytes().to_vec()
            } else {
                value.to_le_bytes().to_vec()
            }
        })
        .collect();

    let mut stride = width as isize;
    let mut strides = vec![stride; shape.len()];
    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis] as isize;
    }

    Fixture::new(
        vec![StorageBase::typed("seed", dtype, (shape.to_vec(), bytes))],
        vec![FixtureTensor::new(
            "seed",
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "seed".to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
}

/// This checker distinguishes absent, wrong dtype/shape/count, negative-zero and nonzero slots.
fn zero_gradient(expected: (&str, &[usize]), actual: Option<(&str, &EncodedTensor)>) -> bool {
    let Some((dtype, actual)) = actual else {
        return false;
    };

    let width = FixtureDtype::named(expected.0).unwrap().width;

    dtype == expected.0
        && actual
            .shape()
            .iter()
            .copied()
            .eq(expected.1.iter().map(|&dim| dim as u64))
        && actual.bytes().len() == expected.1.iter().product::<usize>() * width
        && actual.bytes().iter().all(|&byte| byte == 0)
}

fn gradients(context: &NativeContext, row: &Row, counts: &mut Counts) {
    let Outcome::Value {
        dtype,
        shape,
        float_width,
        ..
    } = &row.native
    else {
        return;
    };

    if *float_width == 0 {
        return;
    }

    let slots = row
        .inputs
        .iter()
        .enumerate()
        .fold(0u8, |mask, (slot, (dtype, _))| {
            mask | if matches!(*dtype, "f32" | "f64") {
                1 << slot
            } else {
                0
            }
        });

    for special in [false, true] {
        let fixture = seed_fixture(dtype, shape, special);
        let seed = owned_literal_inputs(&fixture, 0).unwrap();

        for tracked in (1..=slots).filter(|mask| mask & !slots == 0) {
            let owned = owned_literal_inputs(&row.fixture, tracked).unwrap();
            let before = owned._bytes.clone();
            let case = context
                .prepare(&descriptor(&owned))
                .unwrap_or_else(|error| panic!("{} gradient prepare: {error}", row.name));
            let result = case
                .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                .unwrap_or_else(|error| panic!("{} gradient run: {error}", row.name));
            let (actual_dtype, actual) = export(&result, 0).unwrap();
            assert!(
                matches(&row.native, actual_dtype, actual.shape(), actual.bytes()),
                "{} vjp forward",
                row.name
            );

            for slot in 0..2 {
                let actual = export(&result, slot as u32 + 1);
                if tracked & (1 << slot) == 0 {
                    assert!(actual.is_none(), "{} untracked slot {slot}", row.name);
                    counts.undefined += 1;
                } else {
                    let expected = &row.inputs[slot];
                    assert!(
                        zero_gradient(
                            (expected.0, &expected.1),
                            actual.as_ref().map(|(dtype, actual)| (*dtype, actual))
                        ),
                        "{} slot {slot}: {actual:?}",
                        row.name
                    );
                    counts.gradients += 1;
                }
            }

            assert_eq!(owned._bytes, before, "{} gradient source state", row.name);
        }
    }
}

#[test]
#[allow(clippy::print_stdout)]
fn floor_division_int_native_values_errors_wrapped_minimum_and_float_gradients() {
    let counts: Vec<_> = [1, 4].into_iter().map(observe).collect();
    println!("floor_division native_counts={counts:?}");

    assert_eq!(counts[0], counts[1]);
    assert_eq!(
        counts[0],
        Counts {
            values: 404,
            refused: 169,
            missing_kernel: 99,
            unsupported_promotion: 20,
            native_zero_refused: 96,
            independent_only: 128,
            wrapped_minimum: 16,
            i16_promotion: 10,
            gradients: 488,
            undefined: 340,
        }
    );
}

fn observe(workers: u32) -> Counts {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut counts = Counts::default();

    for row in rows() {
        if row.no_native_dtype {
            counts.independent_only += 1;
            continue;
        }

        let owned = owned_literal_inputs(&row.fixture, 0)
            .unwrap_or_else(|error| panic!("{} import: {error}", row.name));
        let before = owned._bytes.clone();
        let case = context
            .prepare(&descriptor(&owned))
            .unwrap_or_else(|error| panic!("{} prepare: {error}", row.name));

        match case.run(&RunDescriptor::forward()) {
            Ok(result) => {
                let (dtype, actual) = export(&result, 0).expect("a forward result is defined");
                assert!(
                    matches(&row.native, dtype, actual.shape(), actual.bytes()),
                    "{} native {dtype} shape {:?}, {} bytes, prefix {:?}",
                    row.name,
                    actual.shape(),
                    actual.bytes().len(),
                    &actual.bytes()[..actual.bytes().len().min(32)]
                );
                counts.wrapped_minimum += usize::from(
                    row.name.contains("min_over_minus_one")
                        && matches!(row.native, Outcome::Value { .. }),
                );
                counts.i16_promotion += usize::from(
                    matches!(&row.expected, Outcome::Value { dtype: expected, .. } if *expected != dtype),
                );
                counts.values += 1;
                gradients(&context, row, &mut counts);
            }
            Err(error) => {
                observe_refusal((&case, row), &error, &mut counts);
            }
        }

        assert_eq!(owned._bytes, before, "{} forward source state", row.name);
    }

    counts
}

fn observe_refusal((case, row): (&NativeCase, &Row), error: &ValidationError, counts: &mut Counts) {
    assert_eq!(
        error.kind(),
        ValidationErrorKind::Operation,
        "{} run did not reach a typed operation refusal: {error}",
        row.name
    );

    if matches!(row.native, Outcome::Value { .. }) {
        let integer_result = matches!(row.native, Outcome::Value { float_width: 0, .. });
        let promotion_gap = integer_result
            && row
                .inputs
                .iter()
                .any(|(dtype, _)| matches!(*dtype, "u16" | "u32" | "u64"))
            && error
                .message()
                .starts_with("Promotion for uint16, uint32, uint64 types is not supported");
        let kernel_gap = matches!(
            &row.native,
            Outcome::Value {
                dtype: "u16" | "u32" | "u64",
                float_width: 0,
                ..
            }
        ) && error.message().contains("not implemented");

        assert!(
            promotion_gap || kernel_gap,
            "{} unexpected native refusal: {error}",
            row.name
        );
        assert_eq!(
            error.operation_kind(),
            Some(ErrorKind::Dtype),
            "{}: {error}",
            row.name
        );

        if promotion_gap {
            counts.unsupported_promotion += 1;
        } else {
            counts.missing_kernel += 1;
        }
    } else {
        let Outcome::Error { kind, .. } = row.native else {
            unreachable!()
        };
        assert_eq!(error.operation_kind(), Some(kind), "{}: {error}", row.name);

        if kind == ErrorKind::Execution
            && row
                .inputs
                .iter()
                .all(|(dtype, _)| matches!(*dtype, "bool" | "i8" | "u8" | "i16" | "i32" | "i64"))
        {
            // This existing entry mode suppresses only the adapter content scan.
            // It collects no clock: observe the floor kernel's own safe zero refusal.
            let direct = case
                .run(&RunDescriptor::forward_timed())
                .err()
                .expect("native floor zero refusal");
            assert_eq!(direct.kind(), ValidationErrorKind::Operation);
            assert!(
                direct.message().contains("ZeroDivisionError"),
                "{} direct native: {direct}",
                row.name
            );

            counts.native_zero_refused += 1;
        }

        counts.refused += 1;
    }
}

#[test]
fn floor_division_int_gradient_checker_rejects_every_state_fault() {
    let empty = EncodedTensor::new(vec![0], vec![]);
    assert!(zero_gradient(("f64", &[0]), Some(("f64", &empty))));
    assert!(!zero_gradient(("f64", &[0]), None));

    let correct = EncodedTensor::new(vec![2], vec![0; 8]);
    assert!(zero_gradient(("f32", &[2]), Some(("f32", &correct))));
    assert!(!zero_gradient(("f32", &[2]), None));
    assert!(!zero_gradient(("f32", &[2]), Some(("f64", &correct))));

    let wrong_shape = EncodedTensor::new(vec![1, 2], vec![0; 8]);
    assert!(!zero_gradient(("f32", &[2]), Some(("f32", &wrong_shape))));

    for bytes in [
        vec![0; 4],
        [(-0.0f32).to_le_bytes(), 0f32.to_le_bytes()].concat(),
        [1f32.to_le_bytes(), 0f32.to_le_bytes()].concat(),
    ] {
        let fault = EncodedTensor::new(vec![2], bytes);
        assert!(!zero_gradient(("f32", &[2]), Some(("f32", &fault))));
    }
}

/// Exercise the exact native dtype boundary without constructing the full oracle table.
#[test]
fn floor_division_int_native_dtype_boundary_is_typed_after_aten_refuses() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    for dtype in ["bool", "u16", "u32", "u64"] {
        let width = FixtureDtype::named(dtype).unwrap().width;
        let storage = |name: &str, values: [u64; 2]| {
            StorageBase::typed(
                name,
                dtype,
                (
                    vec![2],
                    values
                        .into_iter()
                        .flat_map(|value| value.to_le_bytes()[..width].to_vec())
                        .collect(),
                ),
            )
        };

        let tensor = |name: &str| {
            FixtureTensor::new(
                name,
                TensorLayout {
                    shape: vec![2],
                    byte_strides: vec![width as isize],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: name.to_string(),
                    leaf_id: None,
                    view_recipe: ViewRecipe::Identity,
                },
            )
        };

        let left = if dtype == "bool" { [1, 1] } else { [7, 9] };
        for right in if dtype == "bool" {
            [[1, 1], [0, 1]]
        } else {
            [[2, 3], [3, 2]]
        } {
            let fixture = Fixture::new(
                vec![storage("left", left), storage("right", right)],
                vec![tensor("left"), tensor("right")],
            );

            let owned = owned_literal_inputs(&fixture, 0).unwrap();
            let case = context.prepare(&descriptor(&owned)).unwrap();
            let error = case
                .run(&RunDescriptor::forward())
                .err()
                .expect("native has no floor kernel for this dtype");

            assert_eq!(
                error.kind(),
                ValidationErrorKind::Operation,
                "{dtype}: {error}"
            );
            assert_eq!(
                error.operation_kind(),
                Some(ErrorKind::Dtype),
                "{dtype}: {error}"
            );
            assert!(
                error.message().contains("not implemented"),
                "{dtype}: {error}"
            );
        }
    }
}
