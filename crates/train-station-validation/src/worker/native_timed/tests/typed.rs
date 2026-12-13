//! Native lifecycle admission runs ABI calls directly and collects no clocks.

use std::mem::size_of;

use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, DTYPE_C64, DTYPE_C128, DTYPE_F64,
    ExportQuery, NativeCase, NativeContext, PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{decode_shape, owned_literal_inputs, owned_seed};
use crate::worker::{EncodedTensor, RecipeId};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture(dtype: &str, shape: &[usize], bytes: Vec<u8>) -> Fixture {
    let width = crate::fixture::width_of_name(dtype) as isize;
    let mut strides = vec![width; shape.len()];
    for axis in (1..shape.len()).rev() {
        strides[axis - 1] = strides[axis] * shape[axis] as isize;
    }
    Fixture::new(
        vec![StorageBase::typed("input", dtype, (shape.to_vec(), bytes))],
        vec![FixtureTensor::new(
            "input",
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "input".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
}

#[test]
fn prepared_explicit_seed_publishes_native_gradients_and_rejects_bad_cotangents() {
    let fixture = fixture(
        "f64",
        &[2],
        [1f64.to_le_bytes(), 2f64.to_le_bytes()].concat(),
    );

    let owned = owned_literal_inputs(&fixture, 1).unwrap();
    let attributes = crate::contract::NormalizationWords([1, 0, 1e-5f64.to_bits()]).encode();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();

    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::RmsNorm.as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: attributes.as_ptr(),
            attributes_bytes: attributes.len() as u64,
        })
        .unwrap();
    assert_legacy_publication(&case);

    let seed = EncodedTensor::new(
        vec![2],
        [0.5f64.to_le_bytes(), (-2f64).to_le_bytes()].concat(),
    );
    let seeded = owned_seed(&seed, None).unwrap();
    assert_eq!(seeded._bytes[0], seed.bytes());

    for preparation in [
        RunDescriptor::prepare_tracked(),
        RunDescriptor::backward_prepare(),
        RunDescriptor::retained_prepare(),
    ] {
        drop(
            case.run(&preparation.with_seed_descriptor(seeded.descriptors.as_ptr()))
                .unwrap(),
        );

        let (run, gradient) = if preparation == RunDescriptor::prepare_tracked() {
            (RunDescriptor::forward_backward_timed(), 1)
        } else if preparation == RunDescriptor::backward_prepare() {
            (RunDescriptor::backward_timed(), 0)
        } else {
            (RunDescriptor::retained_timed(), 0)
        };

        let result = case.run(&run).unwrap();
        let metadata = result
            .export(ExportQuery {
                ordinal: gradient,
                part: PART_METADATA,
            })
            .unwrap();

        assert_eq!(
            u32::from_le_bytes(metadata[..4].try_into().unwrap()),
            DTYPE_F64
        );
        assert_eq!(decode_shape(&metadata).unwrap(), [2]);
        assert!(
            result
                .export(ExportQuery {
                    ordinal: gradient + 1,
                    part: PART_METADATA
                })
                .is_err()
        );
        assert!(
            result
                .export(ExportQuery {
                    ordinal: gradient,
                    part: PART_VALUES
                })
                .is_err()
        );
    }

    assert_seed_rejections(&case, &seed);
}

fn assert_legacy_publication(case: &NativeCase) {
    // Training primitives already publish leaf gradients without an explicit seed.
    let prepared = case.run(&RunDescriptor::prepare_tracked()).unwrap();
    let metadata = prepared
        .export(ExportQuery {
            ordinal: 0,
            part: PART_METADATA,
        })
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(metadata[..4].try_into().unwrap()),
        DTYPE_F64
    );
    assert_eq!(decode_shape(&metadata).unwrap(), [2]);
    drop(prepared);

    let legacy = case.run(&RunDescriptor::forward_backward_timed()).unwrap();
    let gradient = legacy
        .export(ExportQuery {
            ordinal: 1,
            part: PART_METADATA,
        })
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(gradient[..4].try_into().unwrap()),
        DTYPE_F64
    );
    assert_eq!(decode_shape(&gradient).unwrap(), [2]);
    assert!(
        legacy
            .export(ExportQuery {
                ordinal: 2,
                part: PART_METADATA
            })
            .is_err()
    );
    drop(legacy);
}

fn assert_seed_rejections(case: &NativeCase, seed: &EncodedTensor) {
    let wrong = EncodedTensor::new(vec![1], 1f64.to_le_bytes().to_vec());
    let wrong = owned_seed(&wrong, None).unwrap();
    assert!(
        case.run(
            &RunDescriptor::prepare_tracked().with_seed_descriptor(wrong.descriptors.as_ptr())
        )
        .is_err()
    );

    let wrong = owned_seed(seed, Some(DTYPE_C64)).unwrap();
    assert!(
        case.run(
            &RunDescriptor::prepare_tracked().with_seed_descriptor(wrong.descriptors.as_ptr())
        )
        .is_err()
    );

    let wrong = EncodedTensor::new(
        vec![2],
        [0.5f32.to_le_bytes(), (-2f32).to_le_bytes()].concat(),
    );
    let wrong = owned_seed(&wrong, None).unwrap();
    assert!(
        case.run(
            &RunDescriptor::prepare_tracked().with_seed_descriptor(wrong.descriptors.as_ptr())
        )
        .is_err()
    );
    assert!(
        case.run(&RunDescriptor::prepare_tracked().with_seed_descriptor(std::ptr::null()))
            .is_err()
    );
}

#[test]
fn paired_extrema_prepared_forward_fences_both_values_and_indices() {
    let fixture = fixture(
        "i32",
        &[2, 2],
        [
            2i32.to_le_bytes(),
            3i32.to_le_bytes(),
            1i32.to_le_bytes(),
            7i32.to_le_bytes(),
        ]
        .concat(),
    );

    let owned = owned_literal_inputs(&fixture, 0).unwrap();
    let attributes = train_station::ReduceOptions::new([1], false).encode();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();

    for recipe in [RecipeId::MinDim, RecipeId::MaxDim] {
        let case = context
            .prepare(&CaseDescriptor {
                abi_version: ABI_VERSION,
                struct_size: size_of::<CaseDescriptor>() as u32,
                recipe_id: recipe.as_u32(),
                input_count: owned.descriptors.len() as u32,
                inputs: owned.descriptors.as_ptr(),
                attributes: attributes.as_ptr(),
                attributes_bytes: attributes.len() as u64,
            })
            .unwrap();
        let result = case.run(&RunDescriptor::forward_timed()).unwrap();
        for ordinal in 0..2 {
            let metadata = result
                .export(ExportQuery {
                    ordinal,
                    part: PART_METADATA,
                })
                .unwrap();
            assert_eq!(decode_shape(&metadata).unwrap(), [2]);
        }

        assert!(
            result
                .export(ExportQuery {
                    ordinal: 2,
                    part: PART_METADATA
                })
                .is_err()
        );
    }
}

#[test]
fn complex_preparation_refuses_a_wider_complex_cotangent() {
    let fixture = fixture(
        "c64",
        &[2],
        [
            1f32.to_le_bytes(),
            0f32.to_le_bytes(),
            2f32.to_le_bytes(),
            0f32.to_le_bytes(),
        ]
        .concat(),
    );

    let owned = owned_literal_inputs(&fixture, 1).unwrap();
    let attributes = crate::contract::NormalizationWords([1, 0, 1e-5f64.to_bits()]).encode();
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();

    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::RmsNorm.as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: attributes.as_ptr(),
            attributes_bytes: attributes.len() as u64,
        })
        .unwrap();

    let seed = EncodedTensor::new(
        vec![2],
        [
            0.5f64.to_le_bytes(),
            0f64.to_le_bytes(),
            (-2f64).to_le_bytes(),
            0f64.to_le_bytes(),
        ]
        .concat(),
    );
    let seed = owned_seed(&seed, Some(DTYPE_C128)).unwrap();

    assert!(
        case.run(&RunDescriptor::prepare_tracked().with_seed_descriptor(seed.descriptors.as_ptr()))
            .is_err()
    );
}
