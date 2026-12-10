use std::mem::size_of;
use std::ptr;
use std::sync::{Arc, Barrier};

use super::super::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, DTYPE_F32, NativeContext, RunDescriptor,
    TensorDescriptor,
};
use crate::worker::RecipeId;
use crate::{ValidationError, ValidationErrorKind};

struct Packed {
    shape: Vec<i64>,
    strides: Vec<i64>,
    bytes: Vec<u8>,
}

fn packed(shape: &[i64], value: f32) -> Packed {
    let count = if shape.is_empty() {
        1
    } else {
        shape.iter().product::<i64>().max(0) as usize
    };

    let mut strides = vec![4i64; shape.len()];
    let mut step = 4i64;
    for axis in (0..shape.len()).rev() {
        strides[axis] = step;
        step *= shape[axis];
    }

    Packed {
        shape: shape.to_vec(),
        strides,
        bytes: value.to_le_bytes().repeat(count),
    }
}

fn run(recipe: RecipeId, inputs: &[Packed], attributes: &[u8]) -> Result<(), ValidationError> {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu())?;
    let mut descriptors = Vec::with_capacity(inputs.len());
    for (index, tensor) in inputs.iter().enumerate() {
        descriptors.push(TensorDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<TensorDescriptor>() as u32,
            dtype: DTYPE_F32,
            rank: tensor.shape.len() as u32,
            shape: tensor.shape.as_ptr(),
            byte_strides: tensor.strides.as_ptr(),
            byte_offset: 0,
            storage: tensor.bytes.as_ptr(),
            storage_bytes: tensor.bytes.len() as u64,
            requires_grad: 0,
            storage_key: (index as u32).saturating_add(1),
            leaf_key: 0,
            view_kind: 0,
            base_rank: tensor.shape.len() as u32,
            base_shape: if tensor.shape.is_empty() {
                ptr::null()
            } else {
                tensor.shape.as_ptr()
            },
        });
    }

    let case = CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: recipe.as_u32(),
        input_count: descriptors.len() as u32,
        inputs: if descriptors.is_empty() {
            ptr::null()
        } else {
            descriptors.as_ptr()
        },
        attributes: if attributes.is_empty() {
            ptr::null()
        } else {
            attributes.as_ptr()
        },
        attributes_bytes: attributes.len() as u64,
    };

    context.prepare(&case)?.run(&RunDescriptor::forward())?;
    Ok(())
}

fn kind_of(error: &ValidationError) -> (ValidationErrorKind, Option<train_station::ErrorKind>) {
    (error.kind(), error.operation_kind())
}

#[test]
fn native_linear_bias_failures_keep_shape_kind() {
    let shape = train_station::ErrorKind::Shape;
    for operands in [
        vec![
            packed(&[2, 3], 1.0),
            packed(&[4, 3], 1.0),
            packed(&[2], 1.0),
        ],
        vec![packed(&[2, 3], 1.0), packed(&[3], 1.0), packed(&[1], 1.0)],
        vec![packed(&[2, 0], 1.0), packed(&[0], 1.0), packed(&[], -0.0)],
    ] {
        let error = run(RecipeId::Linear, &operands, &[]).expect_err("invalid linear bias form");
        assert_eq!(
            kind_of(&error),
            (ValidationErrorKind::Operation, Some(shape))
        );
    }

    for bias in [&[][..], &[1], &[4], &[2, 4]] {
        run(
            RecipeId::Linear,
            &[
                packed(&[2, 3], 1.0),
                packed(&[4, 3], 1.0),
                packed(bias, 1.0),
            ],
            &[],
        )
        .expect("valid linear bias form");
    }

    run(
        RecipeId::Linear,
        &[packed(&[0], 1.0), packed(&[0], 1.0), packed(&[], -0.0)],
        &[],
    )
    .expect("rank-1 empty contraction with scalar bias");
}

#[test]
fn native_failures_keep_distinct_kinds() {
    let shape = train_station::ErrorKind::Shape;
    let rank = run(RecipeId::Matmul, &[packed(&[], 1.0), packed(&[], 1.0)], &[])
        .expect_err("scalar matmul");
    assert_eq!(
        kind_of(&rank),
        (ValidationErrorKind::Operation, Some(shape))
    );

    let contracted = run(
        RecipeId::Matmul,
        &[packed(&[2, 3], 1.0), packed(&[2, 4], 1.0)],
        &[],
    )
    .expect_err("k mismatch");
    assert_eq!(
        kind_of(&contracted),
        (ValidationErrorKind::Operation, Some(shape))
    );

    let broadcast =
        run(RecipeId::Add, &[packed(&[2], 1.0), packed(&[3], 1.0)], &[]).expect_err("broadcast");
    assert_eq!(
        kind_of(&broadcast),
        (ValidationErrorKind::Operation, Some(shape))
    );

    let options = train_station::NormOptions::new(f32::INFINITY, Some(Box::new([0])), false);
    let domain = run(RecipeId::Norm, &[packed(&[0, 0], 0.0)], &options.encode())
        .expect_err("empty norm without an identity");
    assert_eq!(
        kind_of(&domain),
        (
            ValidationErrorKind::Operation,
            Some(train_station::ErrorKind::Execution)
        )
    );

    let allocation = run(RecipeId::AllocationThrow, &[], &[]).expect_err("alloc");
    assert_eq!(
        kind_of(&allocation),
        (
            ValidationErrorKind::Operation,
            Some(train_station::ErrorKind::Allocation)
        )
    );

    let setup = run(RecipeId::Add, &[], &[]).expect_err("missing inputs");
    assert_eq!(kind_of(&setup), (ValidationErrorKind::Setup, None));

    let unclassified = run(RecipeId::UnclassifiedThrow, &[], &[]).expect_err("unset kind");
    assert_eq!(kind_of(&unclassified), (ValidationErrorKind::Process, None));
    assert!(unclassified.message().contains("unclassified"));
    assert_ne!(unclassified.operation_kind(), Some(shape));
}

#[test]
fn concurrent_timed_and_domain_calls_keep_error_kinds_thread_local() {
    const ROUNDS: usize = 128;
    let barrier = Arc::new(Barrier::new(2));
    let timed_barrier = std::sync::Arc::clone(&barrier);

    let timed = std::thread::spawn(move || {
        let input = packed(&[65_536], 2.0);

        let descriptor = TensorDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<TensorDescriptor>() as u32,
            dtype: DTYPE_F32,
            rank: 1,
            shape: input.shape.as_ptr(),
            byte_strides: input.strides.as_ptr(),
            byte_offset: 0,
            storage: input.bytes.as_ptr(),
            storage_bytes: input.bytes.len() as u64,
            requires_grad: 1,
            storage_key: 1,
            leaf_key: 1,
            view_kind: 0,
            base_rank: 1,
            base_shape: input.shape.as_ptr(),
        };

        let case = CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::Log.as_u32(),
            input_count: 1,
            inputs: &raw const descriptor,
            attributes: ptr::null(),
            attributes_bytes: 0,
        };

        let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
        let prepared = context.prepare(&case).unwrap();
        prepared.run(&RunDescriptor::prepare_tracked()).unwrap();

        let mut errors = Vec::new();
        for _ in 0..ROUNDS {
            timed_barrier.wait();
            if let Err(error) = prepared.run(&RunDescriptor::forward_backward_timed()) {
                errors.push(error);
            }
            timed_barrier.wait();
        }

        errors
    });

    let checked_barrier = barrier;
    let checked = std::thread::spawn(move || {
        let mut unexpected = Vec::new();
        let inputs = [packed(&[0, 0], 0.0)];
        let attributes =
            train_station::NormOptions::new(f32::INFINITY, Some(Box::new([0])), false).encode();

        for _ in 0..ROUNDS {
            checked_barrier.wait();
            let result = run(RecipeId::Norm, &inputs, &attributes);
            match result {
                Err(error)
                    if kind_of(&error)
                        == (
                            ValidationErrorKind::Operation,
                            Some(train_station::ErrorKind::Execution),
                        ) => {}
                other => unexpected.push(format!("{other:?}")),
            }
            checked_barrier.wait();
        }

        unexpected
    });

    assert!(timed.join().unwrap().is_empty());
    assert!(checked.join().unwrap().is_empty());
}
