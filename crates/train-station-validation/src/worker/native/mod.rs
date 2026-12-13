//! Native recipe invocation through the C ABI lifetime wrappers.

use std::mem::size_of;

use super::ffi::{
    ABI_VERSION, CaseDescriptor, DTYPE_BOOL, DTYPE_F32, DTYPE_F64, DTYPE_I64, ExportQuery,
    NativeContext, NativeResult, PART_METADATA, PART_VALUES, RunDescriptor, TensorDescriptor,
};
use super::wire::EncodedTensor;
use super::{CaseRequest, PreparedCase, PreparedHeader, ProtocolLimits, WorkerOutcome};
use crate::fixture::FixtureDtype;
use crate::{Fixture, ValidationError, ValidationErrorKind};

// The shim header and the fixture table state the same dtype codes.
const _: () = {
    use super::ffi::{
        DTYPE_BF16, DTYPE_C64, DTYPE_C128, DTYPE_F16, DTYPE_I8, DTYPE_I16, DTYPE_I32, DTYPE_I128,
        DTYPE_U8, DTYPE_U16, DTYPE_U32, DTYPE_U64, DTYPE_U128,
    };
    let codes = [
        DTYPE_F32, DTYPE_BOOL, DTYPE_I64, DTYPE_F64, DTYPE_I8, DTYPE_U8, DTYPE_I16, DTYPE_U16,
        DTYPE_I32, DTYPE_U32, DTYPE_U64, DTYPE_I128, DTYPE_U128, DTYPE_F16, DTYPE_BF16, DTYPE_C64,
        DTYPE_C128,
    ];

    let mut index = 0;
    while index < codes.len() {
        assert!(codes[index] as usize == index + 1);
        index += 1;
    }
};

pub fn run_seed_case(
    request: &CaseRequest,
    limits: ProtocolLimits,
) -> Result<WorkerOutcome, ValidationError> {
    let fixture = Fixture::decode_with(request.fixture(), limits)?;

    let prepared = PreparedCase::from_fixture(
        PreparedHeader::new(
            request.case_id(),
            (request.operation_name(), request.semantic_version()),
            request.attributes().to_vec(),
        ),
        &fixture,
        limits,
    )?;

    native_run(&fixture, &prepared, request)
}

mod select;
pub(super) use select::owned_selected;

mod uniform;
#[cfg(test)]
pub(super) use uniform::owned_ones;
pub(super) use uniform::{
    owned_complex_inputs, owned_half_inputs, owned_integer_inputs, owned_ones_of,
};

#[derive(Clone, Copy)]
pub(super) struct ShapePair {
    pub(super) left: (u8, [u32; 3]),
    pub(super) right: (u8, [u32; 3]),
}

pub(super) fn matmul_flops(pair: &ShapePair) -> u64 {
    let left = shape_dims(pair.left.0, pair.left.1);
    let right = shape_dims(pair.right.0, pair.right.1);

    if left.len() < 2 || right.len() < 2 {
        return 0;
    }

    let rows = left[left.len() - 2] as u64;
    let depth = left[left.len() - 1] as u64;
    let cols = right[right.len() - 1] as u64;

    rows.saturating_mul(cols)
        .saturating_mul(depth)
        .saturating_mul(2)
}

fn shape_dims(rank: u8, dims: [u32; 3]) -> Vec<u32> {
    let rank = usize::from(rank.max(1)).min(3);
    dims.into_iter().take(rank).collect()
}

fn native_run(
    fixture: &Fixture,
    prepared: &PreparedCase,
    request: &CaseRequest,
) -> Result<WorkerOutcome, ValidationError> {
    let recipe = prepared.recipe().ok_or_else(|| {
        ValidationError::new(ValidationErrorKind::Setup, "no native recipe for operation")
    })?;
    let attributes = copy_attributes(prepared.operation_name(), prepared.attributes());
    let configuration = super::native_device::configuration(request, None);
    let context = NativeContext::create(&configuration)?;
    let owned = owned_inputs(fixture)?;

    let case_desc = CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: recipe.as_u32(),
        input_count: owned.descriptors.len() as u32,
        inputs: owned.descriptors.as_ptr(),
        attributes: attributes.as_ptr(),
        attributes_bytes: attributes.len() as u64,
    };
    let case = context.prepare(&case_desc)?;

    let mut seed_owned = None;
    let run = if request.run_kind() == super::RunKind::Vjp {
        let seed = request.seed().ok_or_else(|| {
            ValidationError::new(ValidationErrorKind::Setup, "vjp request missing seed")
        })?;

        // C64 and F64 share a width. Observe the actual output dtype for complex,
        // mixed promotion and cast recipes instead of guessing from a source or seed bytes.
        // This probe is correctness-only; native timed preparation uses ones_like(output).
        let complex = if recipe == super::RecipeId::Cast
            || seed.bytes().is_empty()
            || fixture
                .bases()
                .iter()
                .any(|base| matches!(base.dtype(), "c64" | "c128"))
        {
            let probe = case.run(&RunDescriptor::forward())?;
            let metadata = probe.export(ExportQuery {
                ordinal: 0,
                part: PART_METADATA,
            })?;
            let code = metadata
                .get(..4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("dtype metadata")));
            code.filter(|&code| {
                // An empty seed carries no width: it takes the output's dtype, real or complex.
                seed.bytes().is_empty()
                    || matches!(code, super::ffi::DTYPE_C64 | super::ffi::DTYPE_C128)
            })
        } else {
            None
        };

        let built = owned_seed(seed, complex)?;
        let desc = RunDescriptor::vjp(built.descriptors.as_ptr(), 1);
        seed_owned = Some(built);
        desc
    } else {
        RunDescriptor::forward()
    };
    let _keep = seed_owned;
    let result = case.run(&run)?;

    // The recipe publishes its forward outputs first (two for the paired extrema), then one
    // gradient slot per input; only the first output is differentiated.
    let output_count = recipe.output_count();
    let mut outputs = Vec::with_capacity(output_count);

    for ordinal in 0..output_count {
        let (shape, values) = export_tensor(&result, ordinal as u32)?;
        outputs.push(EncodedTensor::new(shape, values));
    }

    if request.run_kind() != super::RunKind::Vjp {
        return Ok(WorkerOutcome::Outputs(outputs));
    }

    let mut grads = Vec::with_capacity(fixture.tensors().len());
    for index in 0..fixture.tensors().len() {
        grads.push(export_optional(&result, (output_count + index) as u32)?);
    }

    Ok(WorkerOutcome::Checked {
        outputs,
        grads,
        paths: Vec::new(),
    })
}

/// The shared Copy recipe distinguishes the public destination-aware call from materializers.
pub(super) fn copy_attributes<'a>(operation: &str, attributes: &'a [u8]) -> &'a [u8] {
    if operation == "copy" && attributes.is_empty() {
        &[1]
    } else {
        attributes
    }
}

#[derive(Default)]
pub(super) struct OwnedInputs {
    pub(super) _shapes: Vec<Vec<i64>>,
    pub(super) _strides: Vec<Vec<i64>>,
    pub(super) _bytes: Vec<Vec<u8>>,
    pub(super) _base_shapes: Vec<Vec<i64>>,
    pub(super) descriptors: Vec<TensorDescriptor>,
}

impl OwnedInputs {
    /// Replace unit F32 leaves before native import, preserving descriptor pointers.
    pub(super) fn set_value_pattern(&mut self, pattern: super::TimingPattern) {
        if !pattern.has_value_pattern() {
            return;
        }

        for (operand_index, bytes) in self._bytes.iter_mut().enumerate() {
            let dtype = self.descriptors[operand_index].dtype;

            if matches!(dtype, super::ffi::DTYPE_C64 | super::ffi::DTYPE_C128) {
                let width = if dtype == super::ffi::DTYPE_C64 {
                    8
                } else {
                    16
                };

                for (index, value) in bytes.chunks_exact_mut(width).enumerate() {
                    let number = pattern.input_value(operand_index, index);
                    let imaginary = number * 0.25 - 0.125;

                    if width == 8 {
                        value[..4].copy_from_slice(&number.to_le_bytes());
                        value[4..].copy_from_slice(&imaginary.to_le_bytes());
                    } else {
                        value[..8].copy_from_slice(&f64::from(number).to_le_bytes());
                        value[8..].copy_from_slice(&f64::from(imaginary).to_le_bytes());
                    }
                }

                continue;
            } else if matches!(dtype, super::ffi::DTYPE_F16 | super::ffi::DTYPE_BF16) {
                for (index, value) in bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let number = pattern.input_value(operand_index, index);
                    let bits = if dtype == super::ffi::DTYPE_F16 {
                        train_station::F16::from_f32(number).0
                    } else {
                        train_station::Bf16::from_f32(number).0
                    };
                    value.copy_from_slice(&bits.to_le_bytes());
                }

                continue;
            }

            for (index, value) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                value.copy_from_slice(&pattern.input_value(operand_index, index).to_le_bytes());
            }
        }
    }
}

pub(super) fn owned_inputs(fixture: &Fixture) -> Result<OwnedInputs, ValidationError> {
    let mut shapes: Vec<Vec<i64>> = Vec::new();
    let mut strides: Vec<Vec<i64>> = Vec::new();
    let mut bytes: Vec<Vec<u8>> = Vec::new();
    let mut dtypes: Vec<u32> = Vec::new();
    let mut storage_keys: Vec<u32> = Vec::new();
    let mut leaf_keys: Vec<u32> = Vec::new();
    let mut requires: Vec<u32> = Vec::new();
    let mut base_shapes: Vec<Vec<i64>> = Vec::new();
    let mut base_slot: std::collections::HashMap<&str, (usize, u32)> =
        std::collections::HashMap::new();
    let mut leaf_index: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut next_leaf = 1u32;

    for tensor in fixture.tensors() {
        let base = fixture
            .bases()
            .iter()
            .find(|item| item.id() == tensor.base_id())
            .ok_or_else(|| {
                ValidationError::new(ValidationErrorKind::Setup, "unknown fixture base")
            })?;

        let dtype = FixtureDtype::named(base.dtype())
            .ok_or_else(|| {
                ValidationError::new(ValidationErrorKind::Setup, "unsupported fixture dtype")
            })?
            .code;

        let storage_key = if let Some(&(_, key)) = base_slot.get(tensor.base_id()) {
            key
        } else {
            let key = (bytes.len() as u32).saturating_add(1);
            base_slot.insert(tensor.base_id(), (bytes.len(), key));
            bytes.push(base.bytes().to_vec());
            key
        };

        let leaf_key = match tensor.leaf_id() {
            Some(id) => *leaf_index.entry(id).or_insert_with(|| {
                let key = next_leaf;
                next_leaf = next_leaf.saturating_add(1);
                key
            }),
            None => 0,
        };

        shapes.push(
            tensor
                .shape()
                .iter()
                .map(|dim| i64::try_from(*dim).unwrap_or(i64::MAX))
                .collect(),
        );
        strides.push(
            tensor
                .byte_strides()
                .iter()
                .map(|dim| i64::try_from(*dim).unwrap_or(i64::MAX))
                .collect(),
        );

        dtypes.push(dtype);
        storage_keys.push(storage_key);
        leaf_keys.push(leaf_key);
        requires.push(u32::from(tensor.leaf_id().is_some()));
        base_shapes.push(
            base.shape()
                .iter()
                .map(|dim| i64::try_from(*dim).unwrap_or(i64::MAX))
                .collect(),
        );
    }

    let mut descriptors = Vec::new();
    for index in 0..fixture.tensors().len() {
        let tensor = &fixture.tensors()[index];
        let (storage_slot, _) = *base_slot.get(tensor.base_id()).ok_or_else(|| {
            ValidationError::new(ValidationErrorKind::Setup, "unknown fixture base")
        })?;

        descriptors.push(TensorDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<TensorDescriptor>() as u32,
            dtype: dtypes[index],
            rank: tensor.shape().len() as u32,
            shape: shapes[index].as_ptr(),
            byte_strides: strides[index].as_ptr(),
            byte_offset: tensor.byte_offset() as u64,
            storage: bytes[storage_slot].as_ptr(),
            storage_bytes: bytes[storage_slot].len() as u64,
            requires_grad: requires[index],
            storage_key: storage_keys[index],
            leaf_key: leaf_keys[index],
            view_kind: u32::from(matches!(
                tensor.view_recipe(),
                crate::ViewRecipe::Expand { .. }
            )),
            base_rank: base_shapes[index].len() as u32,
            base_shape: base_shape_ptr(&base_shapes[index]),
        });
    }

    Ok(OwnedInputs {
        _shapes: shapes,
        _strides: strides,
        _bytes: bytes,
        _base_shapes: base_shapes,
        descriptors,
    })
}

fn export_tensor(
    result: &NativeResult,
    ordinal: u32,
) -> Result<(Vec<u64>, Vec<u8>), ValidationError> {
    let values = result.export(ExportQuery {
        ordinal,
        part: PART_VALUES,
    })?;
    let meta = result.export(ExportQuery {
        ordinal,
        part: PART_METADATA,
    })?;
    Ok((decode_shape(&meta)?, values))
}

fn export_optional(
    result: &NativeResult,
    ordinal: u32,
) -> Result<super::GradSlot, ValidationError> {
    let meta = result.export(ExportQuery {
        ordinal,
        part: PART_METADATA,
    })?;

    if meta.len() >= 4 {
        let dtype = u32::from_le_bytes(meta[0..4].try_into().expect("dtype"));
        if dtype == 0 {
            return Ok(super::GradSlot::Unused);
        }
    }

    let values = result.export(ExportQuery {
        ordinal,
        part: PART_VALUES,
    })?;

    Ok(super::GradSlot::Defined(EncodedTensor::new(
        decode_shape(&meta)?,
        values,
    )))
}

mod tensor;
use tensor::base_shape_ptr;
pub(in crate::worker) use tensor::owned_seed;
pub(super) use tensor::{
    decode_shape, owned_convolution_inputs, owned_literal_inputs, owned_optimizer,
    owned_published_inputs, owned_structured, owned_training,
};

#[cfg(test)]
mod tests;
