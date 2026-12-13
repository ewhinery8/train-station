//! Canonical fixture bytes, view recipes, and storage/leaf identity.

mod codec;
mod dtype;
mod import;
mod recipe;
#[cfg(test)]
mod tests;
mod validate;

use std::collections::HashMap;

use train_station::Tensor;

use codec::{decode_fixture, encode_fixture};
#[cfg(all(test, feature = "libtorch-reference"))]
pub(crate) use dtype::FIXTURE_DTYPES;
pub(crate) use dtype::{FixtureDtype, width_of_name};
pub(crate) use import::apply_recipe;
use import::{check_layout, import_tensor, tensor_from_base};
pub use recipe::ViewRecipe;

use crate::worker::ProtocolLimits;
use crate::{ValidationError, ValidationErrorKind};

pub const FIXTURE_FORMAT_VERSION: &str = "1.0.0";
const MAGIC: &[u8; 4] = b"TSFX";
const FORMAT_VERSION: u16 = 1;

/// One base-storage buffer shared by views and aliases.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StorageBase {
    id: String,
    dtype: String,
    device: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl StorageBase {
    pub fn new(id: impl Into<String>, shape: Vec<usize>, bytes: Vec<u8>) -> Self {
        Self::typed(id, "f32", (shape, bytes))
    }

    pub fn typed(
        id: impl Into<String>,
        dtype: impl Into<String>,
        body: (Vec<usize>, Vec<u8>),
    ) -> Self {
        let (shape, bytes) = body;
        Self {
            id: id.into(),
            dtype: dtype.into(),
            device: "cpu".to_string(),
            shape,
            bytes,
        }
    }

    #[inline]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[inline]
    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    #[inline]
    pub fn device(&self) -> &str {
        &self.device
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// One logical tensor in a fixture: layout, identities, and view recipe.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FixtureTensor {
    name: String,
    shape: Vec<usize>,
    byte_strides: Vec<isize>,
    byte_offset: usize,
    base_id: String,
    leaf_id: Option<String>,
    view_recipe: ViewRecipe,
}

impl FixtureTensor {
    pub fn new(name: impl Into<String>, layout: TensorLayout, identity: TensorIdentity) -> Self {
        Self {
            name: name.into(),
            shape: layout.shape,
            byte_strides: layout.byte_strides,
            byte_offset: layout.byte_offset,
            base_id: identity.base_id,
            leaf_id: identity.leaf_id,
            view_recipe: identity.view_recipe,
        }
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[inline]
    pub fn byte_strides(&self) -> &[isize] {
        &self.byte_strides
    }

    #[inline]
    pub const fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    #[inline]
    pub fn base_id(&self) -> &str {
        &self.base_id
    }

    #[inline]
    pub fn leaf_id(&self) -> Option<&str> {
        self.leaf_id.as_deref()
    }

    #[inline]
    pub const fn view_recipe(&self) -> &ViewRecipe {
        &self.view_recipe
    }
}

/// Shape, strides, and offset for [`FixtureTensor::new`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorLayout {
    pub shape: Vec<usize>,
    pub byte_strides: Vec<isize>,
    pub byte_offset: usize,
}

/// Storage, leaf, and recipe for [`FixtureTensor::new`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorIdentity {
    pub base_id: String,
    pub leaf_id: Option<String>,
    pub view_recipe: ViewRecipe,
}

/// Persisted inputs: base bytes, view recipes, and separate storage/leaf ids.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Fixture {
    version: String,
    bases: Vec<StorageBase>,
    tensors: Vec<FixtureTensor>,
    output_ordinals: Vec<u32>,
    generation_seed: Option<u64>,
}

impl Fixture {
    pub fn new(bases: Vec<StorageBase>, tensors: Vec<FixtureTensor>) -> Self {
        Self {
            version: FIXTURE_FORMAT_VERSION.to_string(),
            bases,
            tensors,
            output_ordinals: vec![0],
            generation_seed: None,
        }
    }

    #[inline]
    pub fn version(&self) -> &str {
        &self.version
    }

    #[inline]
    pub fn bases(&self) -> &[StorageBase] {
        &self.bases
    }

    #[inline]
    pub fn tensors(&self) -> &[FixtureTensor] {
        &self.tensors
    }

    #[inline]
    pub fn output_ordinals(&self) -> &[u32] {
        &self.output_ordinals
    }

    #[inline]
    pub const fn generation_seed(&self) -> Option<u64> {
        self.generation_seed
    }

    /// Reverse the last axis of tensor `tensor` through `Tensor::index`: the same
    /// storage, a negative byte stride and the offset of the last element. The
    /// tensor must be a plain identity view.
    pub fn with_reversed_last_axis(mut self, tensor: usize) -> Self {
        if let Some(descriptor) = self.tensors.get_mut(tensor)
            && matches!(descriptor.view_recipe, ViewRecipe::Identity)
            && let Some(dim) = descriptor.shape.len().checked_sub(1)
            && descriptor.shape[dim] > 0
        {
            let stride = descriptor.byte_strides[dim];
            descriptor.byte_offset = descriptor
                .byte_offset
                .wrapping_add_signed(stride * (descriptor.shape[dim] as isize - 1));
            descriptor.byte_strides[dim] = -stride;
            descriptor.view_recipe = ViewRecipe::Reverse { dim };
        }

        self
    }

    #[inline]
    pub fn with_output_ordinals(mut self, output_ordinals: Vec<u32>) -> Self {
        self.output_ordinals = output_ordinals;
        self
    }

    #[inline]
    pub const fn with_generation_seed(mut self, generation_seed: Option<u64>) -> Self {
        self.generation_seed = generation_seed;
        self
    }

    pub fn encode(&self) -> Result<Vec<u8>, ValidationError> {
        self.encode_with(ProtocolLimits::DEFAULT)
    }

    pub fn encode_with(&self, limits: ProtocolLimits) -> Result<Vec<u8>, ValidationError> {
        encode_fixture(self, limits)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        Self::decode_with(bytes, ProtocolLimits::DEFAULT)
    }

    pub fn decode_with(bytes: &[u8], limits: ProtocolLimits) -> Result<Self, ValidationError> {
        decode_fixture(bytes, limits)
    }

    /// Import aliases through Tensor views of shared bases, not contiguous copies.
    pub fn import(&self) -> Result<Vec<Tensor>, ValidationError> {
        Ok(self.import_tracked(ProtocolLimits::DEFAULT)?.inputs)
    }

    pub fn import_with(&self, limits: ProtocolLimits) -> Result<Vec<Tensor>, ValidationError> {
        Ok(self.import_tracked(limits)?.inputs)
    }

    /// Inputs are views. `leaves[i]` is the storage leaf when that input carries one.
    pub(crate) fn import_tracked(
        &self,
        limits: ProtocolLimits,
    ) -> Result<TrackedImport, ValidationError> {
        self.validate_with(limits)?;

        let mut bases = HashMap::new();
        for base in &self.bases {
            bases.insert(base.id.clone(), tensor_from_base(base)?);
        }

        let mut leaves: HashMap<String, Tensor> = HashMap::new();
        let mut base_leaves: HashMap<String, Tensor> = HashMap::new();
        for descriptor in &self.tensors {
            if matches!(descriptor.view_recipe(), ViewRecipe::Identity)
                && let Some(leaf_id) = descriptor.leaf_id()
                && !leaves.contains_key(leaf_id)
            {
                let tensor = import_tensor(descriptor, (&bases, &base_leaves), &mut leaves)?;
                base_leaves.insert(descriptor.base_id().to_string(), tensor);
            }
        }

        let mut inputs = Vec::with_capacity(self.tensors.len());
        let mut aligned = Vec::with_capacity(self.tensors.len());
        for descriptor in &self.tensors {
            let tensor = import_tensor(descriptor, (&bases, &base_leaves), &mut leaves)?;
            check_layout(&tensor, descriptor)?;
            aligned.push(descriptor.leaf_id().and_then(|id| leaves.get(id).cloned()));
            inputs.push(tensor);
        }

        Ok(TrackedImport {
            inputs,
            leaves: aligned,
        })
    }
}

/// Views plus the storage leaf each graded input reads after a reverse-mode pass.
pub(crate) struct TrackedImport {
    pub inputs: Vec<Tensor>,
    pub leaves: Vec<Option<Tensor>>,
}

fn tensor_setup(error: train_station::TensorError) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Setup, error.to_string())
}
