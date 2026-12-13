//! Structural validation of caller-built and decoded fixture identities.
use std::collections::{HashMap, HashSet};

use super::{FIXTURE_FORMAT_VERSION, Fixture, FixtureDtype, FixtureTensor, ViewRecipe};
use crate::{ValidationError, worker::ProtocolLimits};

impl Fixture {
    pub(super) fn validate_with(&self, limits: ProtocolLimits) -> Result<(), ValidationError> {
        if self.version != FIXTURE_FORMAT_VERSION {
            return Err(ValidationError::setup("unsupported fixture version"));
        }
        if self.bases.len() > limits.max_tensor_count()
            || self.tensors.len() > limits.max_tensor_count()
            || self.output_ordinals.len() > limits.max_tensor_count()
        {
            return Err(ValidationError::setup(
                "fixture count exceeds protocol limit",
            ));
        }

        let mut bases = HashSet::new();
        let mut bytes = 0usize;
        for base in &self.bases {
            name(&base.id)?;
            if !bases.insert(base.id.as_str()) {
                return Err(ValidationError::setup("duplicate base id"));
            }
            let Some(dtype) = FixtureDtype::named(&base.dtype) else {
                return Err(ValidationError::setup(
                    "fixture dtype is not one of the thirteen built-in dtypes",
                ));
            };
            if base.device != "cpu" {
                return Err(ValidationError::setup("fixtures require cpu storage"));
            }
            if base.shape.len() > limits.max_rank() {
                return Err(ValidationError::setup("fixture base rank exceeds limit"));
            }

            let width = dtype.width;
            let elements = if base.shape.contains(&0) {
                0
            } else {
                base.shape
                    .iter()
                    .try_fold(1usize, |count, &dim| count.checked_mul(dim))
                    .ok_or_else(|| ValidationError::setup("base shape overflows"))?
            };

            if elements.checked_mul(width) != Some(base.bytes.len()) {
                return Err(ValidationError::setup("base bytes do not match shape"));
            }

            bytes = bytes
                .checked_add(base.bytes.len())
                .ok_or_else(|| ValidationError::setup("fixture byte count overflow"))?;
        }

        if bytes > limits.max_fixture_bytes() {
            return Err(ValidationError::setup("fixture bytes exceed limit"));
        }

        let mut names = HashSet::new();
        let mut leaves: HashMap<&str, &FixtureTensor> = HashMap::new();
        for tensor in &self.tensors {
            name(&tensor.name)?;
            if !names.insert(tensor.name.as_str()) {
                return Err(ValidationError::setup("duplicate tensor name"));
            }
            if !bases.contains(tensor.base_id.as_str()) {
                return Err(ValidationError::setup("unknown base id"));
            }
            if tensor.shape.len() != tensor.byte_strides.len()
                || tensor.shape.len() > limits.max_rank()
            {
                return Err(ValidationError::setup("invalid tensor layout rank"));
            }

            let recipe_rank = match &tensor.view_recipe {
                ViewRecipe::Permute { dims } => dims.len(),
                ViewRecipe::Expand { shape } | ViewRecipe::Reshape { shape } => shape.len(),
                _ => 0,
            };

            if recipe_rank > limits.max_rank() {
                return Err(ValidationError::setup("recipe rank exceeds protocol limit"));
            }

            tensor.view_recipe.identifier()?;
            if let Some(leaf) = &tensor.leaf_id {
                name(leaf)?;
                if let Some(previous) = leaves.insert(leaf, tensor)
                    && previous.base_id != tensor.base_id
                {
                    return Err(ValidationError::setup(
                        "repeated leaf has conflicting storage",
                    ));
                }
            }
        }

        let mut ordinals = HashSet::new();
        for ordinal in &self.output_ordinals {
            if !ordinals.insert(ordinal) {
                return Err(ValidationError::setup("duplicate output ordinal"));
            }
        }

        Ok(())
    }
}

fn name(value: &str) -> Result<(), ValidationError> {
    if value.is_empty() || value.len() > 256 {
        return Err(ValidationError::setup("invalid fixture identifier length"));
    }
    Ok(())
}
