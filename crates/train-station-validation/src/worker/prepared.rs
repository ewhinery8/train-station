//! Worker-owned imported fixture state for one case.

use train_station::Tensor;

use super::{ProtocolLimits, RecipeId};
use crate::correctness::f32_bytes;
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError, ViewRecipe,
};

/// Identity and attributes for [`PreparedCase::from_fixture`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PreparedHeader {
    case_id: String,
    operation_name: String,
    semantic_version: String,
    attributes: Vec<u8>,
}

impl PreparedHeader {
    pub fn new(case_id: impl Into<String>, operation: (&str, &str), attributes: Vec<u8>) -> Self {
        Self {
            case_id: case_id.into(),
            operation_name: operation.0.to_string(),
            semantic_version: operation.1.to_string(),
            attributes,
        }
    }

    #[inline]
    pub fn case_id(&self) -> &str {
        &self.case_id
    }

    #[inline]
    pub fn operation_name(&self) -> &str {
        &self.operation_name
    }

    #[inline]
    pub fn semantic_version(&self) -> &str {
        &self.semantic_version
    }

    #[inline]
    pub fn attributes(&self) -> &[u8] {
        &self.attributes
    }
}

/// Imported tensors and typed callable identity owned until the case completes.
pub struct PreparedCase {
    header: PreparedHeader,
    inputs: Vec<Tensor>,
    leaves: Vec<Option<Tensor>>,
    recipe: Option<RecipeId>,
}

impl PreparedCase {
    pub fn from_fixture(
        header: PreparedHeader,
        fixture: &Fixture,
        limits: ProtocolLimits,
    ) -> Result<Self, ValidationError> {
        let recipe = RecipeId::from_contract(header.operation_name(), header.semantic_version());
        let imported = fixture.import_tracked(limits)?;

        Ok(Self {
            header,
            inputs: imported.inputs,
            leaves: imported.leaves,
            recipe,
        })
    }

    #[inline]
    pub fn case_id(&self) -> &str {
        self.header.case_id()
    }

    #[inline]
    pub fn operation_name(&self) -> &str {
        self.header.operation_name()
    }

    #[inline]
    pub fn semantic_version(&self) -> &str {
        self.header.semantic_version()
    }

    #[inline]
    pub fn attributes(&self) -> &[u8] {
        self.header.attributes()
    }

    #[inline]
    pub fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }

    #[inline]
    pub fn leaves(&self) -> &[Option<Tensor>] {
        &self.leaves
    }

    #[inline]
    pub const fn recipe(&self) -> Option<RecipeId> {
        self.recipe
    }
}

/// Rank-1 `[2]+[2]` add fixture used to exercise isolated workers.
pub fn seed_add_fixture() -> Fixture {
    let left = f32_bytes(&[1.0, 2.0]);
    let right = f32_bytes(&[3.0, 4.0]);
    Fixture::new(
        vec![
            StorageBase::new("left", vec![2], left),
            StorageBase::new("right", vec![2], right),
        ],
        vec![seed_tensor("left", "left"), seed_tensor("right", "right")],
    )
}

fn seed_tensor(name: &str, base_id: &str) -> FixtureTensor {
    FixtureTensor::new(
        name,
        TensorLayout {
            shape: vec![2],
            byte_strides: vec![4],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: base_id.to_string(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    )
}
