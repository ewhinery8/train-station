//! Detached allocation helper contracts; native empty recipes overwrite before exporting.
use train_station::Tensor;

use crate::ValidationError;
use crate::contract::{ConstructionWords, OperationContract, ValidationOperation};
use crate::correctness::{AllocationScenario, allocation_contract};

macro_rules! allocation_adapter {
    ($adapter:ident, $family:literal) => {
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $adapter;

        impl ValidationOperation for $adapter {
            type Attributes = ConstructionWords;

            fn contract() -> OperationContract {
                allocation_contract($family)
            }

            fn candidate(
                attributes: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                AllocationScenario::decode($family, &attributes.encode())?.candidate(inputs)
            }
        }
    };
}

allocation_adapter!(EmptyValidation, "empty");
allocation_adapter!(EmptyLikeValidation, "empty_like");
allocation_adapter!(ZerosLikeValidation, "zeros_like");
allocation_adapter!(OnesLikeValidation, "ones_like");
allocation_adapter!(FullLikeValidation, "full_like");
