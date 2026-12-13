//! The catalog of installed operation contracts: checked install and lookup by name and version.

use crate::contract::{OperationContract, ValidationOperation};
use crate::{ValidationError, ValidationErrorKind};

/// Installed V1 metadata contracts; typed candidates are called through their authoring trait.
#[derive(Clone, Debug, Default)]
pub struct ValidationCatalog {
    contracts: Vec<OperationContract>,
}

impl ValidationCatalog {
    /// An empty catalog.
    #[inline]
    pub const fn new() -> Self {
        Self {
            contracts: Vec::new(),
        }
    }

    /// Installs the contract of `V`, refusing an incomplete or duplicate contract.
    pub fn install<V: ValidationOperation>(&mut self) -> Result<(), ValidationError> {
        let contract = V::contract();

        if contract.name().is_empty()
            || contract.semantic_version().is_empty()
            || contract.shape_grammar_id().is_empty()
            || contract.dtype_names().is_empty()
            || contract.device_names().is_empty()
            || contract
                .dtype_names()
                .iter()
                .chain(contract.device_names())
                .any(|name| name.is_empty())
        {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "incomplete operation contract",
            ));
        }

        if self.contracts.iter().any(|installed| {
            installed.name() == contract.name()
                && installed.semantic_version() == contract.semantic_version()
        }) {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "duplicate operation contract",
            ));
        }

        self.contracts.push(contract);
        Ok(())
    }

    /// The installed contracts in install order.
    #[inline]
    pub fn contracts(&self) -> &[OperationContract] {
        &self.contracts
    }

    /// The contract installed under `name` and `semantic_version`, if any.
    #[inline]
    pub fn get(&self, name: &str, semantic_version: &str) -> Option<&OperationContract> {
        self.contracts.iter().find(|contract| {
            contract.name() == name && contract.semantic_version() == semantic_version
        })
    }
}

#[cfg(test)]
mod tests;
