//! Registry facts read through the public catalog API, independent of the ledger.
//!
//! Eager constant and S17.65 allocation/like APIs are not registered operations or kernels. Their
//! typed construction rows form ledger-only entries, with no constructor derivative claim.
//! Numeric cast keeps its existing 17 source cells and six differentiable source cells;
//! S17.68 adds two kernel registrations, without inventing new dtype obligations.

use train_station::{DeviceDomain, DtypeDomain};

use crate::{ValidationError, ValidationErrorKind};

/// One registered operation as the catalog declares it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationFact {
    pub name: String,
    pub version: String,
    /// A derivative registration exists. Nondifferentiable operations register a rule that
    /// declares them so; this does not say the VJP is mathematically defined.
    pub derivative_rule: bool,
    /// The registered rule can record an edge to an input (core accessor
    /// `OperationDescriptor::has_derivative_edges`). A rule with no edges only declares the
    /// operation detached, so it has no derivative to validate.
    pub derivative_edges: bool,
    /// Declared dtype names; `None` means any dtype.
    pub dtypes: Option<Vec<String>>,
    /// Declared device names; `None` means any device.
    pub devices: Option<Vec<String>>,
    pub kernels: usize,
}

/// Everything the generator reads from the catalog.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CatalogFacts {
    operations: Vec<OperationFact>,
    dtypes: Vec<String>,
    devices: Vec<String>,
    kernels: usize,
}

impl CatalogFacts {
    /// Reads the default runtime's frozen catalog. Operations are sorted by name.
    pub fn from_default_runtime() -> Result<Self, ValidationError> {
        let runtime = train_station::default_runtime()
            .map_err(|error| ValidationError::new(ValidationErrorKind::Setup, error.to_string()))?;
        let catalog = runtime.catalog();
        let kernels = catalog.kernels();

        let mut operations: Vec<OperationFact> = catalog
            .operations()
            .iter()
            .map(|operation| OperationFact {
                name: operation.identity().name.to_string(),
                version: operation.identity().version.to_string(),
                derivative_rule: operation.is_differentiable(),
                derivative_edges: operation.has_derivative_edges(),
                dtypes: match operation.domain().dtypes {
                    DtypeDomain::Any => None,
                    DtypeDomain::OneOf(set) => {
                        Some(set.iter().map(|dtype| dtype.name.to_string()).collect())
                    }
                },
                devices: match operation.domain().devices {
                    DeviceDomain::Any => None,
                    DeviceDomain::OneOf(set) => {
                        Some(set.iter().map(|device| device.name().to_string()).collect())
                    }
                },
                kernels: kernels
                    .iter()
                    .filter(|kernel| kernel.operation() == operation.identity())
                    .count(),
            })
            .collect();

        operations.sort_by(|left, right| left.name.cmp(&right.name));

        Ok(Self {
            operations,
            dtypes: catalog
                .dtypes()
                .iter()
                .map(|dtype| dtype.identity().name.to_string())
                .collect(),
            devices: catalog
                .devices()
                .iter()
                .map(|device| device.identity().name().to_string())
                .collect(),
            kernels: kernels.len(),
        })
    }

    /// Facts for tests that plant a catalog.
    pub fn new(
        mut operations: Vec<OperationFact>,
        dtypes: Vec<String>,
        devices: Vec<String>,
    ) -> Self {
        operations.sort_by(|left, right| left.name.cmp(&right.name));
        let kernels = operations.iter().map(|operation| operation.kernels).sum();

        Self {
            operations,
            dtypes,
            devices,
            kernels,
        }
    }

    /// The registered operations, sorted by name.
    #[inline]
    pub fn operations(&self) -> &[OperationFact] {
        &self.operations
    }

    /// The declared dtype names.
    #[inline]
    pub fn dtypes(&self) -> &[String] {
        &self.dtypes
    }

    /// The declared device names.
    #[inline]
    pub fn devices(&self) -> &[String] {
        &self.devices
    }

    /// The total kernel count across all operations.
    #[inline]
    pub const fn kernel_count(&self) -> usize {
        self.kernels
    }

    /// The fact for the operation called `name`, if registered.
    pub fn operation(&self, name: &str) -> Option<&OperationFact> {
        self.operations
            .binary_search_by(|operation| operation.name.as_str().cmp(name))
            .ok()
            .map(|index| &self.operations[index])
    }
}

#[cfg(test)]
mod tests;
