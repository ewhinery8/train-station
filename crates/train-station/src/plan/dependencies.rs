//! Explicit selective-catalog dependency declarations.
use std::any::TypeId;
use std::collections::{HashMap, HashSet};

use crate::operation::{Operation, OperationIdentity};
use crate::runtime::Catalog;
use crate::{RuntimeBuilder, TensorError};

/// Supported derivative demand for an explicitly selective catalog.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum GradientSupport {
    /// Retain the supported derivative dependency closure.
    #[default]
    Full,
    /// Reject gradient recording and retain only forward dependencies.
    None,
}

/// Complete direct operation dependencies, recursively checked at freeze.
/// Includes shape, view, materialization, reduction, and fallback operations.
/// Declaring no dependencies explicitly asserts a self-contained implementation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DependencyDeclaration {
    /// Operations reachable through forward inference, discovery and execution.
    pub forward: &'static [OperationIdentity],
    /// Full supported VJP closure; omitted only with GradientSupport::None.
    pub derivative: &'static [OperationIdentity],
}

impl DependencyDeclaration {
    /// Declaration for an implementation with no operation dependencies.
    pub const NONE: Self = Self {
        forward: &[],
        derivative: &[],
    };
}

impl RuntimeBuilder {
    /// Requires an explicit, complete dependency declaration for every installed operation.
    ///
    /// Unknown closures are rejected when the catalog is frozen. Default catalogs retain
    /// their full provider.
    #[inline]
    pub fn selective(mut self, gradients: GradientSupport) -> Self {
        self.selective_gradients = Some(gradients);
        self
    }

    /// Declares the complete dependency edges of one registered typed operation.
    ///
    /// The named dependencies and their closure are checked when the catalog is frozen.
    /// Completeness itself is the author's semantic contract.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`](crate::ErrorKind::Catalog) if the operation is not installed or
    /// already has a declaration.
    ///
    /// # Safety
    ///
    /// The declaration must include every operation reachable through forward, discovery,
    /// fallback and supported derivatives, including indirect helper calls. The library
    /// checks named edges but cannot inspect arbitrary Rust extension code. An incomplete
    /// declaration violates failure and publication order.
    pub unsafe fn register_dependencies<O: Operation>(
        &mut self,
        declaration: DependencyDeclaration,
    ) -> Result<(), TensorError> {
        let operation = self
            .operations
            .iter()
            .find(|operation| operation.operation_type() == TypeId::of::<O>())
            .ok_or_else(|| TensorError::catalog("dependency operation is not installed"))?;

        if self.dependencies.contains_key(&operation.identity()) {
            return Err(TensorError::catalog("duplicate dependency declaration"));
        }

        self.dependencies.insert(operation.identity(), declaration);
        Ok(())
    }
}

impl Catalog {
    #[inline]
    /// Derivative demand supported by this frozen catalog.
    pub const fn gradient_support(&self) -> GradientSupport {
        self.gradient_support
    }
}

pub(crate) fn validate_dependencies(builder: &RuntimeBuilder) -> Result<(), TensorError> {
    let gradients = builder.selective_gradients.unwrap_or_default();

    if builder.selective_gradients == Some(GradientSupport::Full) && !builder.builtin_complete {
        return Err(TensorError::catalog(
            "full-gradient selective catalogs conservatively require the complete built-in provider",
        ));
    }

    let installed: HashSet<_> = builder
        .operations
        .iter()
        .map(|operation| operation.identity())
        .collect();
    let with_kernels: HashSet<_> = builder
        .kernels
        .iter()
        .map(|kernel| kernel.operation())
        .collect();

    // Every installed vertex is checked once, so cycles terminate and the full
    // forward/derivative closure is present without recursive graph traversal.
    for operation in &builder.operations {
        let Some(declaration) = builder.dependencies.get(&operation.identity()) else {
            if builder.selective_gradients.is_some()
                && !(builder.builtin_operation_start..builder.builtin_operation_count)
                    .contains(&(operation.id().index() as usize))
            {
                return Err(TensorError::catalog(
                    "selective catalog has an unknown dependency closure",
                ));
            }
            continue;
        };

        if !with_kernels.contains(&operation.identity()) {
            return Err(TensorError::catalog("selective operation has no kernel"));
        }

        for dependency in declaration
            .forward
            .iter()
            .chain(if gradients == GradientSupport::Full {
                declaration.derivative
            } else {
                &[]
            })
        {
            if !installed.contains(dependency) {
                return Err(TensorError::catalog(
                    "selective dependency is not installed",
                ));
            }
        }
    }

    Ok(())
}

pub(crate) type DependencyTable = HashMap<OperationIdentity, DependencyDeclaration>;
