//! The operation authoring trait, contract, case definition and shared candidate helpers.

use train_station::operation::{FailureBehavior, Numerics};

pub(super) const CPU: &[&str] = &["cpu"];
pub(super) const F32: &[&str] = &["f32"];

/// Authoring trait: typed candidate call plus a matching contract.
pub trait ValidationOperation {
    type Attributes;
    fn contract() -> OperationContract;
    fn candidate(
        attributes: &Self::Attributes,
        inputs: &[train_station::Tensor],
    ) -> Result<Vec<train_station::Tensor>, crate::ValidationError>;
}

/// Versioned semantic domain for one operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct OperationContract {
    name: &'static str,
    semantic_version: &'static str,
    reference: Option<&'static str>,
    shape_grammar: &'static str,
    output_arity: usize,
    dtypes: &'static [&'static str],
    devices: &'static [&'static str],
    derivative_order: u32,
    failure: FailureBehavior,
    numerics: Numerics,
}

impl OperationContract {
    /// Starts a contract for `name` at `semantic_version` with no reference, dtypes or devices.
    #[inline]
    pub const fn new(name: &'static str, semantic_version: &'static str) -> Self {
        Self {
            name,
            semantic_version,
            reference: None,
            shape_grammar: "",
            output_arity: 1,
            dtypes: &[],
            devices: &[],
            derivative_order: 0,
            failure: FailureBehavior::ContentFallible,
            numerics: Numerics::STRICT,
        }
    }

    /// Names the reference recipe the oracle compares against.
    #[inline]
    pub const fn reference(mut self, recipe: &'static str) -> Self {
        self.reference = Some(recipe);
        self
    }

    /// Names the shape grammar the cases follow.
    #[inline]
    pub const fn shape_grammar(mut self, shape_grammar: &'static str) -> Self {
        self.shape_grammar = shape_grammar;
        self
    }

    /// Sets how many tensors the operation returns.
    #[inline]
    pub const fn output_arity(mut self, output_arity: usize) -> Self {
        self.output_arity = output_arity;
        self
    }

    /// Lists the dtype names the contract covers.
    #[inline]
    pub const fn dtypes(mut self, dtypes: &'static [&'static str]) -> Self {
        self.dtypes = dtypes;
        self
    }

    /// Lists the device names the contract covers.
    #[inline]
    pub const fn devices(mut self, devices: &'static [&'static str]) -> Self {
        self.devices = devices;
        self
    }

    /// Sets the highest derivative order the contract validates.
    #[inline]
    pub const fn derivative_order(mut self, derivative_order: u32) -> Self {
        self.derivative_order = derivative_order;
        self
    }

    /// Sets how the operation behaves on failing input.
    #[inline]
    pub const fn failure(mut self, failure: FailureBehavior) -> Self {
        self.failure = failure;
        self
    }

    /// Sets the numerics policy the comparison follows.
    #[inline]
    pub const fn numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// The operation name.
    #[inline]
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// The semantic version of the contract.
    #[inline]
    pub const fn semantic_version(self) -> &'static str {
        self.semantic_version
    }

    /// The reference recipe, if one is named.
    #[inline]
    pub const fn reference_recipe(self) -> Option<&'static str> {
        self.reference
    }

    /// The shape grammar identifier.
    #[inline]
    pub const fn shape_grammar_id(self) -> &'static str {
        self.shape_grammar
    }

    /// The dtype names the contract covers.
    #[inline]
    pub const fn dtype_names(self) -> &'static [&'static str] {
        self.dtypes
    }

    /// The device names the contract covers.
    #[inline]
    pub const fn device_names(self) -> &'static [&'static str] {
        self.devices
    }

    /// The highest derivative order the contract validates.
    #[inline]
    pub const fn derivative_order_value(self) -> u32 {
        self.derivative_order
    }

    /// How the operation behaves on failing input.
    #[inline]
    pub const fn failure_behavior(self) -> FailureBehavior {
        self.failure
    }

    /// The numerics policy the comparison follows.
    #[inline]
    pub const fn numerics_policy(self) -> Numerics {
        self.numerics
    }
}

pub(crate) fn operation_error(error: train_station::TensorError) -> crate::ValidationError {
    crate::ValidationError::operation(error.kind(), error.message())
}

/// The setup error for an operation called with the wrong number of inputs.
pub(crate) fn arity(name: &'static str, expected: &'static str) -> crate::ValidationError {
    crate::ValidationError::new(
        crate::ValidationErrorKind::Setup,
        format!("{name} requires {expected}"),
    )
}

/// The one-output candidate result: the tensor in a one-element list, or the operation error.
pub(crate) fn single_output(
    result: Result<train_station::Tensor, train_station::TensorError>,
) -> Result<Vec<train_station::Tensor>, crate::ValidationError> {
    result.map(|output| vec![output]).map_err(operation_error)
}
