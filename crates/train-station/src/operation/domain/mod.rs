//! Declared domains, effects, aliases, and registration specs.

use super::effects::{EffectSet, FailureBehavior, FusionBarrier, OutputAlias};
use super::numerics::Numerics;
use crate::dtype::DtypeIdentity;
use crate::runtime::DeviceIdentity;

/// Declared input count.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Arity {
    /// Exactly this many inputs.
    Exact(u16),
    /// This many inputs or more.
    AtLeast(u16),
}

/// Declared rank domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RankConstraint {
    /// No rank restriction.
    Any,
    /// At least this many axes.
    AtLeast(u16),
    /// Rank between the two inclusive bounds.
    Inclusive {
        /// Smallest accepted rank.
        min: u16,
        /// Largest accepted rank.
        max: u16,
    },
}

/// Declared dtype domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DtypeDomain {
    /// Every registered dtype.
    Any,
    /// Only the listed dtype identities.
    OneOf(&'static [DtypeIdentity]),
}

/// How a multi-operand operation treats operands of different dtypes.
///
/// [`Promotion::Pairwise`] converts a mixed binary pair to the dtype the catalog's
/// promotion table names (a rank-zero operand does not outrank a dimensioned one inside a
/// category, as in ATen's `result_type`), through the installed cast operation, before
/// inference.
/// The converted operand is an ordinary graph node, so its gradient returns in its own dtype.
/// A typed application and an explicit fusion node convert every mixed pair this way; only the
/// `Tensor::{mul, div}` methods read a half's single-element second operand of another dtype at
/// its original value (ATen's half kernels).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Promotion {
    /// Operands must already share a dtype.
    Exact,
    /// A mixed two-operand call promotes to the table result before inference.
    Pairwise,
    /// As [`Self::Pairwise`], but only when the table result is not a real floating dtype:
    /// an integer with a float, or `F32` with `F64`, is an error that asks for an explicit cast
    /// (the bitwise operations, which PyTorch refuses for floats too).
    PairwiseIntegral,
    /// As [`Self::PairwiseIntegral`], and a pair that ATen's `promoteTypes` cannot form is an error
    /// too: an unsigned 16-, 32- or 64-bit integer beside another dtype of the same rank class, or
    /// beside a dimensioned Bool (the shifts and the bitwise operations, whose pairs PyTorch
    /// refuses where the catalog table would promote them). A rank-zero operand of another dtype
    /// beside a dimensioned integer is not converted by ATen at all, so that pair is not refused.
    PairwiseShift,
    /// As [`Self::Pairwise`], and a Bool or integer result converts both operands to `F32`, the
    /// common dtype of a true division (ATen's `promote_integer_inputs_to_float`): an integer
    /// operand is never wrapped into another integer dtype first.
    PairwiseQuotient,
    /// As [`Self::Pairwise`], and a Bool operand of a mixed pair is a
    /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) error (ATen's `sub_check`: a difference with
    /// any Bool operand is not supported; the operation's own inference refuses two Bools).
    PairwiseDifference,
    /// As [`Self::Pairwise`], and a pair that ATen's `promoteTypes` cannot form is an error: the
    /// [`Self::PairwiseShift`] pairs of an unsigned 16-, 32- or 64-bit integer, except beside a
    /// real float, which ATen promotes (the six comparisons).
    PairwiseComparison,
}

impl Promotion {
    /// Whether a float result of the pair is an error that asks for an explicit cast
    /// ([`Self::PairwiseIntegral`] and [`Self::PairwiseShift`]).
    #[inline]
    pub(crate) const fn integral_only(self) -> bool {
        matches!(self, Self::PairwiseIntegral | Self::PairwiseShift)
    }
}

/// Declared device domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DeviceDomain {
    /// Every registered device identity.
    Any,
    /// Only the listed device identities.
    OneOf(&'static [DeviceIdentity]),
}

/// Supported dtype, device, and rank domain for an operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct OperationDomain {
    /// Accepted input dtype identities.
    pub dtypes: DtypeDomain,
    /// Accepted input device identities.
    pub devices: DeviceDomain,
    /// Accepted input ranks.
    pub ranks: RankConstraint,
}

/// Registration metadata for
/// [`RuntimeBuilder::register_operation`](crate::runtime::RuntimeBuilder::register_operation).
///
/// [`Self::failure`] must match the typed [`super::Operation::FAILURE`]
/// declaration. A spec cannot forge [`FailureBehavior::ContentTotal`] for a
/// type that keeps the conservative default.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct OperationSpec {
    /// Versioned identity under which the operation is registered.
    pub identity: super::OperationIdentity,
    /// Input metadata domain admitted before inference.
    pub domain: OperationDomain,
    /// Effects observable outside the operation's outputs.
    pub effects: EffectSet,
    /// Content-failure declaration, checked against the typed operation.
    pub failure: FailureBehavior,
    /// Accepted number of input tensors.
    pub input_arity: Arity,
    /// Storage alias declaration for each output.
    pub aliases: &'static [OutputAlias],
}

impl Arity {
    #[inline]
    /// Whether the input count satisfies this declaration.
    pub const fn permits(self, count: usize) -> bool {
        match self {
            Self::Exact(expected) => count == expected as usize,
            Self::AtLeast(minimum) => count >= minimum as usize,
        }
    }
}

impl RankConstraint {
    #[inline]
    /// Whether the rank lies within the declared domain.
    pub const fn permits(self, rank: usize) -> bool {
        match self {
            Self::Any => true,
            Self::AtLeast(minimum) => rank >= minimum as usize,
            Self::Inclusive { min, max } => rank >= min as usize && rank <= max as usize,
        }
    }
}

impl DtypeDomain {
    #[inline]
    /// Whether this dtype identity belongs to the domain.
    pub fn permits(self, dtype: DtypeIdentity) -> bool {
        match self {
            Self::Any => true,
            Self::OneOf(identities) => identities.iter().any(|known| known.same_as(dtype)),
        }
    }
}

impl DeviceDomain {
    #[inline]
    /// Whether this device identity belongs to the domain.
    pub fn permits(self, device: DeviceIdentity) -> bool {
        match self {
            Self::Any => true,
            Self::OneOf(identities) => identities.iter().any(|known| known.same_as(device)),
        }
    }
}

impl OperationDomain {
    /// Unrestricted dtype, device and rank domains.
    pub const ANY: Self = Self {
        dtypes: DtypeDomain::Any,
        devices: DeviceDomain::Any,
        ranks: RankConstraint::Any,
    };
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Arity>();
const _: () = assert_send_sync::<RankConstraint>();
const _: () = assert_send_sync::<DtypeDomain>();
const _: () = assert_send_sync::<DeviceDomain>();
const _: () = assert_send_sync::<OperationDomain>();
const _: () = assert_send_sync::<EffectSet>();
const _: () = assert_send_sync::<Numerics>();
const _: () = assert_send_sync::<FailureBehavior>();
const _: () = assert_send_sync::<FusionBarrier>();
const _: () = assert_send_sync::<OutputAlias>();
const _: () = assert_send_sync::<OperationSpec>();

#[cfg(test)]
mod tests;
