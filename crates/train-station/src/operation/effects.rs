//! Effect flags, failure behavior, fusion barriers, and output aliases.

/// Effect flags. Catalog freeze does not prove purity asserted by a callback.
///
/// Purity is not totality: [`EffectSet::PURE`] never implies
/// [`FailureBehavior::ContentTotal`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct EffectSet {
    bits: u32,
}

impl EffectSet {
    /// No declared external effects; does not imply content totality.
    pub const PURE: Self = Self { bits: 0 };
    /// Consumes or exposes random state.
    pub const RANDOM: Self = Self { bits: 1 << 0 };
    /// Mutates state outside the operation's outputs.
    pub const MUTATES_EXTERNAL: Self = Self { bits: 1 << 1 };
    /// Invokes a host callback.
    pub const HOST_CALLBACK: Self = Self { bits: 1 << 2 };
    /// Performs externally observable device work.
    pub const DEVICE_EFFECT: Self = Self { bits: 1 << 3 };

    #[inline]
    /// Whether every effect in `other` is present.
    pub const fn contains(self, other: Self) -> bool {
        self.bits & other.bits == other.bits
    }

    #[inline]
    /// Combines the declared effects of both sets.
    pub const fn union(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }

    #[inline]
    /// Whether no external effects are declared.
    pub const fn is_pure(self) -> bool {
        self.bits == 0
    }

    #[inline]
    /// Stable bit representation of the declared flags.
    pub const fn bits(self) -> u32 {
        self.bits
    }
}

/// Whether evaluation can fail on tensor contents.
///
/// Allocation, device, callback, reentry, and kernel failures remain possible
/// under either variant. Totality is an operation-domain fact, never inferred
/// from [`EffectSet::PURE`] or from one successful input. Unknown extensions
/// default to [`Self::ContentFallible`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum FailureBehavior {
    /// Numeric domain is total on contents. Every selected kernel must honor that.
    ContentTotal,
    /// Contents may fail (zero divisor, domain of log, gather index). Conservative default.
    #[default]
    ContentFallible,
}

impl FailureBehavior {
    #[inline]
    /// Whether every admitted input content has a numerical result.
    pub const fn is_content_total(self) -> bool {
        matches!(self, Self::ContentTotal)
    }

    #[inline]
    /// Whether admitted tensor contents may cause evaluation to fail.
    pub const fn is_content_fallible(self) -> bool {
        matches!(self, Self::ContentFallible)
    }
}

/// Why a fusion region must end at this operation.
///
/// Fusion is not implemented here. Content-fallible ops are barriers even when
/// [`EffectSet::PURE`]. A lowering may continue past a barrier only with an
/// explicit proof of equivalent failure and publication. Error precedence is
/// the unfused direct schedule: producers realize before consumers; the first
/// published error wins and later work is not started.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FusionBarrier {
    /// Eligible to join a later fused region.
    Eligible,
    /// Content evaluation may fail; keep the direct-schedule error order.
    ContentFailure,
    /// Callback or other effect; keep the direct-schedule effect order.
    Effect,
}

impl FusionBarrier {
    /// Direct-schedule barrier for these operation-domain contracts.
    #[inline]
    pub const fn from_contracts(effects: EffectSet, failure: FailureBehavior) -> Self {
        if !effects.is_pure() {
            Self::Effect
        } else if failure.is_content_fallible() {
            Self::ContentFailure
        } else {
            Self::Eligible
        }
    }

    #[inline]
    /// Whether the direct schedule requires a region boundary.
    pub const fn is_barrier(self) -> bool {
        !matches!(self, Self::Eligible)
    }
}

/// How an output relates to inputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum OutputAlias {
    /// Exclusive aligned contiguous output storage.
    Fresh,
    /// Read-only input mapping; layout, dtype, and device must match the input.
    /// General layout transforms use checked Tensor view operations.
    ViewOf {
        /// Zero-based input ordinal whose storage is shared.
        input: u16,
    },
}
