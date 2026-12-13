//! Proof records, certified lanes and the sealed acceptance for native VJP errors.

use super::{followup, table};
use crate::Fixture;
use crate::correctness::oracle::{SignedZeroRule, ulp_distance};

/// Sealed acceptance of an independently verified raw native-comparison failure.
/// Only the certificate verifier can construct it; raw CheckStatus stays Fail.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct NativeErrorAcceptance(());

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum GradientSlot {
    Base,
    Exponent,
}

impl GradientSlot {
    #[inline]
    pub(super) const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Base),
            1 => Some(Self::Exponent),
            _ => None,
        }
    }

    #[inline]
    pub(super) const fn index(self) -> usize {
        match self {
            Self::Base => 0,
            Self::Exponent => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum ProofBasis {
    MathematicalRoundedValue,
    DeclaredFactorSeedClass,
}

impl ProofBasis {
    #[inline]
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::MathematicalRoundedValue => "mathematical-rounded-value",
            Self::DeclaredFactorSeedClass => "declared-factor-seed-class",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ProofRule {
    NegativeUnitBaseInteger,
    MinSub,
    Directed,
    Additional,
    QuarterScaledDirectedBase,
    ExactDyadicBaseInfiniteSeed,
    PositiveFiniteExponentRational,
}

impl ProofRule {
    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::NegativeUnitBaseInteger => "negative-unit-base-integer-v1",
            Self::MinSub => "pinned-minsub-rational-v1",
            Self::Directed => "pinned-directed-rational-v1",
            Self::Additional => "pinned-additional-dyadic-v1",
            Self::QuarterScaledDirectedBase => "quarter-scaled-directed-base-v1",
            Self::ExactDyadicBaseInfiniteSeed => "exact-dyadic-base-infinite-seed-v1",
            Self::PositiveFiniteExponentRational => "positive-finite-exponent-rational-v1",
        }
    }

    #[inline]
    pub(super) const fn basis(self) -> ProofBasis {
        match self {
            Self::ExactDyadicBaseInfiniteSeed => ProofBasis::DeclaredFactorSeedClass,
            _ => ProofBasis::MathematicalRoundedValue,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct Proof {
    pub(super) slot: GradientSlot,
    pub(super) rounded: u32,
    pub(super) rule: ProofRule,
}

/// Original input contract and seed; never inferred from native output bits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CertificateCase<'a> {
    pub(crate) id: &'a str,
    pub(crate) family: &'a str,
    pub(crate) version: &'a str,
    pub(crate) fixture: &'a Fixture,
    pub(crate) attributes: &'a [u8],
    pub(crate) seed: &'a [f32],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct CertifiedLane {
    pub(super) storage_index: usize,
    pub(super) logical_index: usize,
    pub(super) base: u32,
    pub(super) exponent: u32,
    pub(super) seed: u32,
    pub(super) candidate: u32,
    pub(super) reference: u32,
    pub(super) proof: Proof,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CertifiedNativeError {
    pub(super) case_id: String,
    pub(super) family: String,
    pub(super) lanes: Vec<CertifiedLane>,
    pub(super) projection: Option<super::projection::ProjectionKind>,
}

impl CertifiedNativeError {
    #[inline]
    pub(crate) const fn acceptance(&self) -> NativeErrorAcceptance {
        NativeErrorAcceptance(())
    }
}

pub(super) fn proof(slot: GradientSlot, inputs: (f32, f32, f32)) -> Option<Proof> {
    let (base, exponent, seed) = inputs;
    let tuple = (base.to_bits(), exponent.to_bits(), seed.to_bits());

    if let Some(point) = followup::lookup(slot, tuple) {
        return Some(point);
    }

    if slot != GradientSlot::Base {
        return None;
    }

    if base.to_bits() == 0xbf80_0000
        && exponent.is_finite()
        && exponent != 0.0
        && exponent.trunc() == exponent
        && seed.is_finite()
    {
        // Original F32 integers have <=24 significand bits; their product with
        // a F32 seed has <=48 bits and cannot overflow/underflow F64. This is
        // an exact dyadic proof, not an approximate F64 pow or a native oracle.
        let factor = if crate::correctness::oracle::original_exponent_is_odd(exponent) {
            f64::from(exponent)
        } else {
            -f64::from(exponent)
        };

        return Some(Proof {
            slot,
            rounded: ((factor * f64::from(seed)) as f32).to_bits(),
            rule: ProofRule::NegativeUnitBaseInteger,
        });
    }

    table::lookup(base.to_bits(), exponent.to_bits(), seed.to_bits())
}

pub(super) fn accurate(value: f32, rounded: u32) -> bool {
    ulp_distance(value, f32::from_bits(rounded), SignedZeroRule::Exact)
        .is_some_and(|distance| distance <= 2)
}
