//! Exact supplemental slot/tuple RN and declared-class results from rational proofs.

use crate::correctness::certificates::proof::{GradientSlot, Proof, ProofRule};

/// One pinned supplemental point: the gradient slot, the original tuple bits,
/// the certified RN bits, and the mathematical evidence source.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct FollowupPoint {
    pub(super) slot: GradientSlot,
    pub(super) base_bits: u32,
    pub(super) exponent_bits: u32,
    pub(super) seed_bits: u32,
    pub(super) rounded_bits: u32,
    pub(super) rule: ProofRule,
}

pub(super) const FOLLOWUP_POINTS: &[FollowupPoint] = &[
    FollowupPoint {
        slot: GradientSlot::Base,
        base_bits: 0x3e80_0000,
        exponent_bits: 0xc170_0001,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0xd070_0016,
        rule: ProofRule::QuarterScaledDirectedBase,
    },
    FollowupPoint {
        slot: GradientSlot::Base,
        base_bits: 0x4000_0000,
        exponent_bits: 0xc315_0000,
        seed_bits: 0x7f80_0000,
        rounded_bits: 0xff80_0000,
        rule: ProofRule::ExactDyadicBaseInfiniteSeed,
    },
    FollowupPoint {
        slot: GradientSlot::Base,
        base_bits: 0x4000_0000,
        exponent_bits: 0xc315_0000,
        seed_bits: 0xff80_0000,
        rounded_bits: 0x7f80_0000,
        rule: ProofRule::ExactDyadicBaseInfiniteSeed,
    },
    FollowupPoint {
        slot: GradientSlot::Exponent,
        base_bits: 0x4180_0000,
        exponent_bits: 0x41fd_ffff,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0x7eb1_71da,
        rule: ProofRule::PositiveFiniteExponentRational,
    },
    FollowupPoint {
        slot: GradientSlot::Exponent,
        base_bits: 0x4180_0000,
        exponent_bits: 0x41fd_ffff,
        seed_bits: 0xbe80_0000,
        rounded_bits: 0xfeb1_71da,
        rule: ProofRule::PositiveFiniteExponentRational,
    },
    FollowupPoint {
        slot: GradientSlot::Exponent,
        base_bits: 0x4180_0000,
        exponent_bits: 0x41fe_0000,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0x7eb1_7218,
        rule: ProofRule::PositiveFiniteExponentRational,
    },
    FollowupPoint {
        slot: GradientSlot::Exponent,
        base_bits: 0x4180_0000,
        exponent_bits: 0x41fe_0000,
        seed_bits: 0xbe80_0000,
        rounded_bits: 0xfeb1_7218,
        rule: ProofRule::PositiveFiniteExponentRational,
    },
    FollowupPoint {
        slot: GradientSlot::Exponent,
        base_bits: 0x4180_0000,
        exponent_bits: 0x41fe_0001,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0x7eb1_7255,
        rule: ProofRule::PositiveFiniteExponentRational,
    },
    FollowupPoint {
        slot: GradientSlot::Exponent,
        base_bits: 0x4180_0000,
        exponent_bits: 0x41fe_0001,
        seed_bits: 0xbe80_0000,
        rounded_bits: 0xfeb1_7255,
        rule: ProofRule::PositiveFiniteExponentRational,
    },
];

pub(super) fn lookup(slot: GradientSlot, tuple: (u32, u32, u32)) -> Option<Proof> {
    FOLLOWUP_POINTS
        .iter()
        .find(|point| {
            point.slot == slot && tuple == (point.base_bits, point.exponent_bits, point.seed_bits)
        })
        .map(|point| Proof {
            slot,
            rounded: point.rounded_bits,
            rule: point.rule,
        })
}
