//! Certified RN results from pinned independent rational enclosures; no native-bit classifier.
use crate::correctness::certificates::proof::{GradientSlot, Proof, ProofRule};

/// One pinned base-gradient point: the original tuple bits, the certified RN
/// bits, and the mathematical evidence source.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct BasePoint {
    pub(super) base_bits: u32,
    pub(super) exponent_bits: u32,
    pub(super) seed_bits: u32,
    pub(super) rounded_bits: u32,
    pub(super) rule: ProofRule,
}

pub(super) const BASE_POINTS: &[BasePoint] = &[
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_9999,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0x7c71_0642,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_9999,
        seed_bits: 0x3f80_0000,
        rounded_bits: 0x7d71_0642,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_9999,
        seed_bits: 0x4000_0000,
        rounded_bits: 0x7df1_0642,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_9999,
        seed_bits: 0x4080_0000,
        rounded_bits: 0x7e71_0642,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_9999,
        seed_bits: 0xbe80_0000,
        rounded_bits: 0xfc71_0642,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_9999,
        seed_bits: 0xc000_0000,
        rounded_bits: 0xfdf1_0642,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_9999,
        seed_bits: 0xc080_0000,
        rounded_bits: 0xfe71_0642,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999a,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0x7c71_062b,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999a,
        seed_bits: 0x3f80_0000,
        rounded_bits: 0x7d71_062b,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999a,
        seed_bits: 0x4000_0000,
        rounded_bits: 0x7df1_062b,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999a,
        seed_bits: 0x4080_0000,
        rounded_bits: 0x7e71_062b,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999a,
        seed_bits: 0xbe80_0000,
        rounded_bits: 0xfc71_062b,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999a,
        seed_bits: 0xc000_0000,
        rounded_bits: 0xfdf1_062b,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999a,
        seed_bits: 0xc080_0000,
        rounded_bits: 0xfe71_062b,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999b,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0x7c71_0614,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999b,
        seed_bits: 0x3f80_0000,
        rounded_bits: 0x7d71_0614,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999b,
        seed_bits: 0x4000_0000,
        rounded_bits: 0x7df1_0614,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999b,
        seed_bits: 0x4080_0000,
        rounded_bits: 0x7e71_0614,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999b,
        seed_bits: 0xbe80_0000,
        rounded_bits: 0xfc71_0614,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999b,
        seed_bits: 0xc000_0000,
        rounded_bits: 0xfdf1_0614,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x0000_0001,
        exponent_bits: 0x3e19_999b,
        seed_bits: 0xc080_0000,
        rounded_bits: 0xfe71_0614,
        rule: ProofRule::MinSub,
    },
    BasePoint {
        base_bits: 0x3e80_0000,
        exponent_bits: 0xc170_0001,
        seed_bits: 0x3f80_0000,
        rounded_bits: 0xd170_0016,
        rule: ProofRule::Directed,
    },
    BasePoint {
        base_bits: 0x4000_0000,
        exponent_bits: 0xc315_0000,
        seed_bits: 0x3e80_0000,
        rounded_bits: 0x8000_0013,
        rule: ProofRule::Directed,
    },
    BasePoint {
        base_bits: 0x4000_0000,
        exponent_bits: 0xc315_0000,
        seed_bits: 0x7f7f_ffff,
        rounded_bits: 0xb814_ffff,
        rule: ProofRule::Additional,
    },
    BasePoint {
        base_bits: 0x4000_0000,
        exponent_bits: 0xc320_0000,
        seed_bits: 0x7f7f_ffff,
        rounded_bits: 0xb29f_ffff,
        rule: ProofRule::Additional,
    },
    BasePoint {
        base_bits: 0xbf80_0000,
        exponent_bits: 0x4c00_0000,
        seed_bits: 0x3f80_0000,
        rounded_bits: 0xcc00_0000,
        rule: ProofRule::Additional,
    },
];

pub(super) fn lookup(base_bits: u32, exponent_bits: u32, seed_bits: u32) -> Option<Proof> {
    BASE_POINTS
        .iter()
        .find(|point| {
            point.base_bits == base_bits
                && point.exponent_bits == exponent_bits
                && point.seed_bits == seed_bits
        })
        .map(|point| Proof {
            slot: GradientSlot::Base,
            rounded: point.rounded_bits,
            rule: point.rule,
        })
}
