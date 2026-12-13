//! The operations of the binary integer families and the oracle's element of each: the exact
//! value of a pair, or the way the operation rejects it.

use crate::correctness::oracle::int_exact::{IntSpec, Wide};
use crate::correctness::oracle::int_logic;

/// An operation of the binary integer families (and `Not`, whose rows are unary).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Op {
    Maximum,
    Minimum,
    Add,
    Sub,
    Mul,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Div,
    DivTrunc,
    DivFloor,
    Rem,
    FloorRem,
    And,
    Or,
    Xor,
    Not,
    ShiftLeft,
    ShiftRight,
}

/// How a pair of elements fares: a value, or a rejected pair.
pub(super) enum Cell {
    Value(Vec<u8>),
    /// A zero divisor of the integer quotient, fmod or floor remainder.
    ZeroDivisor,
    /// An overflowing truncating quotient: `MIN / -1`. Floor division returns MIN.
    Invalid,
}

impl Op {
    pub(super) const ALL: [Self; 22] = [
        Self::Maximum,
        Self::Minimum,
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Eq,
        Self::Ne,
        Self::Lt,
        Self::Le,
        Self::Gt,
        Self::Ge,
        Self::Div,
        Self::DivTrunc,
        Self::DivFloor,
        Self::Rem,
        Self::FloorRem,
        Self::And,
        Self::Or,
        Self::Xor,
        Self::Not,
        Self::ShiftLeft,
        Self::ShiftRight,
    ];

    /// The operation of a family name (`add_int`, `lt_int`, ...).
    pub(super) fn of_family(family: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|op| family.strip_suffix("_int") == Some(op.base()))
    }

    /// Catalog and LibTorch operation name.
    pub(super) const fn base(self) -> &'static str {
        match self {
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Div => "div",
            Self::DivTrunc => "div_trunc",
            Self::DivFloor => "div_floor",
            Self::Rem => "fmod",
            Self::FloorRem => "remainder",
            Self::And => "bitwise_and",
            Self::Or => "bitwise_or",
            Self::Xor => "bitwise_xor",
            Self::Not => "bitwise_not",
            Self::ShiftLeft => "shift_left",
            Self::ShiftRight => "shift_right",
        }
    }

    pub(super) const fn compares(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }

    /// The binary bitwise operations, whose mixed pairs ATen builds through `promoteTypes` like
    /// the shifts (`u16`, `u32` and `u64` beside another dtype are refused).
    pub(super) const fn bitwise_pair(self) -> bool {
        matches!(self, Self::And | Self::Or | Self::Xor)
    }

    pub(super) const fn shifts(self) -> bool {
        matches!(self, Self::ShiftLeft | Self::ShiftRight)
    }

    /// The operations that reject a zero divisor (`ZeroDivisionError` in PyTorch): the integer
    /// quotient, fmod and floor remainder. True division is no such operation: it converts to `f32` first
    /// and `x / 0` is `+-inf`, `0 / 0` is NaN, as in PyTorch.
    pub(super) const fn divides(self) -> bool {
        matches!(
            self,
            Self::DivTrunc | Self::DivFloor | Self::Rem | Self::FloorRem
        )
    }

    /// Whether two Bool operands are a valid pair: `add` and `mul` (the logical or and and),
    /// true division, the comparisons and the bitwise family accept them; `sub`, the integer
    /// quotient, fmod and shifts do not.
    pub(super) const fn takes_bool(self) -> bool {
        !matches!(
            self,
            Self::Sub
                | Self::DivTrunc
                | Self::DivFloor
                | Self::Rem
                | Self::FloorRem
                | Self::ShiftLeft
                | Self::ShiftRight
        )
    }

    /// Whether an integer with a float operand is a `Dtype` error that asks for an explicit
    /// cast (the operations with a `Promotion::PairwiseIntegral`: the bitwise family; `Not` and
    /// the shifts have no float form either). `add`, `sub`, `mul` and `div` promote to the float,
    /// which the F32 matrix owns; the comparisons, `div_trunc` and `fmod` promote and
    /// compute there (`float_compare`, `float_quotient`).
    pub(super) const fn integral_only(self) -> bool {
        matches!(
            self,
            Self::And | Self::Or | Self::Xor | Self::Not | Self::ShiftLeft | Self::ShiftRight
        )
    }

    /// The element of `op` on the exact values `left`, `right`, both of dtype `spec` (the
    /// promoted dtype, which both operands of a shift are converted to too).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cell(self, spec: IntSpec, left: Wide, right: Wide) -> Cell {
        let value = |wide: Wide| Cell::Value(wide.to_bytes(spec));
        let truth = |holds: bool| Cell::Value(vec![u8::from(holds)]);

        match self {
            Self::Maximum => value(left.max(right)),
            Self::Minimum => value(left.min(right)),
            Self::Add => value(left.add(right)),
            Self::Sub => value(left.sub(right)),
            Self::Mul => value(left.mul(right)),
            Self::Eq => truth(left == right),
            Self::Ne => truth(left != right),
            Self::Lt => truth(left < right),
            Self::Le => truth(left <= right),
            Self::Gt => truth(left > right),
            Self::Ge => truth(left >= right),
            Self::DivTrunc => match int_logic::quotient(spec, left, right) {
                Some(quotient) => value(quotient),
                None if right.is_zero() => Cell::ZeroDivisor,
                None => Cell::Invalid,
            },
            Self::DivFloor => match int_logic::floor_quotient(left, right) {
                Some(quotient) => value(quotient),
                None => Cell::ZeroDivisor,
            },
            Self::Rem => match int_logic::fmod(left, right) {
                Some(fmod) => value(fmod),
                None => Cell::ZeroDivisor,
            },
            Self::FloorRem => match int_logic::floor_remainder(left, right) {
                Some(remainder) => value(remainder),
                None => Cell::ZeroDivisor,
            },
            Self::And | Self::Or | Self::Xor => {
                let op: fn(u8, u8) -> u8 = match self {
                    Self::And => |first, second| first & second,
                    Self::Or => |first, second| first | second,
                    _ => |first, second| first ^ second,
                };

                value(int_logic::bitwise(spec, (left, right), op))
            }
            // A count outside `0..bits` is no error (ATen defines it): a left shift discards every
            // bit (0) and a right shift keeps only the sign, which is the floor of the value over
            // 2^bits (0, or -1 for a negative value).
            Self::ShiftLeft | Self::ShiftRight => {
                match (self, int_logic::shift_amount(spec, right)) {
                    (Self::ShiftLeft, Some(amount)) => {
                        value(int_logic::shift_left(spec, left, amount))
                    }
                    (Self::ShiftLeft, None) => value(Wide::ZERO),
                    (_, Some(amount)) => value(int_logic::shift_right(left, amount)),
                    (_, None) => value(int_logic::shift_right(left, spec.bits)),
                }
            }
            Self::Div | Self::Not => unreachable!("handled by the caller"),
        }
    }
}
