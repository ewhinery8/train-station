//! The built-in numeric kinds and their pairwise promotion rule.

use crate::dtype::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, DtypeIdentity, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE,
    U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

/// Built-in numeric dtype closed set, ordered as catalog registration after the first four.
///
/// Crate-private: a downstream dtype has no kind and is never promoted by [`promote`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub(crate) enum NumericKind {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    I128,
    U128,
    F32,
    F64,
    F16,
    Bf16,
    C64,
    C128,
}

/// Value class of a [`NumericKind`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum NumericClass {
    Bool,
    Signed,
    Unsigned,
    Float,
    Complex,
}

impl NumericKind {
    /// Catalog registration order: the first four dtypes predate the integer family.
    pub(crate) const REGISTRATION: [Self; 17] = [
        Self::F32,
        Self::Bool,
        Self::I64,
        Self::F64,
        Self::I8,
        Self::U8,
        Self::I16,
        Self::U16,
        Self::I32,
        Self::U32,
        Self::U64,
        Self::I128,
        Self::U128,
        Self::F16,
        Self::Bf16,
        Self::C64,
        Self::C128,
    ];

    pub(crate) const ALL: [Self; 17] = [
        Self::Bool,
        Self::I8,
        Self::U8,
        Self::I16,
        Self::U16,
        Self::I32,
        Self::U32,
        Self::I64,
        Self::U64,
        Self::I128,
        Self::U128,
        Self::F32,
        Self::F64,
        Self::F16,
        Self::Bf16,
        Self::C64,
        Self::C128,
    ];

    /// The built-in descriptor of this kind.
    #[inline]
    pub(crate) const fn dtype(self) -> &'static Dtype {
        match self {
            Self::Bool => &BOOL_DTYPE,
            Self::I8 => &I8_DTYPE,
            Self::U8 => &U8_DTYPE,
            Self::I16 => &I16_DTYPE,
            Self::U16 => &U16_DTYPE,
            Self::I32 => &I32_DTYPE,
            Self::U32 => &U32_DTYPE,
            Self::I64 => &I64_DTYPE,
            Self::U64 => &U64_DTYPE,
            Self::I128 => &I128_DTYPE,
            Self::U128 => &U128_DTYPE,
            Self::F32 => &F32_DTYPE,
            Self::F64 => &F64_DTYPE,
            Self::F16 => &F16_DTYPE,
            Self::Bf16 => &BF16_DTYPE,
            Self::C64 => &C64_DTYPE,
            Self::C128 => &C128_DTYPE,
        }
    }

    /// The kind whose discriminant is `ordinal`.
    #[inline]
    pub(crate) const fn from_ordinal(ordinal: u8) -> Option<Self> {
        if (ordinal as usize) < Self::ALL.len() {
            Some(Self::ALL[ordinal as usize])
        } else {
            None
        }
    }

    /// The built-in kind of an installed dtype identity; `None` for a downstream dtype.
    #[inline]
    pub(crate) fn from_identity(identity: DtypeIdentity) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.dtype().identity() == identity)
    }

    /// Value bits: 1 for Bool, the storage width otherwise.
    #[inline]
    pub(crate) const fn bits(self) -> u32 {
        match self {
            Self::Bool => 1,
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 | Self::C64 => 64,
            Self::I128 | Self::U128 | Self::C128 => 128,
        }
    }

    #[inline]
    pub(crate) const fn class(self) -> NumericClass {
        match self {
            Self::Bool => NumericClass::Bool,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128 => NumericClass::Signed,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::U128 => NumericClass::Unsigned,
            Self::F32 | Self::F64 | Self::F16 | Self::Bf16 => NumericClass::Float,
            Self::C64 | Self::C128 => NumericClass::Complex,
        }
    }

    /// Whether the kind is signed (floats are signed).
    #[inline]
    pub(crate) const fn signed(self) -> bool {
        matches!(
            self.class(),
            NumericClass::Signed | NumericClass::Float | NumericClass::Complex
        )
    }

    /// The signed integer kind of `bits` value bits, if one exists.
    const fn signed_of_bits(bits: u32) -> Option<Self> {
        match bits {
            8 => Some(Self::I8),
            16 => Some(Self::I16),
            32 => Some(Self::I32),
            64 => Some(Self::I64),
            128 => Some(Self::I128),
            _ => None,
        }
    }
}

/// Built-in kinds in [`NumericKind::ALL`].
const NUMERIC_KIND_COUNT: usize = NumericKind::ALL.len();

/// Bool and the ten integers: the first kinds of [`NumericKind::ALL`].
const BOOL_INTEGER_COUNT: usize = 11;

/// The ten integers, which follow Bool in [`NumericKind::ALL`].
const INTEGER_COUNT: usize = BOOL_INTEGER_COUNT - FIRST_INTEGER_ORDINAL;

/// Position of the first integer in [`NumericKind::ALL`], after Bool.
const FIRST_INTEGER_ORDINAL: usize = 1;

/// `F32` and `F64`, the two identities every table here leads with.
const WIDE_FLOAT_COUNT: usize = 2;

/// `F16` and `Bf16`.
const HALF_COUNT: usize = 2;

/// `C64` and `C128`.
const COMPLEX_COUNT: usize = 2;

/// `F32`, `F64` and the ten integers.
const FLOAT_INTEGER_COUNT: usize = WIDE_FLOAT_COUNT + INTEGER_COUNT;

/// `F32`, `F64`, the ten integers and the two halves.
const HALF_FLOAT_INTEGER_COUNT: usize = FLOAT_INTEGER_COUNT + HALF_COUNT;

const _: () = assert!(
    NUMERIC_KIND_COUNT == WIDE_FLOAT_COUNT + BOOL_INTEGER_COUNT + HALF_COUNT + COMPLEX_COUNT
);

/// The seventeen built-in identities, `F32` and `F64` first so their membership test is two
/// compares.
pub(crate) const NUMERIC_DTYPES: &[DtypeIdentity] = &numeric_identities();

const fn numeric_identities() -> [DtypeIdentity; NUMERIC_KIND_COUNT] {
    let mut identities = [F32_DTYPE.identity(); NUMERIC_KIND_COUNT];
    identities[1] = F64_DTYPE.identity();

    let mut index = 0;
    while index < BOOL_INTEGER_COUNT {
        identities[index + WIDE_FLOAT_COUNT] = NumericKind::ALL[index].dtype().identity();
        index += 1;
    }

    let half_start = WIDE_FLOAT_COUNT + BOOL_INTEGER_COUNT;
    identities[half_start] = F16_DTYPE.identity();
    identities[half_start + 1] = BF16_DTYPE.identity();
    identities[half_start + HALF_COUNT] = C64_DTYPE.identity();
    identities[half_start + HALF_COUNT + 1] = C128_DTYPE.identity();

    identities
}

/// Bool and the ten integers: the operands of the bitwise operations.
pub(crate) const BOOL_INTEGER_DTYPES: &[DtypeIdentity] =
    &integer_identities::<BOOL_INTEGER_COUNT>(0);

/// The ten integers: the operands of integer division, the integer fmod and the shifts.
pub(crate) const INTEGER_DTYPES: &[DtypeIdentity] =
    &integer_identities::<INTEGER_COUNT>(FIRST_INTEGER_ORDINAL);

/// `F32`, `F64`, the ten integers and the two half dtypes: the operands of `div_trunc`, `fmod`,
/// `div_floor` and the floor `remainder`.
pub(crate) const HALF_FLOAT_INTEGER_DTYPES: &[DtypeIdentity] = &half_float_integer_identities();

const fn half_float_integer_identities() -> [DtypeIdentity; HALF_FLOAT_INTEGER_COUNT] {
    let mut identities = [F16_DTYPE.identity(); HALF_FLOAT_INTEGER_COUNT];
    let base = float_integer_identities();

    let mut index = 0;
    while index < FLOAT_INTEGER_COUNT {
        identities[index] = base[index];
        index += 1;
    }

    identities[FLOAT_INTEGER_COUNT] = F16_DTYPE.identity();
    identities[FLOAT_INTEGER_COUNT + 1] = BF16_DTYPE.identity();
    identities
}

const fn float_integer_identities() -> [DtypeIdentity; FLOAT_INTEGER_COUNT] {
    let mut identities = [F32_DTYPE.identity(); FLOAT_INTEGER_COUNT];
    identities[1] = F64_DTYPE.identity();
    let integers = integer_identities::<INTEGER_COUNT>(FIRST_INTEGER_ORDINAL);

    let mut index = 0;
    while index < INTEGER_COUNT {
        identities[index + WIDE_FLOAT_COUNT] = integers[index];
        index += 1;
    }

    identities
}

/// The identities of `N` consecutive built-in kinds from [`NumericKind::ALL`]`[first]`
/// (Bool, then the ten integers, then the floats).
const fn integer_identities<const N: usize>(first: usize) -> [DtypeIdentity; N] {
    let mut identities = [BOOL_DTYPE.identity(); N];

    let mut index = 0;
    while index < N {
        identities[index] = NumericKind::ALL[first + index].dtype().identity();
        index += 1;
    }

    identities
}

/// The kind a distinct pair promotes to (Astra section 5), or `None` when an explicit cast is needed.
///
/// Bool takes part as U8. Either F64 gives F64, else either F32 gives F32, else an integer or Bool
/// with an `F16` or `Bf16` gives that half and the two halves give F32. Integers of one
/// signedness take the wider kind; a signed and an unsigned integer take the signed kind covering
/// both full ranges, which does not exist for U128 with any signed kind. The diagonal is the
/// kind itself; Bool plus Bool giving Bool is arithmetic inference, not catalog promotion. The
/// table ignores rank; `Catalog::result_dtype` applies ATen's rule that a rank-zero operand does
/// not outrank a dimensioned one inside a category. Bool is the unsigned byte here, as the pair
/// of Bool and `i8` giving `i16` (a declared divergence, plan 39 D7).
pub(crate) const fn promote(first: NumericKind, second: NumericKind) -> Option<NumericKind> {
    use NumericKind::{F32, F64};

    if first as u8 == second as u8 {
        return Some(first);
    }

    if matches!(first, NumericKind::C64 | NumericKind::C128)
        || matches!(second, NumericKind::C64 | NumericKind::C128)
    {
        return Some(
            if matches!(first, NumericKind::C128 | F64) || matches!(second, NumericKind::C128 | F64)
            {
                NumericKind::C128
            } else {
                NumericKind::C64
            },
        );
    }

    if matches!(first, F64) || matches!(second, F64) {
        return Some(F64);
    }

    if matches!(first, F32) || matches!(second, F32) {
        return Some(F32);
    }

    let first_half = matches!(first, NumericKind::F16 | NumericKind::Bf16);
    let second_half = matches!(second, NumericKind::F16 | NumericKind::Bf16);
    if first_half && second_half {
        return Some(F32);
    }

    // An integer or Bool with a half gives the half (ATen's result_type).
    if first_half {
        return Some(first);
    }
    if second_half {
        return Some(second);
    }

    let (first, second) = (as_unsigned_bool(first), as_unsigned_bool(second));
    let first_signed = first.signed();
    if first_signed == second.signed() {
        return Some(if first.bits() >= second.bits() {
            first
        } else {
            second
        });
    }

    let (signed, unsigned) = if first_signed {
        (first, second)
    } else {
        (second, first)
    };

    let needed = if signed.bits() > 2 * unsigned.bits() {
        signed.bits()
    } else {
        2 * unsigned.bits()
    };

    NumericKind::signed_of_bits(needed)
}

const fn as_unsigned_bool(kind: NumericKind) -> NumericKind {
    match kind {
        NumericKind::Bool => NumericKind::U8,
        other => other,
    }
}
