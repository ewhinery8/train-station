//! Exact two-input literal generator for forward and finite backward clocks.
//!
//! The six comparisons keep their F32 all-ones operands byte for byte. `div_trunc`, `fmod`,
//! `add`, `sub`, `mul` and true `div` rows choose a dtype per operand, a value pattern and a
//! phase. A `fmod`, `remainder` or `div_floor` row takes one of the six frozen `Fmod*` panels: each element
//! is the frozen F32 leaf (`TimingPattern::input_value`) narrowed to the operand dtype (see
//! [`Pattern::Fmod`]). The second operand's layout is a fact of the item: class A is a
//! vector, class B a single `[1]` element (the original-scalar operand of `mul` and true `div`).
//! A divisor is always non-zero and finite (integers also avoid `-1`, whose truncating quotient
//! with the signed minimum would fault, and true `div` never schedules a zero integer divisor).
//! Bool is legal except on `sub`. Transposed rank-2 operands use a column-major base with
//! non-unit strides. Finite truncation panels preserve the forward panels' bytes.

use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError,
    ValidationErrorKind, ViewRecipe,
};

use crate::benchmark::scopes::WorkItem;
use crate::worker::TimingPattern;

/// How operand values vary along the flat index.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::benchmark) enum Pattern {
    /// Every element is `1`.
    Ones,
    /// Smooth, positive-divisor values.
    Varied,
    /// Alternating signs and magnitudes.
    Mixed,
    /// The Varied panel with zero operands replaced by a nonzero value, backward-only.
    TruncVaried,
    /// The Mixed panel with zero operands replaced by a nonzero value, backward-only.
    TruncMixed,
    /// Zero, signed zero, infinities, NaN, extremes, inexact and subnormal values.
    Special,
    /// A frozen `fmod` value panel (`FmodVaried` .. `FmodSpecial`), read from the F32
    /// leaf generator and narrowed per dtype:
    ///
    /// * F32 keeps the leaf bits; F64 widens it exactly (a NaN keeps its sign and payload, shifted
    ///   into the wider mantissa); F16 and BF16 round to nearest even with overflow to infinity, so
    ///   the huge dividend `0x7f7fffff` becomes infinity, the F32 subnormals become signed zeros
    ///   (a zero half divisor is a legal NaN quotient) and the library fixes the NaN payload bits.
    /// * Integers truncate toward zero and saturate to the dtype range (a NaN becomes `0`, an
    ///   infinity the extreme, unsigned values take the magnitude). A divisor keeps its sign
    ///   (signed dtypes only) and has magnitude at least `2`, so it is never `0` and never `-1`
    ///   (whose quotient with the signed minimum would fault).
    /// * Bool dividends are `value != 0` and the divisor is `true`.
    Fmod(TimingPattern),
}

/// The divisor's layout, which selects the PyTorch rounding class.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::benchmark) enum DivisorClass {
    /// Vector divisor (class A).
    Vector,
    /// Single `[1]` element (class B).
    Single,
}

impl DivisorClass {
    pub(in crate::benchmark) fn of(item: &WorkItem) -> Self {
        let count = item.dims_b[..usize::from(item.rank_b)]
            .iter()
            .map(|&extent| extent as usize)
            .product::<usize>();
        if item.rank_b == 1 && count == 1 {
            Self::Single
        } else {
            Self::Vector
        }
    }
}

/// How an operand is stored.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Storage {
    /// Row-major.
    Contiguous,
    /// The transpose view of a column-major base.
    Transposed,
    /// One leading padding element, excluded by a Slice view.
    Offset,
}

/// One literal row: the operand dtypes, the value pattern, the divisor phase and the storage.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::benchmark) struct Literal {
    dtypes: [&'static str; 2],
    pattern: Pattern,
    /// Offset into the divisor cycle; class B selects its one element with it.
    phase: usize,
    storage: Storage,
}

impl Literal {
    /// The six comparisons' operands: F32 ones.
    const COMPARISON: Self = Self::new(["f32", "f32"], Pattern::Ones, 0);

    pub(in crate::benchmark) const fn new(
        dtypes: [&'static str; 2],
        pattern: Pattern,
        phase: usize,
    ) -> Self {
        Self {
            dtypes,
            pattern,
            phase,
            storage: Storage::Contiguous,
        }
    }

    /// The same row with every rank-2 operand stored as a transpose view.
    #[inline]
    pub(in crate::benchmark) const fn transposed(mut self) -> Self {
        self.storage = Storage::Transposed;
        self
    }

    /// The same logical row read after one leading storage element.
    #[inline]
    pub(in crate::benchmark) const fn offset(mut self) -> Self {
        self.storage = Storage::Offset;
        self
    }

    /// Whether the row times non-unit-stride operands.
    #[inline]
    pub(in crate::benchmark) const fn is_strided(self) -> bool {
        matches!(self.storage, Storage::Transposed)
    }

    /// The literal an item times: its own, or ones for a comparison. `div_trunc`, `fmod`,
    /// `remainder`, `div_floor`, `add`, `sub`, `mul` and true `div` must name their dtypes and
    /// pattern so that no row silently times ones, and a `fmod`, `remainder` or `div_floor` row
    /// must use one of the frozen panels (no other operation may).
    pub(in crate::benchmark) fn of(item: &WorkItem) -> Result<Self, ValidationError> {
        let setup = |message| ValidationError::new(ValidationErrorKind::Setup, message);
        match (item.literal, item.operation) {
            (Some(literal), operation) => {
                if matches!(literal.pattern, Pattern::TruncVaried | Pattern::TruncMixed)
                    && (operation != "div_trunc"
                        || item.scope != crate::worker::TimingScope::ForwardBackward
                        || !(1..=3).contains(&item.tracking)
                        || literal.storage != Storage::Contiguous)
                {
                    return Err(setup(
                        "finite truncation panels require plain literal backward",
                    ));
                }
                let panel = match literal.pattern {
                    Pattern::Fmod(pattern) => {
                        pattern.has_value_pattern() && pattern.supports_operation("fmod")
                    }
                    _ => false,
                };
                if panel == matches!(operation, "fmod" | "remainder" | "div_floor") {
                    Ok(literal)
                } else {
                    Err(setup(
                        "fmod, remainder and div_floor literal rows use exactly the Fmod value panels",
                    ))
                }
            }
            (
                None,
                "div_trunc" | "fmod" | "remainder" | "div_floor" | "add" | "sub" | "mul" | "div",
            ) => Err(setup(
                "div_trunc, fmod, remainder, div_floor, add, sub, mul and div timing rows must name their literal dtypes and pattern",
            )),
            (None, _) => Ok(Self::COMPARISON),
        }
    }

    /// The encoded fixture, within the literal binary wire limit.
    pub(in crate::benchmark) fn encode(self, item: &WorkItem) -> Result<Vec<u8>, ValidationError> {
        if item.operation == "sub" && self.dtypes.contains(&"bool") {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "bool subtraction has no literal timing row",
            ));
        }
        let class = DivisorClass::of(item);
        let mut bases = Vec::with_capacity(2);
        let mut tensors = Vec::with_capacity(2);
        for (role, (id, rank, dimensions)) in [
            ("left", item.rank_a, item.dims_a),
            ("right", item.rank_b, item.dims_b),
        ]
        .into_iter()
        .enumerate()
        {
            let dtype = self.dtypes[role];
            let width = Element::of(dtype)?.width;
            let shape: Vec<usize> = dimensions[..usize::from(rank)]
                .iter()
                .map(|&dim| dim as usize)
                .collect();
            let count = shape.iter().product::<usize>();
            let mut strides = vec![width as isize; shape.len()];
            for axis in (1..shape.len()).rev() {
                strides[axis - 1] = strides[axis] * shape[axis] as isize;
            }
            // Class A starts its divisor cycle at zero; class B selects its one element by phase.
            let backward_scalar =
                matches!(self.pattern, Pattern::TruncVaried | Pattern::TruncMixed) && count == 1;
            let phase = if role == 1 && (class == DivisorClass::Single || backward_scalar) {
                self.phase
            } else {
                0
            };
            let bytes = self.bytes(role, (count, phase))?;
            let (base_shape, bytes, strides, view_recipe) = if self.is_strided() && shape.len() == 2
            {
                // Logical `[rows, columns]` over a `[columns, rows]` base: strides `[w, w * rows]`.
                let (rows, columns) = (shape[0], shape[1]);
                (
                    vec![columns, rows],
                    column_major(&bytes, (rows, columns), width),
                    vec![width as isize, (width * rows) as isize],
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 },
                )
            } else if self.storage == Storage::Offset && shape.len() == 1 {
                let mut padded = vec![if dtype == "bool" { 0 } else { 0xa5 }; width];
                padded.extend_from_slice(&bytes);
                (
                    vec![count + 1],
                    padded,
                    strides,
                    ViewRecipe::Slice {
                        dim: 0,
                        start: 1,
                        end: count + 1,
                    },
                )
            } else {
                (shape.clone(), bytes, strides, ViewRecipe::Identity)
            };
            let byte_offset = if matches!(view_recipe, ViewRecipe::Slice { .. }) {
                width
            } else {
                0
            };
            bases.push(StorageBase::typed(id, dtype, (base_shape, bytes)));
            tensors.push(FixtureTensor::new(
                id,
                TensorLayout {
                    shape,
                    byte_strides: strides,
                    byte_offset,
                },
                TensorIdentity {
                    base_id: id.into(),
                    leaf_id: None,
                    view_recipe,
                },
            ));
        }
        Fixture::new(bases, tensors).encode_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
    }

    fn bytes(
        self,
        role: usize,
        (count, phase): (usize, usize),
    ) -> Result<Vec<u8>, ValidationError> {
        let element = Element::of(self.dtypes[role])?;
        let mut bytes = Vec::with_capacity(count * element.width);
        for index in 0..count {
            let at = index + phase;
            if let Pattern::Fmod(panel) = self.pattern {
                element.push_leaf(&mut bytes, (panel.input_value(role, at), role));
                continue;
            }
            match element.kind {
                Kind::Float => {
                    let value = float_value(self.pattern, role, at);
                    bytes.extend_from_slice(&element.float_bytes(value));
                }
                Kind::Integer { signed } => {
                    let value =
                        integer_value(self.pattern, (role, at), (signed, element.width * 8));
                    bytes.extend_from_slice(&value.to_le_bytes()[..element.width]);
                }
                Kind::Bool => bytes.push(u8::from(
                    matches!(self.pattern, Pattern::TruncVaried | Pattern::TruncMixed)
                        || role == 1
                        || integer_value(self.pattern, (role, at), (false, 8)) != 0,
                )),
            }
        }
        Ok(bytes)
    }
}

/// Row-major `[rows, columns]` element bytes re-laid column-major (the transposed base).
fn column_major(bytes: &[u8], (rows, columns): (usize, usize), width: usize) -> Vec<u8> {
    let mut stored = vec![0; bytes.len()];
    for row in 0..rows {
        for column in 0..columns {
            let from = (row * columns + column) * width;
            let to = (column * rows + row) * width;
            stored[to..to + width].copy_from_slice(&bytes[from..from + width]);
        }
    }
    stored
}

#[derive(Clone, Copy)]
enum Kind {
    Float,
    Integer { signed: bool },
    Bool,
}

#[derive(Clone, Copy)]
struct Element {
    dtype: &'static str,
    width: usize,
    kind: Kind,
}

impl Element {
    fn of(dtype: &str) -> Result<Self, ValidationError> {
        let (name, width, kind) = match dtype {
            "f32" => ("f32", 4, Kind::Float),
            "f64" => ("f64", 8, Kind::Float),
            "bool" => ("bool", 1, Kind::Bool),
            "f16" => ("f16", 2, Kind::Float),
            "bf16" => ("bf16", 2, Kind::Float),
            "i8" => ("i8", 1, Kind::Integer { signed: true }),
            "u8" => ("u8", 1, Kind::Integer { signed: false }),
            "i16" => ("i16", 2, Kind::Integer { signed: true }),
            "u16" => ("u16", 2, Kind::Integer { signed: false }),
            "i32" => ("i32", 4, Kind::Integer { signed: true }),
            "u32" => ("u32", 4, Kind::Integer { signed: false }),
            "i64" => ("i64", 8, Kind::Integer { signed: true }),
            "u64" => ("u64", 8, Kind::Integer { signed: false }),
            _ => {
                return Err(ValidationError::new(
                    ValidationErrorKind::Setup,
                    "literal timing generator has no pattern for this dtype",
                ));
            }
        };
        Ok(Self {
            dtype: name,
            width,
            kind,
        })
    }

    /// One frozen F32 leaf narrowed to this dtype (see [`Pattern::Fmod`]).
    fn push_leaf(self, bytes: &mut Vec<u8>, (leaf, role): (f32, usize)) {
        match self.kind {
            Kind::Float => bytes.extend_from_slice(&match self.dtype {
                "f64" => widen_exactly(leaf).to_le_bytes().to_vec(),
                "f16" => train_station::F16::from_f32(leaf).0.to_le_bytes().to_vec(),
                "bf16" => train_station::Bf16::from_f32(leaf).0.to_le_bytes().to_vec(),
                _ => leaf.to_le_bytes().to_vec(),
            }),
            Kind::Integer { signed } => {
                let value = integer_leaf(leaf, role == 1, (signed, self.width * 8));
                bytes.extend_from_slice(&value.to_le_bytes()[..self.width]);
            }
            Kind::Bool => bytes.push(u8::from(role == 1 || leaf != 0.0)),
        }
    }

    /// The value rounded to this floating dtype, little endian.
    fn float_bytes(self, value: f64) -> Vec<u8> {
        match self.dtype {
            "f64" => value.to_le_bytes().to_vec(),
            "f16" => train_station::F16::from_f32(value as f32)
                .0
                .to_le_bytes()
                .to_vec(),
            "bf16" => train_station::Bf16::from_f32(value as f32)
                .0
                .to_le_bytes()
                .to_vec(),
            _ => (value as f32).to_le_bytes().to_vec(),
        }
    }
}

/// The F32 value as an F64 with the same sign and payload for a NaN, exact otherwise.
fn widen_exactly(leaf: f32) -> f64 {
    if leaf.is_nan() {
        let bits = leaf.to_bits();
        f64::from_bits(
            u64::from(bits >> 31) << 63 | 0x7ff << 52 | u64::from(bits & 0x007f_ffff) << 29,
        )
    } else {
        f64::from(leaf)
    }
}

/// The F32 leaf as a 128-bit two's complement word for an integer dtype of `bits` bits.
fn integer_leaf(leaf: f32, divisor: bool, (signed, bits): (bool, usize)) -> i128 {
    let maximum = if signed {
        (1i128 << (bits - 1)) - 1
    } else {
        (1i128 << bits) - 1
    };
    let negative = signed && leaf.is_sign_negative();
    // `as` truncates toward zero, saturates and maps NaN to zero.
    let magnitude = (leaf.abs() as i128).min(maximum);
    let magnitude = if divisor { magnitude.max(2) } else { magnitude };
    if negative { -magnitude } else { magnitude }
}

const SPECIAL_DIVIDENDS: [f64; 10] = [
    0.0,
    -0.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    65504.0,
    -65504.0,
    1.5,
    -2.5,
    3.0e-5,
];
const SPECIAL_DIVISORS: [f64; 7] = [1.0, -1.0, 0.5, 3.0, -7.0, 0.1, 65504.0];
const MIXED_DIVISORS: [f64; 6] = [0.5, 1.0, 1.5, 3.0, 7.25, 100.0];

/// Role 0 is the dividend, role 1 the divisor (always non-zero and finite).
fn float_value(pattern: Pattern, role: usize, at: usize) -> f64 {
    let value = match (pattern, role) {
        (Pattern::Ones, _) => 1.0,
        (Pattern::Varied | Pattern::TruncVaried, 0) => ((at * 37 + 11) % 2001) as f64 / 8.0 - 125.0,
        (Pattern::Varied | Pattern::TruncVaried, _) => 1.0 + ((at * 13 + 5) % 61) as f64 / 4.0,
        (Pattern::Mixed | Pattern::TruncMixed, 0) => {
            let magnitude = ((at * 29 + 7) % 997) as f64 / 4.0 + 0.25;
            if (at / 3).is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            }
        }
        (Pattern::Mixed | Pattern::TruncMixed, _) => {
            let magnitude = MIXED_DIVISORS[at % MIXED_DIVISORS.len()];
            if at.is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            }
        }
        (Pattern::Special, 0) => SPECIAL_DIVIDENDS[at % SPECIAL_DIVIDENDS.len()],
        (Pattern::Special, _) => SPECIAL_DIVISORS[at % SPECIAL_DIVISORS.len()],
        (Pattern::Fmod(_), _) => unreachable!("fmod panels are narrowed leaf by leaf"),
    };
    if matches!(pattern, Pattern::TruncVaried | Pattern::TruncMixed) && value == 0.0 {
        0.25
    } else {
        value
    }
}

/// The value as a 128-bit two's complement word; callers keep the low `bits` bits.
fn integer_value(
    pattern: Pattern,
    (role, at): (usize, usize),
    (signed, bits): (bool, usize),
) -> i128 {
    let maximum = if signed {
        (1i128 << (bits - 1)) - 1
    } else {
        (1i128 << bits) - 1
    };
    let minimum = if signed { -(1i128 << (bits - 1)) } else { 0 };
    let alternate = |value: i128, odd: bool| if signed && odd { -value } else { value };
    let value = match (pattern, role) {
        (Pattern::Ones, _) => 1,
        (Pattern::Varied | Pattern::TruncVaried, 0) => ((at * 37 + 11) % 127) as i128,
        (Pattern::Varied | Pattern::TruncVaried, _) => 1 + ((at * 13 + 5) % 61) as i128,
        (Pattern::Mixed | Pattern::TruncMixed, 0) => {
            alternate(((at * 29 + 7) % 127) as i128, (at / 3) % 2 == 1)
        }
        (Pattern::Mixed | Pattern::TruncMixed, _) => {
            // Never 0, and never -1 (its quotient with the signed minimum would fault).
            alternate(2 + ((at * 11 + 3) % 59) as i128, at % 2 == 1)
        }
        (Pattern::Special, 0) => {
            [0, 1, maximum, minimum, maximum - 1, 2, 126][at % 7].clamp(minimum, maximum)
        }
        (Pattern::Special, _) => [1, 2, 3, 7, if signed { -2 } else { 5 }, 11][at % 6],
        (Pattern::Fmod(_), _) => unreachable!("fmod panels are narrowed leaf by leaf"),
    };
    if matches!(pattern, Pattern::TruncVaried | Pattern::TruncMixed) && value == 0 {
        1
    } else {
        value
    }
}

#[cfg(test)]
mod tests;
