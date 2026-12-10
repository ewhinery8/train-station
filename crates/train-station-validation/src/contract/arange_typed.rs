//! Typed `arange` wire beside the fixed 48-byte constructor wire. The constructor wire stays
//! I64-only; this one names the source element kind, the exact bound payloads, the requested
//! output dtype and the placement, so the typed `Tensor::arange{,_with}` boundary is reachable.
//!
//! Layout, little endian, 64 bytes: `tag u32 | source code u32 | target code u32 (0: native) |
//! placement u32 | start 16 | end 16 | step 16`. Codes are the fixture dtype codes. A payload is
//! the bound's raw bits widened to 128: two's complement sign extension for signed integers,
//! zero extension for unsigned integers and floating bits. Only the canonical widening decodes,
//! so every request has one encoding.
//!
//! Dtype visibility: the output frame carries shape and bytes only, so the requested dtype
//! travels in this request (the judge decodes by it) and the candidate adapter refuses any
//! output whose dtype differs from it. I64 bytes can never stand in for U64 or F64 bytes.
use train_station::{
    Arange, BF16_DTYPE, Bf16, BuiltinCpuProvider, Dtype, Element, F16, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Runtime, Tensor,
    TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

use crate::contract::{OperationContract, ValidationOperation, operation_error};
use crate::{ValidationError, ValidationErrorKind};

const WIRE_BYTES: usize = 64;
const WIRE_TAG: u32 = 1;

/// Output and source dtype names of the typed contract: every built-in real and integer dtype.
const ARANGE_DTYPES: &[&str] = &[
    "i8", "i16", "i32", "i64", "i128", "u8", "u16", "u32", "u64", "u128", "f16", "bf16", "f32",
    "f64",
];

fn setup(message: &'static str) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Setup, message)
}

/// A built-in real or integer element kind, as a typed `arange` source or output dtype.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RangeKind {
    I8,
    I16,
    I32,
    I64,
    I128,
    U8,
    U16,
    U32,
    U64,
    U128,
    F16,
    Bf16,
    F32,
    F64,
}

impl RangeKind {
    /// Every kind in wire-code order of `ARANGE_DTYPES`.
    pub const ALL: [Self; 14] = [
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::I128,
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::U128,
        Self::F16,
        Self::Bf16,
        Self::F32,
        Self::F64,
    ];

    /// Shim/fixture dtype code of the kind.
    #[inline]
    pub const fn code(self) -> u32 {
        match self {
            Self::F32 => 1,
            Self::I64 => 3,
            Self::F64 => 4,
            Self::I8 => 5,
            Self::U8 => 6,
            Self::I16 => 7,
            Self::U16 => 8,
            Self::I32 => 9,
            Self::U32 => 10,
            Self::U64 => 11,
            Self::I128 => 12,
            Self::U128 => 13,
            Self::F16 => 14,
            Self::Bf16 => 15,
        }
    }

    /// The kind for a wire code, or `None` for an unknown code.
    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::F32),
            3 => Some(Self::I64),
            4 => Some(Self::F64),
            5 => Some(Self::I8),
            6 => Some(Self::U8),
            7 => Some(Self::I16),
            8 => Some(Self::U16),
            9 => Some(Self::I32),
            10 => Some(Self::U32),
            11 => Some(Self::U64),
            12 => Some(Self::I128),
            13 => Some(Self::U128),
            14 => Some(Self::F16),
            15 => Some(Self::Bf16),
            _ => None,
        }
    }

    /// The storage dtype of the kind.
    #[inline]
    pub const fn dtype(self) -> &'static Dtype {
        match self {
            Self::I8 => &I8_DTYPE,
            Self::I16 => &I16_DTYPE,
            Self::I32 => &I32_DTYPE,
            Self::I64 => &I64_DTYPE,
            Self::I128 => &I128_DTYPE,
            Self::U8 => &U8_DTYPE,
            Self::U16 => &U16_DTYPE,
            Self::U32 => &U32_DTYPE,
            Self::U64 => &U64_DTYPE,
            Self::U128 => &U128_DTYPE,
            Self::F16 => &F16_DTYPE,
            Self::Bf16 => &BF16_DTYPE,
            Self::F32 => &F32_DTYPE,
            Self::F64 => &F64_DTYPE,
        }
    }

    /// True when `bits` is the canonical 128-bit widening of one value of this kind.
    pub const fn admits(self, bits: u128) -> bool {
        let signed = bits as i128;
        match self {
            Self::I8 => signed >= i8::MIN as i128 && signed <= i8::MAX as i128,
            Self::I16 => signed >= i16::MIN as i128 && signed <= i16::MAX as i128,
            Self::I32 => signed >= i32::MIN as i128 && signed <= i32::MAX as i128,
            Self::I64 => signed >= i64::MIN as i128 && signed <= i64::MAX as i128,
            Self::I128 | Self::U128 => true,
            Self::U8 => bits <= u8::MAX as u128,
            Self::U16 | Self::F16 | Self::Bf16 => bits <= u16::MAX as u128,
            Self::U32 | Self::F32 => bits <= u32::MAX as u128,
            Self::U64 | Self::F64 => bits <= u64::MAX as u128,
        }
    }
}

/// Where the typed call places its output, through `TensorOptions::device`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RangePlacement {
    /// No device in the options: the entered runtime's constructor placement.
    Unplaced,
    /// The entered runtime's registered CPU device.
    RegisteredCpu,
    /// The CPU device of a second runtime, which the entered runtime does not register.
    UnregisteredDevice,
}

impl RangePlacement {
    const fn code(self) -> u32 {
        match self {
            Self::Unplaced => 0,
            Self::RegisteredCpu => 1,
            Self::UnregisteredDevice => 2,
        }
    }

    const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Unplaced),
            1 => Some(Self::RegisteredCpu),
            2 => Some(Self::UnregisteredDevice),
            _ => None,
        }
    }
}

/// One typed `arange` request: source kind, exact bound bits, requested dtype and placement.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TypedArange {
    source: RangeKind,
    target: Option<RangeKind>,
    placement: RangePlacement,
    start: u128,
    end: u128,
    step: u128,
}

impl TypedArange {
    /// Builds a request from canonical bound bits; a payload the source kind cannot hold is
    /// refused, so the wire never carries two encodings of one value.
    pub fn try_new(
        source: RangeKind,
        bounds: [u128; 3],
        (target, placement): (Option<RangeKind>, RangePlacement),
    ) -> Result<Self, ValidationError> {
        if bounds.iter().any(|&bits| !source.admits(bits)) {
            return Err(setup("typed arange bound is not canonical for its source"));
        }

        Ok(Self {
            source,
            target,
            placement,
            start: bounds[0],
            end: bounds[1],
            step: bounds[2],
        })
    }

    /// The kind of the range endpoints.
    #[inline]
    pub const fn source(&self) -> RangeKind {
        self.source
    }

    /// The requested output kind, if one is named.
    #[inline]
    pub const fn target(&self) -> Option<RangeKind> {
        self.target
    }

    /// Where the range is placed.
    #[inline]
    pub const fn placement(&self) -> RangePlacement {
        self.placement
    }

    /// Start, end and step bits.
    #[inline]
    pub const fn bounds(&self) -> [u128; 3] {
        [self.start, self.end, self.step]
    }

    /// The kind of the requested output: the target, else the source's native kind.
    #[inline]
    pub const fn output(&self) -> RangeKind {
        match self.target {
            Some(target) => target,
            None => self.source,
        }
    }

    /// Encodes the range as its tagged wire bytes.
    pub fn encode(&self) -> Vec<u8> {
        let target_code = self.target.map_or(0, RangeKind::code);
        let mut bytes = Vec::with_capacity(WIRE_BYTES);

        bytes.extend(WIRE_TAG.to_le_bytes());
        bytes.extend(self.source.code().to_le_bytes());
        bytes.extend(target_code.to_le_bytes());
        bytes.extend(self.placement.code().to_le_bytes());
        for bits in self.bounds() {
            bytes.extend(bits.to_le_bytes());
        }

        bytes
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        if bytes.len() != WIRE_BYTES {
            return Err(setup("typed arange attributes require 64 bytes"));
        }

        let word = |index: usize| {
            u32::from_le_bytes(
                bytes[index * 4..index * 4 + 4]
                    .try_into()
                    .expect("checked attribute width"),
            )
        };
        let payload = |index: usize| {
            u128::from_le_bytes(
                bytes[16 + index * 16..32 + index * 16]
                    .try_into()
                    .expect("checked attribute width"),
            )
        };

        if word(0) != WIRE_TAG {
            return Err(setup("typed arange attributes carry an unknown tag"));
        }

        let source =
            RangeKind::from_code(word(1)).ok_or_else(|| setup("typed arange source kind"))?;
        let target = match word(2) {
            0 => None,
            code => {
                Some(RangeKind::from_code(code).ok_or_else(|| setup("typed arange target dtype"))?)
            }
        };
        let placement = RangePlacement::from_code(word(3))
            .ok_or_else(|| setup("typed arange placement is not defined"))?;

        Self::try_new(
            source,
            [payload(0), payload(1), payload(2)],
            (target, placement),
        )
        .map_err(|_| setup("typed arange bound is not canonical for its source"))
    }

    fn options(&self) -> Result<TensorOptions, ValidationError> {
        let options = TensorOptions::new(self.output().dtype());

        match self.placement {
            RangePlacement::Unplaced => Ok(options),
            RangePlacement::RegisteredCpu => {
                let runtime = train_station::default_runtime().map_err(operation_error)?;
                let device = *runtime
                    .cpu_device()
                    .ok_or_else(|| setup("typed arange runtime has no CPU device"))?;

                Ok(options.with_device(device))
            }
            RangePlacement::UnregisteredDevice => {
                let other = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .and_then(|builder| builder.build())
                    .map_err(|error| {
                        ValidationError::new(ValidationErrorKind::Setup, error.to_string())
                    })?;
                let device = *other
                    .cpu_device()
                    .ok_or_else(|| setup("typed arange foreign runtime has no CPU device"))?;

                Ok(options.with_device(device))
            }
        }
    }

    /// `Tensor::arange` for the bare native call, `Tensor::arange_with` for any option.
    fn build<T: Element>(&self, [start, end, step]: [T; 3]) -> Result<Tensor, ValidationError> {
        let spec = Arange::new(start, end, step);

        if self.target.is_none() && self.placement == RangePlacement::Unplaced {
            return Tensor::arange(spec).map_err(operation_error);
        }

        Tensor::arange_with(spec, self.options()?).map_err(operation_error)
    }

    fn call(&self) -> Result<Tensor, ValidationError> {
        let bits = self.bounds();

        macro_rules! signed {
            ($ty:ty) => {
                self.build(bits.map(|bits| bits as i128 as $ty))
            };
        }

        macro_rules! unsigned {
            ($ty:ty) => {
                self.build(bits.map(|bits| bits as $ty))
            };
        }

        macro_rules! half {
            ($ty:ty) => {
                self.build(bits.map(|bits| <$ty>::from_bits(bits as u16)))
            };
        }

        match self.source {
            RangeKind::I8 => signed!(i8),
            RangeKind::I16 => signed!(i16),
            RangeKind::I32 => signed!(i32),
            RangeKind::I64 => signed!(i64),
            RangeKind::I128 => signed!(i128),
            RangeKind::U8 => unsigned!(u8),
            RangeKind::U16 => unsigned!(u16),
            RangeKind::U32 => unsigned!(u32),
            RangeKind::U64 => unsigned!(u64),
            RangeKind::U128 => unsigned!(u128),
            RangeKind::F16 => half!(F16),
            RangeKind::Bf16 => half!(Bf16),
            RangeKind::F32 => self.build(bits.map(|bits| f32::from_bits(bits as u32))),
            RangeKind::F64 => self.build(bits.map(|bits| f64::from_bits(bits as u64))),
        }
    }
}

/// Typed `arange`, registered as the second semantic version of the family `arange`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct ArangeTypedValidation;

impl ValidationOperation for ArangeTypedValidation {
    type Attributes = TypedArange;

    fn contract() -> OperationContract {
        OperationContract::new("arange", "typed-1.0.0")
            .reference("torch.arange@2.14.0")
            .shape_grammar("explicit_constructor")
            .dtypes(ARANGE_DTYPES)
            .devices(&["cpu"])
    }

    fn candidate(
        attributes: &TypedArange,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        if !inputs.is_empty() {
            return Err(setup("construction takes no inputs"));
        }

        let output = attributes.call()?;
        require_output_dtype(&output, attributes.output())?;

        Ok(vec![output])
    }
}

/// The output frame has no dtype, so the adapter is where a wrong dtype becomes visible.
fn require_output_dtype(output: &Tensor, requested: RangeKind) -> Result<(), ValidationError> {
    if output.dtype().name() != requested.dtype().name() {
        return Err(setup(
            "typed arange produced a dtype other than the request",
        ));
    }

    Ok(())
}

/// True for the typed wire, which the timed paths do not support.
pub(crate) fn is_typed_arange(name: &str, version: &str) -> bool {
    name == "arange" && version == ArangeTypedValidation::contract().semantic_version()
}

#[cfg(test)]
mod tests;
