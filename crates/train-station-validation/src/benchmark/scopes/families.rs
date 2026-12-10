//! Frozen floating-family timing declarations and attributes.
use super::{Family, Kind};

const PAIR_EXPONENT: [u8; 4] = 2.5f32.to_le_bytes();
const FILL_VALUE: [u8; 4] = 0.5f32.to_le_bytes();
const LEAKY_SLOPE: [u8; 4] = 0.01f32.to_le_bytes();
const GELU_ERF: [u8; 1] = [0];
const GELU_TANH: [u8; 1] = [1];
const CLAMP_BOUNDS: [u8; 8] = [0x00, 0x00, 0x40, 0xc0, 0x00, 0x00, 0x40, 0x40];
pub(super) const SOFTMAX_LAST: [u8; 8] = (-1i64).to_le_bytes();
pub(super) const SOFTMAX_OUTER: [u8; 8] = [0; 8];

const fn family(name: &'static str, kind: Kind) -> Family {
    Family {
        name,
        case_name: None,
        kind,
        attributes: &[],
        flops_per_element: None,
    }
}

/// Polynomial FLOPs per element (arithmetic, from the kernel bodies).
const fn unary(name: &'static str, flops: u32) -> Family {
    Family {
        name,
        case_name: None,
        kind: Kind::Unary,
        attributes: &[],
        flops_per_element: Some(flops),
    }
}

const REDUCE_LAST: [u8; 13] = [
    0, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];
const NORM_LAST: [u8; 17] = [
    0x00, 0x00, 0x00, 0x40, 0, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];
const VAR_LAST: [u8; 21] = [
    1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];
const LSE_LAST: [u8; 9] = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0];

pub(super) const FAMILIES: [Family; 88] = [
    family("add_f64", Kind::Binary),
    family("sub_f64", Kind::Binary),
    family("mul_f64", Kind::Binary),
    family("div_f64", Kind::Binary),
    family("square_f64", Kind::Unary),
    family("sum_f64", Kind::Reduce),
    family("matmul_f64", Kind::Matmul),
    family("cast_f32_to_f64", Kind::Unary),
    family("cast_f64_to_f32", Kind::Unary),
    family("add", Kind::Binary),
    family("sub", Kind::Binary),
    family("mul", Kind::Binary),
    family("div", Kind::Binary),
    family("pow", Kind::Binary),
    Family {
        attributes: &PAIR_EXPONENT,
        ..family("pow_scalar", Kind::Unary)
    },
    family("fmod", Kind::Binary),
    family("square", Kind::Unary),
    family("sum", Kind::Reduce),
    Family {
        attributes: &REDUCE_LAST,
        ..family("sum_dims", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("product", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("mean", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("min", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("max", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("argmin", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("argmax", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("any", Kind::Reduce)
    },
    Family {
        attributes: &REDUCE_LAST,
        ..family("all", Kind::Reduce)
    },
    Family {
        attributes: &NORM_LAST,
        ..family("norm", Kind::Reduce)
    },
    Family {
        attributes: &VAR_LAST,
        ..family("var", Kind::Reduce)
    },
    Family {
        attributes: &VAR_LAST,
        ..family("std", Kind::Reduce)
    },
    Family {
        attributes: &LSE_LAST,
        ..family("logsumexp", Kind::Reduce)
    },
    Family {
        attributes: &SOFTMAX_LAST,
        ..family("log_softmax", Kind::Unary)
    },
    Family {
        attributes: &SOFTMAX_LAST,
        ..family("cumsum", Kind::Unary)
    },
    Family {
        attributes: &SOFTMAX_LAST,
        ..family("cumprod", Kind::Unary)
    },
    family("matmul", Kind::Matmul),
    family("eq", Kind::Binary),
    family("ne", Kind::Binary),
    family("lt", Kind::Binary),
    family("le", Kind::Binary),
    family("gt", Kind::Binary),
    family("ge", Kind::Binary),
    family("logical_and", Kind::Binary),
    family("logical_or", Kind::Binary),
    family("logical_not", Kind::Unary),
    family("copy", Kind::Binary),
    Family {
        attributes: &FILL_VALUE,
        ..family("fill", Kind::Unary)
    },
    unary("exp", 18),
    unary("exp2", 16),
    unary("expm1", 30),
    unary("log", 38),
    unary("log2", 40),
    unary("log10", 42),
    unary("log1p", 46),
    unary("sqrt", 1),
    unary("rsqrt", 2),
    unary("reciprocal", 1),
    unary("abs", 0),
    unary("neg", 0),
    unary("sign", 0),
    unary("sin", 20),
    unary("cos", 20),
    unary("tan", 28),
    unary("asin", 24),
    unary("acos", 24),
    unary("atan", 22),
    family("atan2", Kind::Binary),
    family("logaddexp", Kind::Binary),
    family("maximum", Kind::Binary),
    family("minimum", Kind::Binary),
    family("isfinite", Kind::Unary),
    family("isnan", Kind::Unary),
    family("isinf", Kind::Unary),
    unary("sinh", 24),
    unary("cosh", 22),
    unary("tanh", 24),
    unary("asinh", 28),
    unary("acosh", 28),
    unary("atanh", 26),
    unary("erf", 30),
    unary("erfc", 32),
    unary("relu", 1),
    Family {
        attributes: &LEAKY_SLOPE,
        ..unary("leaky_relu", 2)
    },
    unary("sigmoid", 8),
    unary("silu", 10),
    Family {
        attributes: &GELU_ERF,
        ..unary("gelu", 12)
    },
    Family {
        attributes: &GELU_TANH,
        case_name: Some("gelu-tanh"),
        ..unary("gelu", 12)
    },
    Family {
        attributes: &CLAMP_BOUNDS,
        ..unary("clamp", 2)
    },
    Family {
        attributes: &SOFTMAX_LAST,
        ..unary("softmax", 8)
    },
];
