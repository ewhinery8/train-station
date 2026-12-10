//! Half rows of `gelu` (both approximations), `leaky_relu` (f32 slope) and `clamp` (f32 bounds).
//!
//! Each row is one attribute class over a grid of arguments exact in both half dtypes. The value
//! is the host result in F64 narrowed to F32 and rounded once to the half dtype (the candidate
//! rounds an F32 result once). `gelu` gradients come from the host slope the same way; the
//! `leaky_relu` value and slope product are the F32 product (slope as an f32) rounded once; `clamp` rounds each bound to the half dtype first (ATen's checked scalar conversion)
//! and passes the seed strictly between the rounded bounds, `+0` elsewhere.
//!
//! The `gelu` grids stay where ATen's float chain is exact: Erf `x > -0.5` (its gradient
//! cancels below), Tanh `-0.7 < x < 3.5`; rows keep no argument with a NaN value or gradient (the
//! payloads differ; the F32 and F64 rows and the core binaries keep the NaN classes).
use super::{Fixture, Scenario, decode, encode, operand, packed};
use crate::correctness::oracle::{
    gelu_erf_f64, gelu_erf_grad_f64, gelu_tanh_f64, gelu_tanh_grad_f64,
};

pub(super) const FAMILIES: [&str; 3] = ["gelu", "leaky_relu", "clamp"];

/// Rounds an F32 value to the half dtype and back.
fn rounded(value: f32, brain: bool) -> f32 {
    decode(encode(f64::from(value), brain), brain) as f32
}

/// One attribute class: its name, attribute bytes and the host value and gradient (at seed
/// `-0.5`) of an argument, before the half rounding of the result.
struct Class {
    name: &'static str,
    attributes: Vec<u8>,
    values: Vec<f32>,
    value: Box<dyn Fn(f32, bool) -> f32>,
    gradient: Box<dyn Fn(f32, bool) -> f32>,
}

const SEED: f32 = -0.5;

fn gelu_class(tanh: bool) -> Class {
    // Dyadic arguments, exact in both half dtypes.
    let mut values = vec![
        -0.0,
        0.0,
        2f32.powi(-24),
        -(2f32.powi(-24)),
        2f32.powi(-14),
        2f32.powi(-8),
        -(2f32.powi(-8)),
        0.25,
        -0.25,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        -0.375,
        0.375,
        0.75,
        1.25,
        1.75,
        2.5,
        3.25,
        -0.125,
    ];

    if tanh {
        values.extend([-0.5, -0.625]);
    } else {
        values.extend([4.0, 6.0, 10.0, 20.0, 100.0, f32::INFINITY]);
    }

    Class {
        name: if tanh { "gelu_tanh" } else { "gelu_erf" },
        attributes: vec![u8::from(tanh)],
        values,
        value: Box::new(move |a, _| {
            let x = f64::from(a);
            (if tanh {
                gelu_tanh_f64(x)
            } else {
                gelu_erf_f64(x)
            }) as f32
        }),
        gradient: Box::new(move |a, _| {
            let x = f64::from(a);
            (if tanh {
                gelu_tanh_grad_f64(x, f64::from(SEED))
            } else {
                gelu_erf_grad_f64(x, f64::from(SEED))
            }) as f32
        }),
    }
}

/// Arguments of `leaky_relu` and `clamp`: both zeros and infinities, the smallest F16 subnormal,
/// one and its neighbors, and values past the F16 range.
fn linear_values() -> Vec<f32> {
    vec![
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        2f32.powi(-24),
        -(2f32.powi(-24)),
        2f32.powi(-14),
        -(2f32.powi(-14)),
        1.0,
        -1.0,
        0.5,
        -0.5,
        0.25,
        -0.25,
        0.75,
        -0.75,
        2.0,
        -2.0,
        3.0,
        -3.0,
        6.0,
        -6.0,
        100.0,
        -100.0,
        1.0e5,
        -1.0e5,
    ]
}

fn leaky_class(name: &'static str, slope: f32) -> Class {
    Class {
        name,
        attributes: slope.to_le_bytes().to_vec(),
        values: linear_values(),
        value: Box::new(move |a, _| if a > 0.0 { a } else { a * slope }),
        gradient: Box::new(move |a, _| if a > 0.0 { SEED } else { SEED * slope }),
    }
}

fn wide_leaky_class(name: &'static str, slope: f64) -> Class {
    let mut class = leaky_class(name, slope as f32);
    class.attributes = slope.to_le_bytes().to_vec();
    class
}

fn clamp_class(name: &'static str, (min, max): (f32, f32)) -> Class {
    let mut bytes = min.to_le_bytes().to_vec();
    bytes.extend(max.to_le_bytes());

    Class {
        name,
        attributes: bytes,
        values: linear_values(),
        value: Box::new(move |a, brain| {
            let (min, max) = (rounded(min, brain), rounded(max, brain));
            if a < min && min <= max {
                min
            } else if a > max || min > max {
                max
            } else {
                a
            }
        }),
        gradient: Box::new(move |a, brain| {
            let (min, max) = (rounded(min, brain), rounded(max, brain));
            if a > min && a < max { SEED } else { 0.0 }
        }),
    }
}

/// A one-sided clamp: `clamp_min` (`at_least`) or `clamp_max`. The bound rounds to the half
/// dtype first; the seed passes strictly on the kept side, `+0` elsewhere.
fn one_sided_class(name: &'static str, bound: f32, at_least: bool) -> Class {
    let (min, max) = if at_least {
        (bound, f32::INFINITY)
    } else {
        (f32::NEG_INFINITY, bound)
    };

    let mut bytes = min.to_le_bytes().to_vec();
    bytes.extend(max.to_le_bytes());
    bytes.push(if at_least { 1 } else { 2 });

    Class {
        name,
        attributes: bytes,
        values: linear_values(),
        value: Box::new(move |a, brain| {
            let bound = rounded(bound, brain);
            if at_least { a.max(bound) } else { a.min(bound) }
        }),
        gradient: Box::new(move |a, brain| {
            let bound = rounded(bound, brain);
            if (at_least && a > bound) || (!at_least && a < bound) {
                SEED
            } else {
                0.0
            }
        }),
    }
}

fn classes(family: &str) -> Vec<Class> {
    match family {
        "gelu" => vec![gelu_class(false), gelu_class(true)],
        "leaky_relu" => vec![
            leaky_class("leaky_default", 0.01),
            leaky_class("leaky_zero", 0.0),
            leaky_class("leaky_negative", -0.5),
            leaky_class("leaky_above_one", 2.5),
            leaky_class("leaky_large", 3.0e38),
            leaky_class("leaky_subnormal", f32::from_bits(0x0000_1234)),
            wide_leaky_class("leaky_wide_next_one", 1.0f64.next_up()),
            wide_leaky_class("leaky_wide_inexact", 0.1),
            wide_leaky_class("leaky_wide_underflow", 1.0e-300),
        ],
        _ => vec![
            clamp_class("clamp_default", (-3.0, 3.0)),
            clamp_class("clamp_reversed", (1.0, -1.0)),
            clamp_class("clamp_equal", (0.5, 0.5)),
            clamp_class("clamp_infinite", (f32::NEG_INFINITY, f32::INFINITY)),
            clamp_class("clamp_one_infinite", (f32::NEG_INFINITY, 0.5)),
            clamp_class("clamp_signed_zero", (-0.0, 0.0)),
            // Not representable in either half dtype: the bounds round before the compare.
            clamp_class("clamp_rounded", (-0.1, 0.7)),
            one_sided_class("clamp_min_only", 0.5, true),
            one_sided_class("clamp_max_only", 0.5, false),
            one_sided_class("clamp_min_rounded", -0.1, true),
            one_sided_class("clamp_max_rounded", 0.7, false),
            // The kept side's infinity: an infinite argument above the bound still passes.
            one_sided_class("clamp_min_infinite", f32::NEG_INFINITY, true),
            one_sided_class("clamp_max_infinite", f32::INFINITY, false),
            one_sided_class("clamp_min_open_infinity", f32::INFINITY, true),
            one_sided_class("clamp_max_open_infinity", f32::NEG_INFINITY, false),
        ],
    }
}

/// The scenarios of `family` for one half dtype.
pub(super) fn scenarios(family: &str, brain: bool) -> Vec<Scenario> {
    classes(family)
        .into_iter()
        .map(|class| {
            // The argument is what the half dtype stores (1e5 is an infinity in F16).
            let mut values: Vec<f32> = class.values.iter().map(|&a| rounded(a, brain)).collect();
            values.retain(|&a| {
                !(class.value)(a, brain).is_nan() && !(class.gradient)(a, brain).is_nan()
            });

            let count = values.len();
            let shape = [count];
            let (base, tensor) = operand("left", &values, &shape, (brain, false));

            let output: Vec<_> = values
                .iter()
                .map(|&a| rounded((class.value)(a, brain), brain))
                .collect();
            let gradient: Vec<_> = values.iter().map(|&a| (class.gradient)(a, brain)).collect();

            Scenario {
                name: format!("half_{}_{}", if brain { "bf16" } else { "f16" }, class.name),
                fixture: Fixture::new(vec![base], vec![tensor]),
                output: packed(&output, &shape, brain, false),
                gradients: vec![packed(&gradient, &shape, brain, false)],
                attributes: class.attributes,
                seed: vec![SEED; count],
                brain,
            }
        })
        .collect()
}
