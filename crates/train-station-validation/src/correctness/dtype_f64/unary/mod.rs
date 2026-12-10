//! Scenario tables of the F64 unary families: the sign-class families `abs_f64`, `neg_f64` and
//! `sign_f64`, and the exponential family `exp_f64`, `exp2_f64` and `expm1_f64`.
//!
//! The three operations are exact: a value is the input with its sign bit cleared, flipped, or
//! one of `-1`, `0`, `1`. The gradient is the seed times `sign(x)`, the negated seed, or zero, so
//! every target is a bit pattern and a finite seed keeps the gradient finite even where the
//! input is infinite, NaN or a signed zero. The exponential family is scored against the host
//! libm within `EXP_DEPTH` roundings (see the F64 oracle); its special rows cover both infinities,
//! NaNs, both zeros, the overflow and underflow thresholds and the tiny and large arguments. The
//! logarithm family (`log_f64`, `log2_f64`, `log10_f64`, `log1p_f64`) is scored the same way; its
//! special rows cover zeros, negative arguments, both infinities, NaNs, subnormals, the arguments
//! around `1` (`-1` for `log1p`) and both ends of the finite range.

mod activation;
mod inverse_hyper;
mod root_trig;

pub(super) use self::activation::activation_family;
pub(super) use self::inverse_hyper::inverse_hyper_family;
pub(super) use self::root_trig::root_trig_family;

use super::{Operand, Scenario};
use crate::correctness::dtype_f64::values::{
    Stream, TEAM_ELEMENTS, TEAM_GRAD_ELEMENTS, TILE_WIDTHS, WIDTHS, non_finite_left, ordinary,
};

/// Both zeros, both infinities, NaNs of both signs, the extremes and values on either side of
/// one: the 16 inputs on which the three operations differ.
fn special() -> Vec<f64> {
    [
        non_finite_left(),
        vec![5e-324, -5e-324, 1.0e200, -1.0e200, 1.0e154, 3.0, -0.0],
    ]
    .concat()
}

/// Scenarios of `abs_f64`, `neg_f64` and `sign_f64`.
pub(super) fn sign_family(family: &str) -> Vec<Scenario> {
    let one =
        |count: usize, seed: u64| vec![Operand::wide("input", &[count], ordinary(count, seed))];

    let mut out = vec![
        Scenario::forward("contiguous", one(6, 1)),
        Scenario::forward(
            "special_values",
            vec![Operand::wide("input", &[16], special())],
        ),
        Scenario::forward(
            "view",
            vec![Operand::wide("input", &[3, 4], ordinary(12, 2)).transposed()],
        ),
        Scenario::forward(
            "offset",
            vec![Operand::wide("input", &[17], ordinary(17, 3)).offset(1)],
        ),
        Scenario::forward(
            "expanded",
            vec![Operand::wide("input", &[1, 5], ordinary(5, 4)).expanded(&[4, 5])],
        ),
    ];

    for &count in WIDTHS {
        out.push(Scenario::forward(
            format!("width_{count}"),
            one(count, 20 + count as u64),
        ));
    }

    for &count in TILE_WIDTHS {
        out.push(Scenario::forward(
            format!("tile_{count}"),
            one(count, 40 + count as u64),
        ));
    }

    out.push(Scenario::forward("large_team", one(TEAM_ELEMENTS, 60)));
    out.push(Scenario::forward("automatic", one(4, 63)).dispatch());

    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp(family, name, operands);
    out.push(vjp(
        "same_shape",
        vec![Operand::wide("input", &[6], ordinary(6, 91)).tracked()],
    ));
    out.push(vjp(
        "special_values",
        vec![Operand::wide("input", &[16], special()).tracked()],
    ));
    out.push(vjp(
        "view",
        vec![
            Operand::wide("input", &[3, 4], ordinary(12, 92))
                .transposed()
                .tracked(),
        ],
    ));
    out.push(vjp(
        "expanded",
        vec![
            Operand::wide("input", &[1, 5], ordinary(5, 93))
                .expanded(&[4, 5])
                .tracked(),
        ],
    ));
    out.push(vjp(
        "team4_grad",
        vec![
            Operand::wide(
                "input",
                &[TEAM_GRAD_ELEMENTS],
                ordinary(TEAM_GRAD_ELEMENTS, 94),
            )
            .tracked(),
        ],
    ));

    out
}

/// Arguments of the exponential family that tell its branches apart: both infinities, NaNs of both
/// signs, both zeros, the smallest subnormals and tiny values (`expm1` keeps them, `exp` rounds to
/// one), moderate values of both signs, and the overflow and underflow thresholds of `family`.
/// `finite_vjp` swaps the largest argument for one whose gradient stays finite for every seed.
fn exp_special(family: &str, finite_vjp: bool) -> Vec<f64> {
    let thresholds: [f64; 7] = if family == "exp2_f64" {
        [1023.0, 1024.0, -1022.0, -1074.0, -1080.0, 1.0e300, -1.0e300]
    } else {
        [
            if finite_vjp { 700.0 } else { 709.0 },
            710.0,
            -708.0,
            -745.0,
            -746.0,
            1.0e300,
            -1.0e300,
        ]
    };

    let mut values = non_finite_left();
    values.truncate(2);
    values.extend([f64::NEG_INFINITY, f64::INFINITY, -0.0, 0.0]);
    values.extend([1.0e-300, -1.0e-300, 5e-324, -5e-324, 1.0e-10, -1.0e-10]);
    values.extend([1.0, -1.0, 0.5, 40.0, -40.0, 3.0e-7]);
    values.extend(thresholds);
    values
}

/// Scenarios of `exp_f64`, `exp2_f64` and `expm1_f64`.
pub(super) fn exp_family(family: &str) -> Vec<Scenario> {
    let one =
        |count: usize, seed: u64| vec![Operand::wide("input", &[count], ordinary(count, seed))];
    let special = |finite_vjp| {
        let values = exp_special(family, finite_vjp);
        vec![Operand::wide("input", &[values.len()], values)]
    };

    let mut out = vec![
        Scenario::forward("contiguous", one(6, 1)),
        Scenario::forward("special_values", special(false)),
        Scenario::forward(
            "view",
            vec![Operand::wide("input", &[3, 4], ordinary(12, 2)).transposed()],
        ),
        Scenario::forward(
            "offset",
            vec![Operand::wide("input", &[17], ordinary(17, 3)).offset(1)],
        ),
        Scenario::forward(
            "expanded",
            vec![Operand::wide("input", &[1, 5], ordinary(5, 4)).expanded(&[4, 5])],
        ),
    ];

    for &count in WIDTHS {
        out.push(Scenario::forward(
            format!("width_{count}"),
            one(count, 20 + count as u64),
        ));
    }

    for &count in TILE_WIDTHS {
        out.push(Scenario::forward(
            format!("tile_{count}"),
            one(count, 40 + count as u64),
        ));
    }

    out.push(Scenario::forward("large_team", one(TEAM_ELEMENTS, 60)));
    out.push(Scenario::forward("automatic", one(4, 63)).dispatch());

    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp(family, name, operands);
    out.push(vjp(
        "same_shape",
        vec![Operand::wide("input", &[6], ordinary(6, 91)).tracked()],
    ));
    let values = exp_special(family, true);
    out.push(vjp(
        "special_values",
        vec![Operand::wide("input", &[values.len()], values).tracked()],
    ));
    out.push(vjp(
        "view",
        vec![
            Operand::wide("input", &[3, 4], ordinary(12, 92))
                .transposed()
                .tracked(),
        ],
    ));
    out.push(vjp(
        "expanded",
        vec![
            Operand::wide("input", &[1, 5], ordinary(5, 93))
                .expanded(&[4, 5])
                .tracked(),
        ],
    ));
    out.push(vjp(
        "team4_grad",
        vec![
            Operand::wide(
                "input",
                &[TEAM_GRAD_ELEMENTS],
                ordinary(TEAM_GRAD_ELEMENTS, 94),
            )
            .tracked(),
        ],
    ));

    out
}

/// Arguments of the logarithm family in the domain of `family`, spread over six magnitude bands
/// (ordinary, just around `1`, small, large, tiny, huge) so the argument reduction, the near-one
/// cancellation and the exponent split are all met. `log1p_f64` shifts each value down by one, so
/// its band around `1` is the arguments near `0` and its small band lies just above `-1`; the
/// tiny band is left as is.
fn log_domain(family: &str, count: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream::new(seed);
    (0..count)
        .map(|index| {
            let (low, high) = match index % 6 {
                0 => (0.5, 4.0),
                1 => (0.999, 1.001),
                2 => (1.0e-3, 2.0e-3),
                3 => (1.0e6, 1.0e7),
                4 => (1.0e-200, 2.0e-200),
                _ => (1.0e200, 2.0e200),
            };
            let value = stream.signed(low, high).abs();
            // The tiny band stays tiny: `1 + x` must not absorb it into `-1`.
            if family == "log1p_f64" && index % 6 != 4 {
                value - 1.0
            } else {
                value
            }
        })
        .collect()
}

/// Arguments of the logarithm family that tell its branches apart: both infinities, NaNs of both
/// signs, both zeros, negative arguments, one and its neighbors (`-1` and its neighbors for
/// `log1p`), the smallest subnormal and the subnormal and normal boundaries, and the largest
/// finite value. `finite_vjp` drops the subnormals, whose reciprocal overflows or loses digits to
/// the `x * ln 2` scale, so the gradient of every element is a finite, well-scaled quotient.
fn log_special(family: &str, finite_vjp: bool) -> Vec<f64> {
    let mut values = non_finite_left();
    values.truncate(2);
    values.extend([f64::NEG_INFINITY, f64::INFINITY, -0.0, 0.0]);
    values.extend([-1.0, -2.5, -1.0e-300, -f64::MAX]);

    let subnormals = [5e-324, 1.0e-310, f64::MIN_POSITIVE / 2.0];
    if family == "log1p_f64" {
        let below = f64::from_bits((-1.0f64).to_bits() + 1);
        let above = f64::from_bits((-1.0f64).to_bits() - 1);
        values.extend([-1.0 + 1.0e-12, below, above, 1.0, 1.0e-300, -1.0e-10]);
        if !finite_vjp {
            values.extend(subnormals);
            values.extend([-5e-324, f64::MAX]);
        }
    } else {
        let below = f64::from_bits(1.0f64.to_bits() - 1);
        let above = f64::from_bits(1.0f64.to_bits() + 1);
        values.extend([1.0, below, above, 2.0, 0.5, 10.0, 1.0e-300]);
        if !finite_vjp {
            values.extend(subnormals);
            values.extend([f64::MIN_POSITIVE, f64::MAX]);
        }
    }

    values
}

/// Scenarios of `log_f64`, `log2_f64`, `log10_f64` and `log1p_f64`.
pub(super) fn log_family(family: &str) -> Vec<Scenario> {
    let one = |count: usize, seed: u64| {
        vec![Operand::wide(
            "input",
            &[count],
            log_domain(family, count, seed),
        )]
    };
    let special = |finite_vjp| {
        let values = log_special(family, finite_vjp);
        vec![Operand::wide("input", &[values.len()], values)]
    };

    let mut out = vec![
        Scenario::forward("contiguous", one(6, 1)),
        Scenario::forward("special_values", special(false)),
        Scenario::forward(
            "view",
            vec![Operand::wide("input", &[3, 4], log_domain(family, 12, 2)).transposed()],
        ),
        Scenario::forward(
            "offset",
            vec![Operand::wide("input", &[17], log_domain(family, 17, 3)).offset(1)],
        ),
        Scenario::forward(
            "expanded",
            vec![Operand::wide("input", &[1, 5], log_domain(family, 5, 4)).expanded(&[4, 5])],
        ),
    ];

    for &count in WIDTHS {
        out.push(Scenario::forward(
            format!("width_{count}"),
            one(count, 20 + count as u64),
        ));
    }

    for &count in TILE_WIDTHS {
        out.push(Scenario::forward(
            format!("tile_{count}"),
            one(count, 40 + count as u64),
        ));
    }

    out.push(Scenario::forward("large_team", one(TEAM_ELEMENTS, 60)));
    out.push(Scenario::forward("automatic", one(4, 63)).dispatch());

    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp(family, name, operands);
    out.push(vjp(
        "same_shape",
        vec![Operand::wide("input", &[6], log_domain(family, 6, 91)).tracked()],
    ));
    let values = log_special(family, true);
    out.push(vjp(
        "special_values",
        vec![Operand::wide("input", &[values.len()], values).tracked()],
    ));
    out.push(vjp(
        "view",
        vec![
            Operand::wide("input", &[3, 4], log_domain(family, 12, 92))
                .transposed()
                .tracked(),
        ],
    ));
    out.push(vjp(
        "expanded",
        vec![
            Operand::wide("input", &[1, 5], log_domain(family, 5, 93))
                .expanded(&[4, 5])
                .tracked(),
        ],
    ));
    out.push(vjp(
        "team4_grad",
        vec![
            Operand::wide(
                "input",
                &[TEAM_GRAD_ELEMENTS],
                log_domain(family, TEAM_GRAD_ELEMENTS, 94),
            )
            .tracked(),
        ],
    ));

    out
}

/// The scenario set of one same-shape unary family from its argument generators.
fn family_scenarios(
    family: &str,
    domain: fn(&str, usize, u64) -> Vec<f64>,
    special_values: fn(&str, bool) -> Vec<f64>,
) -> Vec<Scenario> {
    let one = |count: usize, seed: u64| {
        vec![Operand::wide(
            "input",
            &[count],
            domain(family, count, seed),
        )]
    };
    let special = |finite_vjp| {
        let values = special_values(family, finite_vjp);
        vec![Operand::wide("input", &[values.len()], values)]
    };

    let mut out = vec![
        Scenario::forward("contiguous", one(6, 1)),
        Scenario::forward("special_values", special(false)),
        Scenario::forward(
            "view",
            vec![Operand::wide("input", &[3, 4], domain(family, 12, 2)).transposed()],
        ),
        Scenario::forward(
            "offset",
            vec![Operand::wide("input", &[17], domain(family, 17, 3)).offset(1)],
        ),
        Scenario::forward(
            "expanded",
            vec![Operand::wide("input", &[1, 5], domain(family, 5, 4)).expanded(&[4, 5])],
        ),
    ];

    for &count in WIDTHS {
        out.push(Scenario::forward(
            format!("width_{count}"),
            one(count, 20 + count as u64),
        ));
    }

    for &count in TILE_WIDTHS {
        out.push(Scenario::forward(
            format!("tile_{count}"),
            one(count, 40 + count as u64),
        ));
    }

    out.push(Scenario::forward("large_team", one(TEAM_ELEMENTS, 60)));
    out.push(Scenario::forward("automatic", one(4, 63)).dispatch());

    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp(family, name, operands);
    out.push(vjp(
        "same_shape",
        vec![Operand::wide("input", &[6], domain(family, 6, 91)).tracked()],
    ));
    let values = special_values(family, true);
    out.push(vjp(
        "special_values",
        vec![Operand::wide("input", &[values.len()], values).tracked()],
    ));
    out.push(vjp(
        "view",
        vec![
            Operand::wide("input", &[3, 4], domain(family, 12, 92))
                .transposed()
                .tracked(),
        ],
    ));
    out.push(vjp(
        "expanded",
        vec![
            Operand::wide("input", &[1, 5], domain(family, 5, 93))
                .expanded(&[4, 5])
                .tracked(),
        ],
    ));
    out.push(vjp(
        "team4_grad",
        vec![
            Operand::wide(
                "input",
                &[TEAM_GRAD_ELEMENTS],
                domain(family, TEAM_GRAD_ELEMENTS, 94),
            )
            .tracked(),
        ],
    ));

    out
}
