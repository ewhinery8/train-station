//! Scenario tables of the F64 attribute families `gelu_f64` (both approximations),
//! `leaky_relu_f64` (f32 or f64 slope) and `clamp_f64` (f32 or f64 bound pair).
//!
//! The base set (the activation layout: shapes, views, widths, tiles, a pooled size and the
//! seeded VJPs) runs at one attribute (`gelu` Erf, slope `0.01`, bounds `[-3, 3]`); each further
//! attribute class adds a special-value forward row and a seeded VJP row, and `gelu` Tanh adds
//! the layout rows that exercise its own body. `gelu` arguments stay where ATen's rounded
//! `1 + erf` / `1 + tanh` chain is exact (Erf value `x > -2`, gradient `x > -0.5`; Tanh value
//! `x > -2`, gradient `-0.7 < x < 3.5`, no infinity or huge argument): below those the library is
//! accurate and ATen is not (the core binary `unary_gelu_leaky_clamp_wide` pins that region).

use super::{Operand, Scenario};
use crate::correctness::dtype_f64::values::{
    Stream, TEAM_ELEMENTS, TEAM_GRAD_ELEMENTS, TILE_WIDTHS, WIDTHS, non_finite_left,
};

/// `gelu` attribute byte: `0` Erf, `1` Tanh.
fn gelu_attributes(tanh: bool) -> Vec<u8> {
    vec![u8::from(tanh)]
}

fn slope_attributes(slope: f32) -> Vec<u8> {
    slope.to_le_bytes().to_vec()
}

fn bound_attributes(min: f32, max: f32) -> Vec<u8> {
    [min.to_le_bytes(), max.to_le_bytes()].concat()
}

/// A one-sided clamp (`clamp_min` for side `1`, `clamp_max` for `2`): the bound sits in its own
/// slot, the other slot holds the open infinity, and the side byte follows.
fn one_sided_attributes(side: u8, bound: f32) -> Vec<u8> {
    let (min, max) = if side == 1 {
        (bound, f32::INFINITY)
    } else {
        (f32::NEG_INFINITY, bound)
    };

    let mut bytes = bound_attributes(min, max);
    bytes.push(side);
    bytes
}

/// A double bound pair (16 bytes) and the optional side byte (1 `clamp_min`, 2 `clamp_max`).
fn wide_bound_attributes(min: f64, max: f64, side: Option<u8>) -> Vec<u8> {
    let mut bytes = [min.to_le_bytes(), max.to_le_bytes()].concat();
    bytes.extend(side);
    bytes
}

/// Arguments at and around double bounds: each finite bound, its two neighbors and the f32 it
/// rounds to with its neighbors, so a bound rounded to f32 (or flushed, or overflowed) selects a
/// different element, plus ordinary values on both sides.
fn wide_bound_inputs(bounds: [f64; 2]) -> Vec<f64> {
    let mut values = vec![0.0, -0.0, 1.0, -1.0, 2.5, -2.5];
    for bound in bounds.into_iter().filter(|bound| bound.is_finite()) {
        let narrowed = f64::from(bound as f32);
        for center in [bound, narrowed]
            .into_iter()
            .filter(|value| value.is_finite())
        {
            values.extend([center.next_down(), center, center.next_up()]);
        }
    }

    values
}

/// Double-valued bound classes of `clamp_f64`: bounds that are not f32 values, that collapse to
/// one f32, that flush or overflow as f32, and one-sided forms. One forward row and one seeded
/// VJP row each, over the values around the bounds.
fn wide_bound_rows(out: &mut Vec<Scenario>) {
    let tight = 1.0 + 2.0_f64.powi(-40);
    let tighter = 1.0 + 2.0_f64.powi(-39);
    let classes: [(&str, f64, f64, Option<u8>); 9] = [
        ("wide_inexact", 0.1, 0.7, None),
        ("wide_collapsing", tight, tighter, None),
        ("wide_collapsing_reversed", tighter, tight, None),
        ("wide_tiny", -1.0e-300, 1.0e-300, None),
        ("wide_huge", -1.0e300, 1.0e300, None),
        ("wide_nan_max", 0.1, f64::NAN, None),
        ("wide_inexact_min_only", 0.1, f64::INFINITY, Some(1)),
        ("wide_inexact_max_only", f64::NEG_INFINITY, 0.7, Some(2)),
        ("wide_collapsing_min_only", tight, f64::INFINITY, Some(1)),
    ];

    for (name, min, max, side) in classes {
        let values = wide_bound_inputs([min, max]);
        let attributes = wide_bound_attributes(min, max, side);

        out.push(
            Scenario::forward(
                name,
                vec![Operand::wide("input", &[values.len()], values.clone())],
            )
            .with_attributes(attributes.clone()),
        );
        out.push(
            Scenario::vjp(
                "clamp_f64",
                name,
                vec![Operand::wide("input", &[values.len()], values).tracked()],
            )
            .with_attributes(attributes),
        );
    }
}

/// Ordinary arguments of the family: `gelu` inside the region ATen computes exactly, the others
/// with magnitudes in `[0.5, 4)` so the default bounds `[-3, 3]` clamp some of them.
#[allow(clippy::too_many_arguments)]
fn domain(family: &str, tanh: bool, vjp: bool, count: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream::new(seed);
    (0..count)
        .map(|index| {
            if family != "gelu_f64" {
                return stream.signed(0.5, 4.0);
            }

            let (near, far) = match (tanh, vjp) {
                (_, false) => ((0.05, 1.9), (2.0, 5.0)),
                (false, true) => ((0.05, 0.45), (0.5, 5.0)),
                (true, true) => ((0.05, 0.65), (0.5, 3.4)),
            };

            if index % 3 == 2 {
                stream.signed(far.0, far.1).abs()
            } else {
                stream.signed(near.0, near.1)
            }
        })
        .collect()
}

/// Arguments that tell the branches of the family apart (NaNs of both signs, zeros, subnormals,
/// the extremes, the bounds and their neighbors); `finite_vjp` drops what ATen's gradient
/// cannot represent or the gradient oracle does not score.
fn special(family: &str, tanh: bool, finite_vjp: bool) -> Vec<f64> {
    let mut values = non_finite_left();
    values.truncate(3);
    values.extend([-0.0, 0.0, 1.0, 0.5, 5e-324, -5e-324, 1.0e-300, -1.0e-300]);

    match family {
        "gelu_f64" => {
            values.extend([0.25, 1.5, 1.9, 2.5, 5.0, 8.0, 20.0, 40.0]);

            if !tanh {
                values.extend([-1.0, -1.9, -0.45, 100.0]);
            } else {
                values.extend([-0.5, -1.0, -1.9]);
            }

            if !finite_vjp {
                values.extend([f64::INFINITY]);
                if !tanh {
                    values.extend([1.0e100, f64::MAX]);
                }
            } else if tanh {
                values.retain(|x| x.abs() < 3.4 || x.is_nan());
            }
        }
        _ => {
            values.extend([
                -1.0,
                -0.5,
                -3.0,
                3.0,
                -2.5,
                2.5,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1.0e300,
                -1.0e300,
                f64::MAX,
                -f64::MAX,
                f64::MIN_POSITIVE,
                1.0e-10,
            ]);
        }
    }

    values
}

/// One forward scenario and one seeded VJP of a named attribute class over its special values.
#[allow(clippy::too_many_arguments)]
fn class_rows(
    family: &str,
    (name, attributes): (&str, &[u8]),
    tanh: bool,
    out: &mut Vec<Scenario>,
) {
    let forward = special(family, tanh, false);
    let gradient = special(family, tanh, true);

    out.push(
        Scenario::forward(
            format!("{name}_special_values"),
            vec![Operand::wide("input", &[forward.len()], forward)],
        )
        .with_attributes(attributes.to_vec()),
    );

    out.push(
        Scenario::vjp(
            family,
            format!("{name}_special_values"),
            vec![Operand::wide("input", &[gradient.len()], gradient).tracked()],
        )
        .with_attributes(attributes.to_vec()),
    );
}

/// The activation layout at one attribute: forward rows, then the seeded VJPs.
fn base_set(family: &str, attributes: &[u8]) -> Vec<Scenario> {
    let draw = |vjp: bool, count: usize, seed: u64| domain(family, false, vjp, count, seed);
    let one =
        |count: usize, seed: u64| vec![Operand::wide("input", &[count], draw(false, count, seed))];

    let forward = special(family, false, false);
    let mut out = vec![
        Scenario::forward("contiguous", one(6, 1)),
        Scenario::forward(
            "special_values",
            vec![Operand::wide("input", &[forward.len()], forward)],
        ),
        Scenario::forward(
            "view",
            vec![Operand::wide("input", &[3, 4], draw(false, 12, 2)).transposed()],
        ),
        Scenario::forward(
            "offset",
            vec![Operand::wide("input", &[17], draw(false, 17, 3)).offset(1)],
        ),
        Scenario::forward(
            "expanded",
            vec![Operand::wide("input", &[1, 5], draw(false, 5, 4)).expanded(&[4, 5])],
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
        vec![Operand::wide("input", &[6], draw(true, 6, 91)).tracked()],
    ));

    let values = special(family, false, true);
    out.push(vjp(
        "special_values",
        vec![Operand::wide("input", &[values.len()], values).tracked()],
    ));
    out.push(vjp(
        "view",
        vec![
            Operand::wide("input", &[3, 4], draw(true, 12, 92))
                .transposed()
                .tracked(),
        ],
    ));
    out.push(vjp(
        "expanded",
        vec![
            Operand::wide("input", &[1, 5], draw(true, 5, 93))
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
                draw(true, TEAM_GRAD_ELEMENTS, 94),
            )
            .tracked(),
        ],
    ));

    out.into_iter()
        .map(|scenario| scenario.with_attributes(attributes.to_vec()))
        .collect()
}

/// The layout rows of `gelu` Tanh (its body differs from Erf), named so the heavy two keep the
/// pooled-size treatment of `large_team` and `team4_grad`.
fn tanh_rows(out: &mut Vec<Scenario>) {
    let attributes = gelu_attributes(true);
    let draw = |vjp: bool, count: usize, seed: u64| domain("gelu_f64", true, vjp, count, seed);

    let forward = vec![
        Scenario::forward(
            "contiguous_tanh",
            vec![Operand::wide("input", &[6], draw(false, 6, 101))],
        ),
        Scenario::forward(
            "view_tanh",
            vec![Operand::wide("input", &[3, 4], draw(false, 12, 102)).transposed()],
        ),
        Scenario::forward(
            "width_17_tanh",
            vec![Operand::wide("input", &[17], draw(false, 17, 103))],
        ),
        Scenario::forward(
            "tile_513_tanh",
            vec![Operand::wide("input", &[513], draw(false, 513, 104))],
        ),
        Scenario::forward(
            "large_team_tanh",
            vec![Operand::wide(
                "input",
                &[TEAM_ELEMENTS],
                draw(false, TEAM_ELEMENTS, 105),
            )],
        ),
    ];

    let vjp = |name: &str, operands: Vec<Operand>| Scenario::vjp("gelu_f64", name, operands);
    let gradient = vec![
        vjp(
            "same_shape_tanh",
            vec![Operand::wide("input", &[6], draw(true, 6, 111)).tracked()],
        ),
        vjp(
            "view_tanh",
            vec![
                Operand::wide("input", &[3, 4], draw(true, 12, 112))
                    .transposed()
                    .tracked(),
            ],
        ),
        vjp(
            "team4_grad_tanh",
            vec![
                Operand::wide(
                    "input",
                    &[TEAM_GRAD_ELEMENTS],
                    draw(true, TEAM_GRAD_ELEMENTS, 113),
                )
                .tracked(),
            ],
        ),
    ];

    out.extend(
        forward
            .into_iter()
            .chain(gradient)
            .map(|scenario| scenario.with_attributes(attributes.clone())),
    );
}

/// Scenarios of `gelu_f64`, `leaky_relu_f64` and `clamp_f64`.
pub(super) fn attribute_family(family: &str) -> Vec<Scenario> {
    match family {
        "gelu_f64" => {
            let mut out = base_set(family, &gelu_attributes(false));
            class_rows(family, ("tanh", &gelu_attributes(true)), true, &mut out);
            tanh_rows(&mut out);
            out
        }
        "leaky_relu_f64" => {
            let mut out = base_set(family, &slope_attributes(0.01));
            let classes: [(&str, f32); 7] = [
                ("slope_zero", 0.0),
                ("slope_negative_zero", -0.0),
                ("slope_negative", -0.5),
                ("slope_above_one", 2.5),
                ("slope_subnormal", f32::from_bits(0x0000_1234)),
                ("slope_large", 3.0e38),
                ("slope_infinite", f32::INFINITY),
            ];

            for (name, slope) in classes {
                class_rows(family, (name, &slope_attributes(slope)), false, &mut out);
            }

            class_rows(
                family,
                ("slope_nan", &slope_attributes(f32::NAN)),
                false,
                &mut out,
            );

            for (name, slope) in [
                ("wide_slope_zero", 0.0f64),
                ("wide_slope_one", 1.0),
                ("wide_slope_next_one", 1.0f64.next_up()),
                ("wide_slope_inexact", 0.1),
                ("wide_slope_tiny", 1.0e-300),
                ("wide_slope_large", 1.0e300),
            ] {
                class_rows(family, (name, &slope.to_le_bytes()), false, &mut out);
            }

            out
        }
        _ => {
            let mut out = base_set(family, &bound_attributes(-3.0, 3.0));

            let nan = f32::NAN;
            let inf = f32::INFINITY;
            let classes: [(&str, (f32, f32)); 8] = [
                ("bounds_reversed", (1.0, -1.0)),
                ("bounds_equal", (0.5, 0.5)),
                ("bounds_nan_min", (nan, 1.0)),
                ("bounds_nan_max", (-1.0, nan)),
                ("bounds_infinite", (-inf, inf)),
                ("bounds_one_infinite", (-inf, 0.5)),
                ("bounds_signed_zero", (-0.0, 0.0)),
                ("bounds_endpoints", (-1.0, 1.0)),
            ];

            for (name, (min, max)) in classes {
                class_rows(family, (name, &bound_attributes(min, max)), false, &mut out);
            }

            // Scalar `clamp_min` (side 1) and `clamp_max` (side 2): the gradient is strict on the
            // kept side only, so the special values' infinities pass on it.
            let sided: [(&str, u8, f32); 10] = [
                ("min_only", 1, 0.5),
                ("max_only", 2, 0.5),
                ("min_only_negative", 1, -2.5),
                ("max_only_negative", 2, -2.5),
                ("min_only_nan", 1, nan),
                ("max_only_nan", 2, nan),
                ("min_only_infinite", 1, -inf),
                ("max_only_infinite", 2, inf),
                ("min_only_open_infinity", 1, inf),
                ("max_only_open_infinity", 2, -inf),
            ];

            for (name, side, bound) in sided {
                let attributes = one_sided_attributes(side, bound);
                class_rows(family, (name, &attributes), false, &mut out);
            }

            wide_bound_rows(&mut out);
            out
        }
    }
}
