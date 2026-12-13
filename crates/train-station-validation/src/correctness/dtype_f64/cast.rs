//! Scenario tables of `cast_f32_to_f64`, `cast_f64_to_f32` and `copy_f64`.

use super::{Operand, Scenario};
use crate::correctness::dtype_f64::values::{
    TEAM_ELEMENTS, TEAM_GRAD_ELEMENTS, TILE_WIDTHS, WIDTHS, non_finite_left, ordinary, seeds,
};

/// F32 bit patterns: zeros, infinities, quiet and signaling NaNs with payloads, subnormals,
/// the extremes and ordinary values.
const F32_SPECIAL_BITS: &[u32] = &[
    0x0000_0000,
    0x8000_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0123,
    0xffc0_0123,
    0x7f80_0001,
    0xff80_0001,
    0x0000_0001,
    0x8000_0001,
    0x007f_ffff,
    0x0080_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x3f80_0001,
    0xbf7f_ffff,
];

/// Scenarios of `copy_f64`: the destination is unused, the source is read through any view.
pub(super) fn copy() -> Vec<Scenario> {
    let dest = |count: usize| Operand::wide("dest", &[count], vec![0.0; count]);
    let src = |shape: &[usize], seed| {
        Operand::wide("source", shape, ordinary(shape.iter().product(), seed))
    };

    let mut out = vec![
        Scenario::forward("contiguous", vec![dest(6), src(&[6], 1)]),
        Scenario::forward(
            "view",
            vec![
                Operand::wide("dest", &[12], vec![0.0; 12]),
                Operand::wide("source", &[3, 4], ordinary(12, 2)).transposed(),
            ],
        ),
        Scenario::forward(
            "offset",
            vec![
                dest(17),
                Operand::wide("source", &[17], ordinary(17, 3)).offset(1),
            ],
        ),
        Scenario::forward(
            "expanded",
            vec![
                Operand::wide("dest", &[20], vec![0.0; 20]),
                Operand::wide("source", &[1, 5], ordinary(5, 4)).expanded(&[4, 5]),
            ],
        ),
        Scenario::forward(
            "nan_inf",
            vec![dest(9), Operand::wide("source", &[9], non_finite_left())],
        ),
        Scenario::forward(
            "large_team",
            vec![dest(TEAM_ELEMENTS), src(&[TEAM_ELEMENTS], 5)],
        ),
    ];

    for &count in WIDTHS.iter().chain(TILE_WIDTHS) {
        out.push(Scenario::forward(
            format!("width_{count}"),
            vec![dest(count), src(&[count], 20 + count as u64)],
        ));
    }

    out.push(Scenario::forward("automatic", vec![dest(4), src(&[4], 6)]).dispatch());
    out.extend(copy_vjp());

    out
}

/// Exact seed edges laid over a gradient seed: both signs, both zeros, the smallest subnormal and
/// the largest finite value, so a sign flip, a rounding or a flush shows in the gradient bits.
const SEED_EDGES: [f64; 6] = [
    -0.0,
    5e-324,
    -5e-324,
    f64::MAX,
    -f64::MAX,
    f64::MIN_POSITIVE,
];

/// Seed of `count` outputs with alternating signs and the exact edges at the front.
fn signed_seed(count: usize, seed: u64) -> Vec<f64> {
    let mut values = seeds(count, seed);
    for (index, value) in values.iter_mut().enumerate() {
        if index % 2 == 1 {
            *value = -*value;
        }
    }

    for (slot, edge) in values.iter_mut().zip(SEED_EDGES) {
        *slot = edge;
    }

    values
}

/// Gradient scenarios of `copy_f64` (`contiguous` of the second operand): only the source is
/// tracked, so the destination carries no gradient. A packed source is returned as itself (the
/// gradient passes through unchanged); a transposed or expanded source executes the copy kernel,
/// and its cotangent returns detached, unrounded and with its sign to the source's own layout.
/// (An empty source has no scenario: the worker wire carries no dtype and types an empty seed as
/// F32; the empty gradient is a core test.)
fn copy_vjp() -> Vec<Scenario> {
    let dest = |count: usize| Operand::wide("dest", &[count], vec![0.0; count]);
    let vjp = |name: &str, count: usize, seed: u64, source: Operand| {
        let mut scenario = Scenario::vjp("copy_f64", name, vec![dest(count), source.tracked()]);
        scenario.seed = Some(signed_seed(count, seed));
        scenario
    };
    let source = |shape: &[usize], seed: u64| {
        Operand::wide("source", shape, ordinary(shape.iter().product(), seed))
    };

    vec![
        vjp("same_shape", 6, 81, source(&[6], 81)),
        vjp("view", 12, 82, source(&[3, 4], 82).transposed()),
        vjp("expanded", 20, 83, source(&[1, 5], 83).expanded(&[4, 5])),
        vjp("scalar", 1, 84, source(&[], 84)),
        vjp(
            "team4_grad",
            TEAM_GRAD_ELEMENTS,
            86,
            source(&[256, 256], 86).transposed(),
        ),
    ]
}

/// Halfway points between F32 neighbors, just above and below them, and the overflow edge.
fn narrowing_values() -> Vec<f64> {
    let half = 2.0f64.powi(-24);
    let tiny = 2.0f64.powi(-40);
    let max = f64::from(f32::MAX);
    let overflow_tie = max + 2.0f64.powi(103);

    vec![
        1.0 + half,
        1.0 + half + tiny,
        1.0 + half - tiny,
        1.0 + 3.0 * half,
        -(1.0 + half),
        -(1.0 + 3.0 * half),
        1.0 + 2.0f64.powi(-23) + half,
        max,
        overflow_tie,
        overflow_tie - 2.0f64.powi(77),
        overflow_tie + 2.0f64.powi(77),
        -overflow_tie,
        1.0e39,
        -1.0e300,
        f64::MAX,
        1.0e-46,
        7.0e-46,
        f64::from(f32::from_bits(1)) * 0.5,
        f64::from(f32::from_bits(1)) * 1.5,
        f64::from(f32::from_bits(1)) * 2.5,
        -f64::from(f32::from_bits(1)) * 0.5,
        1.0e-40,
        f64::from(f32::MIN_POSITIVE) - 2.0f64.powi(-150),
        5e-324,
        -5e-324,
    ]
}

/// Scenarios of the two casts. Widening reads F32 storage; narrowing reads F64 storage.
pub(super) fn cast(family: &str) -> Vec<Scenario> {
    let widen = family == "cast_f32_to_f64";
    let operand = |name: &str, shape: &[usize], seed: u64| {
        let values = ordinary(shape.iter().product(), seed);
        if widen {
            Operand::narrow(name, shape, values)
        } else {
            Operand::wide(name, shape, values)
        }
    };

    let mut out = vec![
        Scenario::forward("contiguous", vec![operand("input", &[8], 1)]),
        Scenario::forward("view", vec![operand("input", &[3, 4], 2).transposed()]),
        Scenario::forward("offset", vec![operand("input", &[17], 3).offset(1)]),
        Scenario::forward(
            "expanded",
            vec![operand("input", &[1, 5], 4).expanded(&[4, 5])],
        ),
        Scenario::forward("large_team", vec![operand("input", &[TEAM_ELEMENTS], 5)]),
        Scenario::forward("automatic", vec![operand("input", &[4], 6)]).dispatch(),
    ];

    if widen {
        out.push(Scenario::forward(
            "special_values",
            vec![Operand::narrow_bits(
                "input",
                &[F32_SPECIAL_BITS.len()],
                F32_SPECIAL_BITS,
            )],
        ));
    } else {
        let mut specials = non_finite_left();
        specials.extend([f64::MAX, f64::MIN_POSITIVE, 1.0e-300, -1.0e300]);

        out.push(Scenario::forward(
            "special_values",
            vec![Operand::wide("input", &[specials.len()], specials)],
        ));

        let ties = narrowing_values();
        out.push(Scenario::forward(
            "rounding_edges",
            vec![Operand::wide("input", &[ties.len()], ties)],
        ));
    }

    for &count in WIDTHS.iter().chain(TILE_WIDTHS) {
        out.push(Scenario::forward(
            format!("width_{count}"),
            vec![operand("input", &[count], 20 + count as u64)],
        ));
    }

    let vjp = |name: &str, input: Operand| Scenario::vjp(family, name, vec![input.tracked()]);
    out.push(vjp("same_shape", operand("input", &[6], 91)));
    out.push(vjp("view", operand("input", &[3, 4], 92).transposed()));
    out.push(vjp(
        "expanded",
        operand("input", &[1, 5], 93).expanded(&[4, 5]),
    ));
    out.push(vjp(
        "team4_grad",
        operand("input", &[TEAM_GRAD_ELEMENTS], 94),
    ));

    out
}
