//! The C64-source scenario table: the five targets that return a gradient to a complex leaf
//! (F32, F64, F16, BF16, C128) with specials in every mode and scalar, vector, rank-five,
//! slice, expanded, transposed and empty sources, and the eleven Bool and integer targets in
//! every mode on a clean vector and on each way a mode rejects an element. The gradient of a
//! C64 source is a complex gradient: a real cotangent returns beside an imaginary component of
//! positive zero (the source's imaginary part receives nothing), an F64 cotangent rounds once
//! to F32, a half widens exactly, and a C128 cotangent keeps its imaginary component with each
//! component rounded once to F32, so the specials carry signed zeros, NaN in either component,
//! both infinities, the F32 overflow midpoint and ties either side of it, and the subnormal
//! boundary of F32. A detached target reads only the real component (Bool reads both), so its
//! vectors pair each real value with imaginary parts that are NaN, infinite or huge. These
//! rows ship after the F32, F64, F16 and BF16 tables with their recorded native class.
use std::sync::OnceLock;

use super::{CastGradientScenario, Seed, Source, View};
use crate::correctness::cast_gradient_typed::oracle::{BFLOAT16, BINARY16};
use crate::correctness::cast_gradient_typed::scenarios::{
    Builders, DETACHED, LAYOUTS, differentiable, f32_specials, f64_specials, half_specials, row,
};
use crate::correctness::oracle::int_cast::Mode;

/// The five targets that return a gradient to the C64 leaf (the sixth complex dtype, C64
/// itself, is the source's own dtype: that cast returns the source).
pub(super) const DIFFERENTIABLE_C64: [&str; 5] = ["f32", "f64", "f16", "bf16", "c128"];

/// Source vectors of a detached target as (real, imaginary) F32 pairs: one every mode converts,
/// then the imaginary parts a real or integer target must ignore (NaN, infinite and huge beside
/// an integral real part, and a lone imaginary value), then one element each mode can reject.
const VECTORS: [(&str, &[[f32; 2]]); 10] = [
    ("clean", &[[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
    (
        "imaginary_ignored",
        &[[2.0, f32::NAN], [3.0, f32::INFINITY], [4.0, 1.0e30]],
    ),
    ("imaginary_only", &[[0.0, 2.5], [-0.0, f32::NAN]]),
    ("fraction", &[[2.0, 0.0], [0.5, 0.0], [1.0, 0.0]]),
    (
        "fraction_imaginary",
        &[[2.0, f32::NAN], [0.5, f32::NAN], [1.0, 0.0]],
    ),
    ("nan", &[[2.0, 0.0], [f32::NAN, 0.0], [1.0, 0.0]]),
    ("infinity", &[[2.0, 0.0], [f32::INFINITY, 0.0], [1.0, 0.0]]),
    ("negative", &[[-1.0, 0.0], [3.0, 0.0]]),
    ("large", &[[3.0e38, 0.0], [1.0, 0.0]]),
    ("edge127", &[[1.7014118e38, 5.0], [1.0, 0.0]]),
];

/// A source of `shape` whose elements are distinct finite pairs.
fn source(shape: &[usize], view: View) -> Source {
    let count: usize = shape.iter().product();
    let pairs: Vec<[f32; 2]> = (0..count)
        .map(|index| [index as f32 * 0.5 - 3.0, index as f32 * 0.25 + 1.0])
        .collect();

    Source::c64(shape, view, &pairs)
}

/// The F64 components of a C128 cotangent whose rounding to F32 is decided at a cut: both
/// zeros, one and a half, both infinities and NaN, ties either side of an even F32 pattern,
/// huge values, the F32 overflow midpoint and its neighbour, the largest F32, the subnormal
/// boundary (a tie to zero, the smallest subnormal) and the smallest F64 subnormal.
fn wide_components() -> Vec<f64> {
    let midpoint = f64::from(f32::MAX) + 2f64.powi(103);

    vec![
        0.0,
        -0.0,
        1.5,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0 + 2f64.powi(-24),
        1.0 + 3.0 * 2f64.powi(-24),
        -(1.0 + 2f64.powi(-24)),
        1e300,
        -1e300,
        midpoint,
        midpoint.next_down(),
        f64::from(f32::MAX),
        2f64.powi(-150),
        -(2f64.powi(-150)),
        2f64.powi(-149),
        f64::from_bits(1),
    ]
}

/// The cotangent of special values for a target of a C64 source.
fn specials(target: &str) -> Seed {
    match target {
        "f32" => Seed::F32(f32_specials()),
        "f64" => Seed::F64(f64_specials()),
        "f16" => Seed::F16(half_specials(BINARY16, [0x7bff, 0x7c00])),
        "bf16" => Seed::Bf16(half_specials(BFLOAT16, [0x7f7f, 0x7f80])),
        _ => {
            let components = wide_components();

            Seed::C128(
                components
                    .iter()
                    .flat_map(|&real| components.iter().map(move |&imaginary| [real, imaginary]))
                    .collect(),
            )
        }
    }
}

const BUILDERS: Builders = Builders {
    make: source,
    specials,
};

fn build() -> Vec<CastGradientScenario> {
    let mut rows = Vec::new();
    for target in DIFFERENTIABLE_C64 {
        rows.extend(differentiable(target, &BUILDERS, &LAYOUTS));
    }

    // Each component of a C128 cotangent rounds to F32 on its own, the real one beside a NaN
    // imaginary part and the imaginary one beside a real part that overflows.
    let wide = wide_components();
    rows.push(row(
        "rounded_components",
        (Mode::Exact, source(&[wide.len()], View::Identity)),
        Seed::C128(
            wide.iter()
                .zip(wide.iter().rev())
                .map(|(&real, &imaginary)| [real, imaginary])
                .collect(),
        ),
    ));

    for target in DETACHED {
        for mode in Mode::ALL {
            for (label, pairs) in VECTORS {
                let input = Source::c64(&[pairs.len()], View::Identity, pairs);
                rows.push(
                    CastGradientScenario::detached(label, target, (mode, input))
                        .expect("a detached table row"),
                );
            }
        }
    }

    rows
}

/// Every C64-source scenario, in table order.
pub(in crate::correctness) fn scenarios_c64() -> &'static [CastGradientScenario] {
    static ROWS: OnceLock<Vec<CastGradientScenario>> = OnceLock::new();
    ROWS.get_or_init(build)
}
