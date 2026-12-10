//! The C128-source scenario table: the five targets that return a gradient to a complex F64
//! leaf (F32, F64, F16, BF16, C64) with specials in every mode and scalar, vector, rank-five,
//! slice, expanded, transposed and empty sources, and the eleven Bool and integer targets in
//! every mode on a clean vector and on each way a mode rejects an element. The gradient of a
//! C128 source is a complex gradient on which nothing rounds: a real cotangent returns beside
//! an imaginary component of positive zero (the source's imaginary part receives nothing), an
//! F32 or half cotangent widens exactly, an F64 cotangent is itself, and a C64 cotangent widens
//! each component exactly with the imaginary one kept, so the specials carry signed zeros, NaN
//! in either component, both infinities, F64-only values and the F32 overflow midpoint, which
//! no rounding may move. A detached target reads only the real F64 component (Bool reads
//! both), so its vectors pair each real value with imaginary parts that are NaN, infinite or
//! huge and add the real values only an F64 holds: the 2^53 fraction boundary and the 64- and
//! 128-bit range edges. These rows are test-only until their native class is recorded.
use std::sync::OnceLock;

use super::{CastGradientScenario, Seed, Source, View};
use crate::correctness::cast_gradient_typed::oracle::{BFLOAT16, BINARY16};
use crate::correctness::cast_gradient_typed::scenarios::{
    Builders, DETACHED, LAYOUTS, complex_specials, differentiable, f32_specials, f64_specials,
    half_specials, row,
};
use crate::correctness::oracle::int_cast::Mode;

/// The five targets that return a gradient to the C128 leaf (the sixth complex dtype, C128
/// itself, is the source's own dtype: that cast returns the source).
pub(super) const DIFFERENTIABLE_C128: [&str; 5] = ["f32", "f64", "f16", "bf16", "c64"];

/// Source vectors of a detached target as (real, imaginary) F64 pairs: one every mode converts,
/// then the imaginary parts a real or integer target must ignore (NaN, infinite and huge beside
/// an integral real part, and a lone imaginary value), then one element each mode can reject
/// (a fraction, NaN, infinity, a negative, a magnitude beyond most targets), then the real
/// values only an F64 holds (an integer past 2^53 an F32 cannot hold, the first values past the
/// I64, U64, I128 and U128 ranges, and a magnitude no integer holds).
const VECTORS: [(&str, &[[f64; 2]]); 14] = [
    ("clean", &[[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
    (
        "imaginary_ignored",
        &[[2.0, f64::NAN], [3.0, f64::INFINITY], [4.0, 1.0e300]],
    ),
    ("imaginary_only", &[[0.0, 2.5], [-0.0, f64::NAN]]),
    ("fraction", &[[2.0, 0.0], [0.5, 0.0], [1.0, 0.0]]),
    (
        "fraction_imaginary",
        &[[2.0, f64::NAN], [0.5, f64::NAN], [1.0, 0.0]],
    ),
    ("nan", &[[2.0, 0.0], [f64::NAN, 0.0], [1.0, 0.0]]),
    ("infinity", &[[2.0, 0.0], [f64::INFINITY, 0.0], [1.0, 0.0]]),
    ("negative", &[[-1.0, 0.0], [3.0, 0.0]]),
    ("large", &[[3.0e38, 0.0], [1.0, 0.0]]),
    ("edge53", &[[9_007_199_254_740_994.0, 7.0], [1.0, 0.0]]),
    ("edge63", &[[9.223372036854776e18, 0.0], [1.0, 0.0]]),
    ("edge64", &[[1.8446744073709552e19, 0.0], [1.0, 0.0]]),
    ("edge127", &[[1.7014118346046923e38, 5.0], [1.0, 0.0]]),
    ("huge", &[[1.0e300, 0.0], [1.0, 0.0]]),
];

/// A source of `shape` whose elements are distinct finite pairs; the real part carries a bit
/// only an F64 holds.
fn source(shape: &[usize], view: View) -> Source {
    let count: usize = shape.iter().product();
    let pairs: Vec<[f64; 2]> = (0..count)
        .map(|index| {
            [
                index as f64 * 0.5 - 3.0 + 2f64.powi(-40),
                index as f64 * 0.25 + 1.0,
            ]
        })
        .collect();

    Source::c128(shape, view, &pairs)
}

/// The cotangent of special values for a target of a C128 source.
fn specials(target: &str) -> Seed {
    match target {
        "f32" => Seed::F32(f32_specials()),
        "f64" => Seed::F64(f64_specials()),
        "f16" => Seed::F16(half_specials(BINARY16, [0x7bff, 0x7c00])),
        "bf16" => Seed::Bf16(half_specials(BFLOAT16, [0x7f7f, 0x7f80])),
        _ => Seed::C64(complex_specials()),
    }
}

const BUILDERS: Builders = Builders {
    make: source,
    specials,
};

fn build() -> Vec<CastGradientScenario> {
    let mut rows = Vec::new();
    for target in DIFFERENTIABLE_C128 {
        rows.extend(differentiable(target, &BUILDERS, &LAYOUTS));
    }

    // Each component of a C64 cotangent widens on its own: the imaginary one is kept beside a
    // real part that is NaN or infinite, and a NaN keeps its place.
    let pairs = complex_specials();
    rows.push(row(
        "widened_components",
        (Mode::Exact, source(&[pairs.len()], View::Identity)),
        Seed::C64(
            pairs
                .iter()
                .zip(pairs.iter().rev())
                .map(|(&[real, _], &[_, imaginary])| [real, imaginary])
                .collect(),
        ),
    ));

    // An F64 cotangent returns exactly, with values an F32 step would move.
    let wide = f64_specials();
    rows.push(row(
        "exact_f64",
        (Mode::Exact, source(&[wide.len()], View::Identity)),
        Seed::F64(wide),
    ));

    for target in DETACHED {
        for mode in Mode::ALL {
            for (label, pairs) in VECTORS {
                let input = Source::c128(&[pairs.len()], View::Identity, pairs);
                rows.push(
                    CastGradientScenario::detached(label, target, (mode, input))
                        .expect("a detached table row"),
                );
            }
        }
    }

    rows
}

/// Every C128-source scenario, in table order.
pub(in crate::correctness) fn scenarios_c128() -> &'static [CastGradientScenario] {
    static ROWS: OnceLock<Vec<CastGradientScenario>> = OnceLock::new();
    ROWS.get_or_init(build)
}
