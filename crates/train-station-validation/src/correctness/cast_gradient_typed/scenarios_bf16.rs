//! The BF16-source scenario table: the five targets that return a gradient to a bfloat16 leaf
//! (F32, F64, F16, C64, C128) with specials in every mode and scalar, vector, rank-five, slice,
//! expanded, transposed and empty sources, and the eleven Bool and integer targets in every
//! mode on a clean vector and on each way a mode rejects an element. The gradient of a BF16
//! source rounds the cotangent once to bfloat16 whatever its width, so the specials carry the
//! values where the cut matters: the largest finite value and the midpoint above it, the
//! subnormal spacing and its halfway points, the largest subnormal against the smallest normal,
//! ties either side of an even pattern in two binades, and values an F32 intermediate would
//! round twice. These rows ship after the F32, F64 and F16 tables with their recorded native
//! class.
use std::sync::OnceLock;

use super::{CastGradientScenario, Seed, Source, View};
use crate::correctness::cast_gradient_typed::oracle::{BFLOAT16, BINARY16};
use crate::correctness::cast_gradient_typed::scenarios::{
    Builders, DETACHED, LAYOUTS, complex_specials, differentiable, f32_specials, f64_specials,
    half_specials, row,
};
use crate::correctness::oracle::int_cast::Mode;

/// The five targets that return a gradient to the BF16 leaf (the sixth float, BF16 itself, is
/// the source's own dtype: that cast returns the source).
pub(super) const DIFFERENTIABLE_BF16: [&str; 5] = ["f32", "f64", "f16", "c64", "c128"];

/// Source vectors of a detached target as bfloat16 patterns: one every mode converts, then one
/// element each mode can reject (a fraction, NaN, infinity, a negative, the largest finite
/// value, the smallest subnormal, 2^127 where only the unsigned 128-bit range still fits).
const VECTORS: [(&str, &[u16]); 8] = [
    ("clean", &[0x0000, 0x3f80, 0x3f80]),
    ("fraction", &[0x4000, 0x3f00, 0x3f80]),
    ("nan", &[0x4000, 0x7fc0, 0x3f80]),
    ("infinity", &[0x4000, 0x7f80, 0x3f80]),
    ("negative", &[0xbf80, 0x4040]),
    ("large", &[0x7f7f, 0x3f80]),
    ("subnormal", &[0x4000, 0x0001, 0x3f80]),
    ("edge127", &[0x7f00, 0x3f80]),
];

fn source(shape: &[usize], view: View) -> Source {
    let count: usize = shape.iter().product();
    let bits: Vec<u16> = (0..count)
        .map(|index| BFLOAT16.encode_exact(index as f32 * 0.5 - 3.0))
        .collect();

    Source::bf16(shape, view, &bits)
}

/// The cotangent values whose rounding to bfloat16 is decided at a cut, both signs: the largest
/// finite value, the midpoint above it and its neighbours, the smallest subnormal and the
/// halfway points around it, the largest subnormal against the smallest normal, ties to an
/// even pattern in two binades, and, for F64 only, values just above a tie that an F32 step
/// would make an exact tie.
fn cuts() -> Vec<f64> {
    let quantum = 2f64.powi(-133);
    let largest = (2.0 - 2f64.powi(-7)) * 2f64.powi(127);
    let midpoint = largest + 2f64.powi(119);
    let tie = 1.0 + 2f64.powi(-8);
    let positive = vec![
        largest,
        midpoint.next_down(),
        midpoint,
        midpoint.next_up(),
        2f64.powi(128),
        f64::from(f32::MAX),
        quantum,
        quantum / 2.0,
        (quantum / 2.0).next_up(),
        1.5 * quantum,
        2.5 * quantum,
        127.0 * quantum,
        127.5 * quantum,
        2f64.powi(-126),
        tie,
        1.0 + 3.0 * 2f64.powi(-8),
        tie + 2f64.powi(-23),
        tie + 2f64.powi(-40),
        257.0,
        259.0,
        quantum / 2.0 + 2f64.powi(-160),
    ];

    positive.iter().flat_map(|&value| [value, -value]).collect()
}

/// Whether an F32 holds the value exactly.
fn exact_f32(value: f64) -> bool {
    f64::from(value as f32) == value
}

/// Whether binary16 holds the value exactly.
fn exact_f16(value: f64) -> bool {
    f64::from(BINARY16.decode(BINARY16.round(value))) == value
}

/// The cotangent of special values for a target of a BF16 source.
fn specials(target: &str) -> Seed {
    let cuts = cuts();
    let narrow: Vec<f64> = cuts
        .iter()
        .copied()
        .filter(|&value| exact_f32(value))
        .collect();

    match target {
        "f32" => Seed::F32(
            f32_specials()
                .into_iter()
                .chain(narrow.iter().map(|&value| value as f32))
                .collect(),
        ),
        "f64" => Seed::F64(f64_specials().into_iter().chain(cuts).collect()),
        "f16" => {
            let mut bits = half_specials(BINARY16, [0x7bff, 0x7c00]);
            // The binary16 cotangents that sit on a bfloat16 tie or cut: 65504 (the largest
            // half, nearest 65536), ties in the binades of 1 and 256, the smallest subnormal.
            for value in [65504.0, 1.0 + 2f64.powi(-8), 257.0, 2f64.powi(-24)] {
                bits.push(BINARY16.encode_exact(value as f32));
            }
            bits.extend(
                cuts.iter()
                    .copied()
                    .filter(|&value| exact_f16(value))
                    .map(|value| BINARY16.encode_exact(value as f32)),
            );

            Seed::F16(bits)
        }
        "c64" => Seed::C64(
            complex_specials()
                .into_iter()
                .chain(narrow.iter().map(|&real| [real as f32, 5.5]))
                .collect(),
        ),
        _ => Seed::C128(
            complex_specials()
                .iter()
                .map(|&[real, imaginary]| [f64::from(real), f64::from(imaginary)])
                .chain(cuts.iter().map(|&real| [real, f64::NAN]))
                .collect(),
        ),
    }
}

const BUILDERS: Builders = Builders {
    make: source,
    specials,
};

fn build() -> Vec<CastGradientScenario> {
    let mut rows = Vec::new();
    for target in DIFFERENTIABLE_BF16 {
        rows.extend(differentiable(target, &BUILDERS, &LAYOUTS));
    }

    // An F64 or C128 real part that an F32 intermediate would turn into an exact tie (or, just
    // below the overflow midpoint, into the midpoint itself): the gradient is the single
    // rounding of the wide value, not of its F32 narrowing.
    let midpoint = (2.0 - 2f64.powi(-7)) * 2f64.powi(127) + 2f64.powi(119);
    let wide = [
        1.0 + 2f64.powi(-8) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-8) + 2f64.powi(-40)),
        2f64.powi(-134) + 2f64.powi(-160),
        midpoint.next_down(),
    ];

    for target in ["f64", "c128"] {
        let seed = if target == "f64" {
            Seed::F64(wide.to_vec())
        } else {
            Seed::C128(wide.iter().map(|&real| [real, f64::NAN]).collect())
        };
        rows.push(row(
            "double_rounding",
            (Mode::Exact, source(&[wide.len()], View::Identity)),
            seed,
        ));
    }

    for target in DETACHED {
        for mode in Mode::ALL {
            for (label, bits) in VECTORS {
                let input = Source::bf16(&[bits.len()], View::Identity, bits);
                rows.push(
                    CastGradientScenario::detached(label, target, (mode, input))
                        .expect("a detached table row"),
                );
            }
        }
    }

    rows
}

/// Every BF16-source scenario, in table order.
pub(in crate::correctness) fn scenarios_bf16() -> &'static [CastGradientScenario] {
    static ROWS: OnceLock<Vec<CastGradientScenario>> = OnceLock::new();
    ROWS.get_or_init(build)
}
