//! The F16-source scenario table: the five targets that return a gradient to a half leaf (F32,
//! F64, BF16, C64, C128) with specials in every mode and scalar, vector, rank-five, slice,
//! expanded, transposed and empty sources, and the eleven Bool and integer targets in every
//! mode on a clean vector and on each way a mode rejects an element. The gradient of an F16
//! source rounds the cotangent once to binary16 whatever its width, so the specials carry the
//! values where the cut matters: the largest finite half and the midpoint above it, the
//! subnormal spacing and its halfway points, ties either side of an even pattern, and values an
//! F32 intermediate would round twice. These rows are judged on their independent expectation
//! and ship after the F32 and F64 tables with their recorded native class.
use std::sync::OnceLock;

use super::{CastGradientScenario, Seed, Source, View};
use crate::correctness::cast_gradient_typed::oracle::{BFLOAT16, BINARY16};
use crate::correctness::cast_gradient_typed::scenarios::{
    Builders, DETACHED, LAYOUTS, complex_specials, differentiable, f32_specials, f64_specials,
    half_specials, row,
};
use crate::correctness::oracle::int_cast::Mode;

/// The five targets that return a gradient to the F16 leaf (the sixth float, F16 itself, is the
/// source's own dtype: that cast returns the source).
pub(super) const DIFFERENTIABLE_F16: [&str; 5] = ["f32", "f64", "bf16", "c64", "c128"];

/// Source vectors of a detached target as binary16 patterns: one every mode converts, then one
/// element each mode can reject (a fraction, NaN, infinity, a negative, the largest finite
/// half, the smallest subnormal).
const VECTORS: [(&str, &[u16]); 7] = [
    ("clean", &[0x0000, 0x3c00, 0x3c00]),
    ("fraction", &[0x4000, 0x3800, 0x3c00]),
    ("nan", &[0x4000, 0x7e00, 0x3c00]),
    ("infinity", &[0x4000, 0x7c00, 0x3c00]),
    ("negative", &[0xbc00, 0x4200]),
    ("large", &[0x7bff, 0x3c00]),
    ("subnormal", &[0x4000, 0x0001, 0x3c00]),
];

fn source(shape: &[usize], view: View) -> Source {
    let count: usize = shape.iter().product();
    let bits: Vec<u16> = (0..count)
        .map(|index| BINARY16.encode_exact(index as f32 * 0.5 - 3.0))
        .collect();

    Source::f16(shape, view, &bits)
}

/// The cotangent values whose rounding to binary16 is decided at a cut, both signs: the largest
/// finite value, the midpoint above it and its neighbours, the smallest subnormal and the
/// halfway points around it, the largest subnormal against the smallest normal, ties to an even
/// pattern in two binades, and, for F64 only, values just above a tie that an F32 step would
/// make an exact tie.
fn cuts() -> Vec<f64> {
    let quantum = 2f64.powi(-24);
    let tie = 1.0 + 2f64.powi(-11);
    let positive = vec![
        65504.0,
        65520.0f64.next_down(),
        65520.0,
        65520.0f64.next_up(),
        65536.0,
        quantum,
        quantum / 2.0,
        (quantum / 2.0).next_up(),
        1.5 * quantum,
        2.5 * quantum,
        1023.0 * quantum,
        1023.5 * quantum,
        2f64.powi(-14),
        tie,
        1.0 + 3.0 * 2f64.powi(-11),
        tie + 2f64.powi(-23),
        tie + 2f64.powi(-40),
        2049.0,
        2051.0,
        quantum / 2.0 + 2f64.powi(-60),
    ];

    positive.iter().flat_map(|&value| [value, -value]).collect()
}

/// Whether an F32 holds the value exactly.
fn exact_f32(value: f64) -> bool {
    f64::from(value as f32) == value
}

/// Whether a bfloat16 holds the value exactly (it is an F32 whose low sixteen bits are zero).
fn exact_bf16(value: f64) -> bool {
    exact_f32(value) && (value as f32).to_bits() & 0xffff == 0
}

/// The cotangent of special values for a target of an F16 source.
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
        "bf16" => {
            let mut bits = half_specials(BFLOAT16, [0x7f7f, 0x7f80]);
            for value in [
                65280.0,
                65536.0,
                2f64.powi(-24),
                2f64.powi(-25),
                1.5 * 2f64.powi(-24),
            ] {
                bits.push(BFLOAT16.encode_exact(value as f32));
            }
            bits.extend(
                cuts.iter()
                    .copied()
                    .filter(|&value| exact_bf16(value))
                    .map(|value| BFLOAT16.encode_exact(value as f32)),
            );

            Seed::Bf16(bits)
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
    for target in DIFFERENTIABLE_F16 {
        rows.extend(differentiable(target, &BUILDERS, &LAYOUTS));
    }

    // An F64 or C128 real part that an F32 intermediate would turn into an exact tie: the
    // gradient is the single rounding of the wide value, not of its F32 narrowing.
    let wide = [
        1.0 + 2f64.powi(-11) + 2f64.powi(-40),
        -(1.0 + 2f64.powi(-11) + 2f64.powi(-40)),
        2f64.powi(-25) + 2f64.powi(-60),
        65520.0f64.next_down(),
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
                let input = Source::f16(&[bits.len()], View::Identity, bits);
                rows.push(
                    CastGradientScenario::detached(label, target, (mode, input))
                        .expect("a detached table row"),
                );
            }
        }
    }

    rows
}

/// Every F16-source scenario, in table order.
pub(in crate::correctness) fn scenarios_f16() -> &'static [CastGradientScenario] {
    static ROWS: OnceLock<Vec<CastGradientScenario>> = OnceLock::new();
    ROWS.get_or_init(build)
}
