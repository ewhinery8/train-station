//! The F32-source scenario table (shipped), with the builders every source table shares: every
//! differentiable target with signed zeros, subnormals, infinities, NaN, ties and overflow in
//! the cotangent in every mode, and with scalar, vector, rank-five, empty, offset, expanded and
//! transposed sources; and the eleven Bool and integer targets in every mode on a clean vector
//! and on each way a mode rejects an element.
use std::sync::OnceLock;

use super::{CastGradientScenario, Seed, Source, View};
use crate::correctness::cast_gradient_typed::oracle::{BFLOAT16, BINARY16, HalfFormat};
use crate::correctness::oracle::int_cast::Mode;

/// Bool and the ten integers: every non-differentiable target of an F32 source.
pub(super) const DETACHED: [&str; 11] = [
    "bool", "i8", "i16", "i32", "i64", "i128", "u8", "u16", "u32", "u64", "u128",
];

/// The five targets that return a gradient to the F32 leaf.
pub(super) const DIFFERENTIABLE: [&str; 5] = ["f64", "f16", "bf16", "c64", "c128"];

/// Source vectors of a detached target: one every mode converts, then one element each mode
/// can reject (a fraction, NaN, infinity, a negative, a magnitude beyond most targets).
const VECTORS: [(&str, &[f32]); 6] = [
    ("clean", &[0.0, 1.0, 1.0]),
    ("fraction", &[2.0, 0.5, 1.0]),
    ("nan", &[2.0, f32::NAN, 1.0]),
    ("infinity", &[2.0, f32::INFINITY, 1.0]),
    ("negative", &[-1.0, 3.0]),
    ("large", &[3.0e38, 1.0]),
];

fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// A source of `shape` whose elements are distinct finite values.
fn source(shape: &[usize], view: View) -> Source {
    let count: usize = shape.iter().product();
    let values: Vec<f32> = (0..count).map(|index| index as f32 * 0.5 - 3.0).collect();

    Source::f32(shape, view, &bits_of(&values))
}

/// Small dyadic cotangent values: exact in every target, and their sums stay exact.
pub(super) fn pattern(count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| ((index % 9) as f64 - 4.0) * 0.25)
        .collect()
}

/// A cotangent of `values` for `target`, each value exact in it; the complex ones carry an
/// imaginary component the gradient must drop.
pub(super) fn seed_of(target: &str, values: &[f64]) -> Seed {
    let half = |format: HalfFormat| -> Vec<u16> {
        values
            .iter()
            .map(|&value| format.encode_exact(value as f32))
            .collect()
    };
    match target {
        "f32" => Seed::F32(values.iter().map(|&value| value as f32).collect()),
        "f64" => Seed::F64(values.to_vec()),
        "f16" => Seed::F16(half(BINARY16)),
        "bf16" => Seed::Bf16(half(BFLOAT16)),
        "c64" => Seed::C64(values.iter().map(|&value| [value as f32, 5.5]).collect()),
        _ => Seed::C128(values.iter().map(|&value| [value, 5.5]).collect()),
    }
}

/// An F64 cotangent of ties, overflow, subnormals, signed zeros and nonfinite values.
pub(super) fn f64_specials() -> Vec<f64> {
    let halfway = f64::from(f32::MAX) + 2f64.powi(103);

    vec![
        0.0,
        -0.0,
        1.0 + 2f64.powi(-24),
        1.0 + 3.0 * 2f64.powi(-24),
        -(1.0 + 2f64.powi(-24)),
        1e300,
        -1e300,
        halfway,
        halfway.next_down(),
        f64::from(f32::MIN_POSITIVE) * 0.5,
        1e-300,
        -1e-300,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
    ]
}

/// Half patterns: both zeros, one, the smallest subnormal, the largest finite, both infinities,
/// a signaling and a negative quiet NaN, and a negative half.
pub(super) fn half_specials(format: HalfFormat, [largest, infinity]: [u16; 2]) -> Vec<u16> {
    let one = format.encode_exact(1.0);

    vec![
        0,
        0x8000,
        one,
        one | 0x8000,
        1,
        0x8001,
        largest,
        largest | 0x8000,
        infinity,
        infinity | 0x8000,
        infinity | 1,
        infinity | 0x8000 | 0x40,
        format.encode_exact(-0.5),
    ]
}

/// Every (real, imaginary) pair of nine special F32 components.
pub(super) fn complex_specials() -> Vec<[f32; 2]> {
    let components = [
        0.0f32,
        -0.0,
        1.5,
        -2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        f32::MAX,
    ];

    components
        .iter()
        .flat_map(|&real| components.iter().map(move |&imaginary| [real, imaginary]))
        .collect()
}

/// The F32 cotangent values an F64 source's F32 result carries: signed zeros, the smallest
/// subnormal, the extremes, both infinities and NaNs.
pub(super) fn f32_specials() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.5,
        -2.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
    ]
}

pub(super) fn specials(target: &str) -> Seed {
    match target {
        "f32" => Seed::F32(f32_specials()),
        "f64" => Seed::F64(f64_specials()),
        "f16" => Seed::F16(half_specials(BINARY16, [0x7bff, 0x7c00])),
        "bf16" => Seed::Bf16(half_specials(BFLOAT16, [0x7f7f, 0x7f80])),
        "c64" => Seed::C64(complex_specials()),
        _ => Seed::C128(
            complex_specials()
                .iter()
                .map(|&[real, imaginary]| [f64::from(real), f64::from(imaginary)])
                .collect(),
        ),
    }
}

pub(super) fn row(label: &str, input: (Mode, Source), seed: Seed) -> CastGradientScenario {
    CastGradientScenario::differentiable(label, input, seed).expect("a differentiable table row")
}

/// The layouts of a differentiable row: label, shape and how the source reads its storage.
pub(super) const LAYOUTS: [(&str, &[usize], View); 6] = [
    ("scalar", &[], View::Identity),
    ("vector", &[7], View::Identity),
    ("rank5", &[2, 3, 2, 2, 3], View::Identity),
    ("slice", &[4], View::Offset(2)),
    ("expanded", &[3, 1], View::Expanded(&[3, 4])),
    ("transposed", &[3, 2], View::Transposed),
];

/// How a table builds its sources and its special cotangent for a target.
pub(super) struct Builders {
    /// The source of a shape and view.
    pub(super) make: fn(&[usize], View) -> Source,
    /// The cotangent of special values for a target dtype.
    pub(super) specials: fn(&str) -> Seed,
}

/// The differentiable rows of one target over sources the builders make for each shape and
/// view, with the given layouts.
pub(super) fn differentiable(
    target: &str,
    builders: &Builders,
    layouts: &[(&str, &[usize], View)],
) -> Vec<CastGradientScenario> {
    let make = builders.make;
    let mut rows = Vec::new();
    let nonfinite = (builders.specials)(target);

    for mode in Mode::ALL {
        let lanes = nonfinite.len();
        rows.push(row(
            "specials",
            (mode, make(&[lanes], View::Identity)),
            nonfinite.clone(),
        ));
    }

    for (label, shape, view) in layouts.iter().cloned() {
        let input = make(shape, view);
        let seed = seed_of(target, &pattern(input.lanes()));
        rows.push(row(label, (Mode::Exact, input), seed));
    }

    // An empty F64 cotangent has no dtype on the wire: the core test owns that case.
    if target != "f64" {
        for (label, shape) in [("empty", &[0usize][..]), ("empty_matrix", &[3, 0])] {
            rows.push(row(
                label,
                (Mode::Exact, make(shape, View::Identity)),
                seed_of(target, &[]),
            ));
        }
    }

    rows
}

const BUILDERS: Builders = Builders {
    make: source,
    specials,
};

fn build() -> Vec<CastGradientScenario> {
    let mut rows = Vec::new();
    for target in DIFFERENTIABLE {
        rows.extend(differentiable(target, &BUILDERS, &LAYOUTS));
    }

    // A C128 real part rounds to F32 as an F64 cotangent does, whatever the imaginary part.
    let wide = [
        1e300,
        -1e300,
        1.0 + 2f64.powi(-24),
        f64::from(f32::MAX) + 2f64.powi(103),
        -0.0,
    ];

    rows.push(row(
        "rounded_real",
        (Mode::Exact, source(&[wide.len()], View::Identity)),
        Seed::C128(wide.iter().map(|&real| [real, f64::NAN]).collect()),
    ));

    for target in DETACHED {
        for mode in Mode::ALL {
            for (label, values) in VECTORS {
                let input = Source::f32(&[values.len()], View::Identity, &bits_of(values));
                rows.push(
                    CastGradientScenario::detached(label, target, (mode, input))
                        .expect("a detached table row"),
                );
            }
        }
    }

    rows
}

/// Every F32-source scenario, in table order: the shipped set.
pub(in crate::correctness) fn scenarios() -> &'static [CastGradientScenario] {
    static ROWS: OnceLock<Vec<CastGradientScenario>> = OnceLock::new();
    ROWS.get_or_init(build)
}

/// The scenario a name identifies.
pub(in crate::correctness) fn named(name: &str) -> Option<&'static CastGradientScenario> {
    scenarios()
        .iter()
        .chain(super::scenarios_f64::scenarios_f64())
        .chain(super::scenarios_f16::scenarios_f16())
        .chain(super::scenarios_bf16::scenarios_bf16())
        .chain(super::scenarios_c64::scenarios_c64())
        .chain(super::scenarios_c128::scenarios_c128())
        .find(|scenario| scenario.name() == name)
}
