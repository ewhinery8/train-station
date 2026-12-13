//! The F64-source scenario table: the five differentiable targets (F32 through the directional
//! cast, F16, BF16, C64, C128) with specials in every mode and scalar, vector, rank-five,
//! empty, expanded and transposed sources (no offset source: a slice of a tracked F64 leaf has
//! no view adjoint, see `build`), and the eleven Bool and integer targets in
//! every mode on a clean vector and on each way a mode rejects an element. The gradient of an
//! F64 source keeps all 64 bits of the cotangent's cast-back, so the C128 rows carry real
//! parts no F32 holds. These rows are judged on their independent expectation and ship
//! beside the F32 table with their recorded native class.
use std::sync::OnceLock;

use super::{CastGradientScenario, Seed, Source, View};
use crate::correctness::cast_gradient_typed::scenarios::{
    Builders, DETACHED, LAYOUTS, differentiable, row, specials,
};
use crate::correctness::oracle::int_cast::Mode;

/// The five targets that return a gradient to the F64 leaf.
pub(super) const DIFFERENTIABLE_F64: [&str; 5] = ["f32", "f16", "bf16", "c64", "c128"];

/// Source vectors of a detached target: one every mode converts, then one element each mode
/// can reject (a fraction, NaN, infinity, a negative, a magnitude beyond most targets, a
/// magnitude beyond every target).
const VECTORS: [(&str, &[f64]); 7] = [
    ("clean", &[0.0, 1.0, 1.0]),
    ("fraction", &[2.0, 0.5, 1.0]),
    ("nan", &[2.0, f64::NAN, 1.0]),
    ("infinity", &[2.0, f64::INFINITY, 1.0]),
    ("negative", &[-1.0, 3.0]),
    ("large", &[3.0e38, 1.0]),
    ("huge", &[1.0e300, 1.0]),
];

fn source(shape: &[usize], view: View) -> Source {
    let count: usize = shape.iter().product();
    let values: Vec<f64> = (0..count).map(|index| index as f64 * 0.5 - 3.0).collect();

    Source::f64(shape, view, &wide_bits(&values))
}

fn wide_bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

const BUILDERS: Builders = Builders {
    make: source,
    specials,
};

fn build() -> Vec<CastGradientScenario> {
    let mut rows = Vec::new();

    // A slice of a tracked F64 leaf is refused by the F32-only view adjoint (a view-domain
    // limit), so the offset layout is not a row of this table.
    let layouts: Vec<_> = LAYOUTS
        .iter()
        .filter(|(_, _, view)| !matches!(view, View::Offset(_)))
        .cloned()
        .collect();

    for target in DIFFERENTIABLE_F64 {
        rows.extend(differentiable(target, &BUILDERS, &layouts));
    }

    // A C128 real part keeps all 53 bits of an F64 gradient, whatever the imaginary part; no
    // F32 holds any of these.
    let wide = [
        1e300,
        -1e300,
        1.0 + 2f64.powi(-40),
        f64::from(f32::MAX) + 2f64.powi(103),
        f64::from_bits(1),
        -0.0,
    ];
    rows.push(row(
        "full_precision_real",
        (Mode::Exact, source(&[wide.len()], View::Identity)),
        Seed::C128(wide.iter().map(|&real| [real, f64::NAN]).collect()),
    ));

    for target in DETACHED {
        for mode in Mode::ALL {
            for (label, values) in VECTORS {
                let input = Source::f64(&[values.len()], View::Identity, &wide_bits(values));
                rows.push(
                    CastGradientScenario::detached(label, target, (mode, input))
                        .expect("a detached table row"),
                );
            }
        }
    }

    rows
}

/// Every F64-source scenario, in table order.
pub(in crate::correctness) fn scenarios_f64() -> &'static [CastGradientScenario] {
    static ROWS: OnceLock<Vec<CastGradientScenario>> = OnceLock::new();
    ROWS.get_or_init(build)
}
