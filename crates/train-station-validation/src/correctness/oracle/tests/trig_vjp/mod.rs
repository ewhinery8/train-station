//! Seeded VJP accuracy through the public Tensor API.
//!
//! Expectations come from `evaluate_vjp` (F64 formulas on libm, never the kernel's
//! lane bodies) and are scored by the real `score_vjp` gate. Lanes that gate cannot
//! judge (non-finite oracle values, signed zeros) use the same `ulp_distance`
//! metric against the 2 ULP VJP limit. Every ISA must match the scalar bits.
//!
//! `TS89_SWEEP_STRIDE=1` runs the tail sweeps at full density for closing evidence.

mod atan2;
mod unary;

const GRID_SEEDS: [f32; 13] = [
    1.0,
    -1.0,
    0.0,
    -0.0,
    f32::MAX,
    -f32::MAX,
    f32::MIN_POSITIVE,
    f32::from_bits(1),
    1.0e-20,
    -1.0e-20,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];
