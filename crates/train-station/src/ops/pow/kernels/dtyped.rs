//! Real dtype arithmetic for F64 and half. Half adjoints compute in F32 at each ATen primitive boundary.
//!
//! F64 general powers use the same scalar math on every lane, avoiding the amplified error
//! of an already-rounded `exp(exponent * log(base))`. No SIMD transcendental lane is registered.
//! F64 tensor identities return one even for signaling NaNs: (0x7ff0000000000001, 0) and
//! (1, 0x7ff0000000000001). LibTorch 2.14 AVX2 returns one in vector slots and NaN in
//! scalar tails for these pairs. This named path-conflict divergence chooses the exact
//! identity on every slot; it does not waive finite accuracy or other special classes.
//! Scalar unit-base powers instead retain libm's signaling-NaN invalid class on every
//! slot (quiet NaN exponents give one). ATen AVX2 also varies this scalar overload by
//! position; the selected scalar class is canonical NaN, independently of vector width.
//! Scalar -2 preserves ATen's staged reciprocal square: finite |base| >= 2^512 gives
//! +0 after square overflow, although mathematical power can remain subnormal. Both
//! exceptions have exact proofs in validation's pow-f64-proof-inventory-v1.json.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, Half};
use crate::error::TensorError;
use crate::gradtrack::sum_to;
use crate::ops::shared::adjoint::pointwise::binary_vjp_dtyped;
use crate::ops::shared::adjoint::ternary::ternary_vjp_dtyped;
use crate::ops::shared::bodies::{BinaryBody, TernaryBody, UnaryBody};
use crate::ops::shared::lane_ops;
use crate::ops::shared::lanes::{LaneMask, Lanes, WideLanes};
use crate::tensor::Tensor;

#[derive(Clone, Copy)]
pub(in crate::ops::pow) struct PowBody;

impl BinaryBody for PowBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, base: L, exponent: L) -> L {
        crate::ops::pow::body::pow_lanes(base, exponent)
    }

    #[inline(always)]
    fn apply_f64<L: lane_ops::LaneOps<Elem = f64> + WideLanes>(self, base: L, exponent: L) -> L {
        map_f64(
            [base, exponent, lane_ops::LaneOps::splat(0.0)],
            |base, exponent, _| tensor_power(base, exponent),
        )
    }
}

#[inline]
fn tensor_power(base: f64, exponent: f64) -> f64 {
    if exponent == 0.0 || base == 1.0 {
        1.0
    } else {
        canonical(base.powf(exponent))
    }
}

/// Scalar overload optimizations differ from tensor exponents at negative zero and infinity.
#[inline]
pub(in crate::ops::pow) fn scalar_power(base: f64, exponent: f64) -> f64 {
    if exponent == 1.0 {
        return base;
    }
    canonical(match exponent {
        0.0 => 1.0,
        1.0 => base,
        2.0 => base * base,
        3.0 => (base * base) * base,
        -2.0 => 1.0 / (base * base),
        -1.0 => 1.0 / base,
        0.5 => base.sqrt(),
        -0.5 => 1.0 / base.sqrt(),
        _ if base == 1.0 => unit_base_power(exponent),
        _ => base.powf(exponent),
    })
}

/// `1^y` is one, except for a signaling-NaN `y`, which is invalid (NaN). Decided here rather
/// than by the platform's `pow`, because platform libraries disagree on this case.
#[inline]
fn unit_base_power(exponent: f64) -> f64 {
    const QUIET: u64 = 1 << 51;

    if exponent.is_nan() && exponent.to_bits() & QUIET == 0 {
        f64::NAN
    } else {
        1.0
    }
}

#[inline]
fn canonical(value: f64) -> f64 {
    let bits = value.to_bits();

    // Float-typed NaN selection may be optimized away; select the integer word.
    let canonical = if bits & 0x7fff_ffff_ffff_ffff > 0x7ff0_0000_0000_0000 {
        0x7ff8_0000_0000_0000
    } else {
        bits
    };

    f64::from_bits(canonical)
}

/// Each register, including scalar tails, calls exactly the same arithmetic per active lane.
#[inline(always)]
fn map_f64<L: lane_ops::LaneOps<Elem = f64>>(
    inputs: [L; 3],
    body: impl Fn(f64, f64, f64) -> f64,
) -> L {
    let [first, second, third] = inputs;
    const { assert!(L::WIDTH <= 8) };
    let mut first_values = [0.0; 8];
    let mut second_values = [0.0; 8];
    let mut third_values = [0.0; 8];

    // SAFETY: the initialized arrays cover every supported F64 register width.
    unsafe {
        first.store(first_values.as_mut_ptr());
        second.store(second_values.as_mut_ptr());
        third.store(third_values.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        first_values[lane] = body(first_values[lane], second_values[lane], third_values[lane]);
    }

    // SAFETY: the complete logical register was initialized above.
    unsafe { L::load(first_values.as_ptr()) }
}

#[derive(Clone, Copy)]
pub(in crate::ops::pow) struct ScalarBody {
    pub(in crate::ops::pow) exponent: f64,
    pub(in crate::ops::pow) half_root_specialization: bool,
}

impl UnaryBody for ScalarBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, base: L) -> L {
        let exponent = self.exponent as f32;

        if self.half_root_specialization {
            if exponent == 0.5 {
                return base.sqrt();
            }
            if exponent == -0.5 {
                return L::splat(1.0).div(base.sqrt());
            }
            if exponent == -1.0 {
                return L::splat(1.0).div(base);
            }
            if exponent == 2.0 {
                return base.mul(base);
            }
            if exponent == 3.0 {
                let square = lane_ops::round_lanes::<Bf16, L>(base.mul(base));
                return square.mul(base);
            }
            if exponent == -2.0 {
                let square = lane_ops::round_lanes::<Bf16, L>(base.mul(base));
                return L::splat(1.0).div(square);
            }
        }

        if exponent == 0.0 {
            return L::splat(1.0);
        }
        if exponent == 1.0 {
            return base;
        }

        crate::ops::pow::body::PowScalarBody { exponent }.apply(base)
    }

    #[inline(always)]
    fn apply_f64<L: lane_ops::LaneOps<Elem = f64> + WideLanes>(self, base: L) -> L {
        let one = <L as lane_ops::LaneOps>::splat(1.0);
        let selected = match self.exponent {
            0.0 => return one,
            1.0 => return base,
            2.0 => Some(lane_ops::LaneOps::mul(base, base)),
            3.0 => Some(lane_ops::LaneOps::mul(
                lane_ops::LaneOps::mul(base, base),
                base,
            )),
            -2.0 => Some(lane_ops::LaneOps::div(
                one,
                lane_ops::LaneOps::mul(base, base),
            )),
            -1.0 => Some(lane_ops::LaneOps::div(one, base)),
            0.5 => Some(WideLanes::sqrt(base)),
            -0.5 => Some(lane_ops::LaneOps::div(one, WideLanes::sqrt(base))),
            _ => None,
        };

        if let Some(value) = selected {
            return canonical_lanes(value);
        }

        map_f64(
            [
                base,
                lane_ops::LaneOps::splat(0.0),
                lane_ops::LaneOps::splat(0.0),
            ],
            |base, _, _| scalar_power(base, self.exponent),
        )
    }
}

#[inline(always)]
fn canonical_lanes<L: lane_ops::LaneOps<Elem = f64>>(value: L) -> L {
    const { assert!(L::WIDTH <= 8) };
    let mut values = [0.0; 8];

    // SAFETY: the initialized array covers the complete register width.
    unsafe { value.store(values.as_mut_ptr()) };

    for value in &mut values[..L::WIDTH] {
        *value = canonical(*value);
    }

    // SAFETY: every lane was initialized and canonicalized above.
    unsafe { L::load(values.as_ptr()) }
}

#[derive(Clone, Copy)]
pub(in crate::ops::pow) struct BaseTangent;

impl TernaryBody for BaseTangent {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, base: L, exponent: L) -> L {
        crate::ops::pow::body::pow_base_tangent(seed, base, exponent)
    }

    #[inline(always)]
    fn apply_half<H: Half, L: Lanes>(self, seed: L, base: L, exponent: L) -> L {
        // The exponent subtraction is itself a half tensor operation. Keeping it wide
        // would change integer parity (for example BF16 512 - 1 rounds back to 512).
        let adjusted = lane_ops::round_lanes::<H, L>(exponent.sub(L::splat(1.0)));
        let power = lane_ops::round_lanes::<H, L>(crate::ops::pow::body::pow_lanes(base, adjusted));
        let factor = lane_ops::round_lanes::<H, L>(exponent.mul(power));

        L::select(
            exponent.cmpeq(L::splat(0.0)),
            L::splat(0.0),
            seed.mul(factor),
        )
    }

    #[inline(always)]
    fn apply_f64<L: lane_ops::LaneOps<Elem = f64>>(self, seed: L, base: L, exponent: L) -> L {
        map_f64([seed, base, exponent], |seed, base, exponent| {
            if exponent == 0.0 {
                0.0
            } else {
                canonical(seed * (exponent * tensor_power(base, exponent - 1.0)))
            }
        })
    }
}

impl BaseTangent {
    /// F64 base partial. Same rounding as the separate ternary body.
    #[inline(always)]
    pub(in crate::ops::pow) fn base_f64<L: lane_ops::LaneOps<Elem = f64> + WideLanes>(
        self,
        lanes: (L, L, L),
    ) -> L {
        let (seed, base, exponent) = lanes;
        self.apply_f64(seed, base, exponent)
    }

    /// Half base partial, including the existing ATen primitive roundings.
    #[inline(always)]
    pub(in crate::ops::pow) fn base_half<H: Half, L: Lanes>(self, lanes: (L, L, L)) -> L {
        let (seed, base, exponent) = lanes;
        self.apply_half::<H, L>(seed, base, exponent)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::pow) struct ExponentTangent;

impl TernaryBody for ExponentTangent {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, base: L, exponent: L) -> L {
        let result = crate::ops::pow::body::pow_lanes(base, exponent);
        crate::ops::pow::body::pow_exponent_tangent(seed, (base, exponent, result))
    }

    #[inline(always)]
    fn apply_half<H: Half, L: Lanes>(self, seed: L, base: L, exponent: L) -> L {
        let result =
            lane_ops::round_lanes::<H, L>(crate::ops::pow::body::pow_lanes(base, exponent));
        let logarithm =
            lane_ops::round_lanes::<H, L>(crate::ops::shared::math::log::log_lanes(base));
        let factor = lane_ops::round_lanes::<H, L>(result.mul(logarithm));
        let masked = base.cmpeq(L::splat(0.0)).and(exponent.cmpge(L::splat(0.0)));

        seed.mul(L::select(masked, L::splat(0.0), factor))
    }

    #[inline(always)]
    fn apply_f64<L: lane_ops::LaneOps<Elem = f64>>(self, seed: L, base: L, exponent: L) -> L {
        map_f64([seed, base, exponent], |seed, base, exponent| {
            let factor = if base == 0.0 && exponent >= 0.0 {
                0.0
            } else {
                tensor_power(base, exponent) * base.ln()
            };
            canonical(seed * factor)
        })
    }
}

impl ExponentTangent {
    /// F64 exponent partial. Same rounding as the separate ternary body.
    #[inline(always)]
    pub(in crate::ops::pow) fn exponent_f64<L: lane_ops::LaneOps<Elem = f64> + WideLanes>(
        self,
        lanes: (L, L, L),
    ) -> L {
        let (seed, base, exponent) = lanes;
        self.apply_f64(seed, base, exponent)
    }

    /// Half exponent partial, including the existing ATen primitive roundings.
    #[inline(always)]
    pub(in crate::ops::pow) fn exponent_half<H: Half, L: Lanes>(self, lanes: (L, L, L)) -> L {
        let (seed, base, exponent) = lanes;
        self.apply_half::<H, L>(seed, base, exponent)
    }
}

pub(in crate::ops::pow) fn tangent(
    seed: &Tensor,
    operands: [&Tensor; 2],
    ordinal: usize,
) -> Result<Tensor, TensorError> {
    let [base, exponent] = operands;
    let base = base.expand(seed.shape())?;
    let exponent = exponent.expand(seed.shape())?;

    if ordinal == 0 {
        ternary_vjp_dtyped(BaseTangent, seed, &base, &exponent)
    } else {
        ternary_vjp_dtyped(ExponentTangent, seed, &base, &exponent)
    }
}

pub(in crate::ops::pow) fn tangents(
    seed: &Tensor,
    base: &Tensor,
    exponent: &Tensor,
) -> Result<Vec<Tensor>, TensorError> {
    let (base_gradient, exponent_gradient) = crate::ops::pow::fused::real_slots(
        seed,
        base,
        exponent,
        crate::ops::shared::adjoint::pointwise::PairDemand {
            left: true,
            right: true,
        },
    )?
    .both();
    Ok(vec![
        sum_to(&base_gradient, base.shape())?,
        sum_to(&exponent_gradient, exponent.shape())?,
    ])
}

#[derive(Clone, Copy)]
struct ScalarTangent {
    exponent: f64,
    zero_exponent: bool,
    half_root_specialization: bool,
    adjusted: f64,
}

impl BinaryBody for ScalarTangent {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, base: L) -> L {
        if self.zero_exponent {
            return L::splat(0.0);
        }

        let power = ScalarBody {
            exponent: self.adjusted,
            half_root_specialization: self.half_root_specialization,
        }
        .apply(base);
        seed.mul(L::splat(self.exponent as f32).mul(power))
    }

    #[inline(always)]
    fn apply_half<H: Half, L: Lanes>(self, seed: L, base: L) -> L {
        if self.zero_exponent {
            return L::splat(0.0);
        }

        let power = ScalarBody {
            exponent: self.adjusted,
            half_root_specialization: self.half_root_specialization,
        }
        .apply(base);
        let power = lane_ops::round_lanes::<H, L>(power);
        let factor = lane_ops::round_lanes::<H, L>(L::splat(self.exponent as f32).mul(power));

        seed.mul(factor)
    }

    #[inline(always)]
    fn apply_f64<L: lane_ops::LaneOps<Elem = f64> + WideLanes>(self, seed: L, base: L) -> L {
        map_f64(
            [seed, base, lane_ops::LaneOps::splat(0.0)],
            |seed, base, _| {
                if self.zero_exponent {
                    0.0
                } else {
                    canonical(seed * (self.exponent * scalar_power(base, self.adjusted)))
                }
            },
        )
    }
}

pub(in crate::ops::pow) fn scalar_tangent(
    seed: &Tensor,
    base: &Tensor,
    exponent: f64,
) -> Result<Tensor, TensorError> {
    let dtype = base.dtype().identity();
    let adjusted = exponent - 1.0;

    super::scalar_dtyped::check_exponent(dtype, adjusted)?;

    let rounded = if dtype == F16_DTYPE.identity() {
        f64::from(F16::from_f32(adjusted as f32).to_f32())
    } else if dtype == BF16_DTYPE.identity() {
        f64::from(Bf16::from_f32(adjusted as f32).to_f32())
    } else {
        adjusted
    };

    binary_vjp_dtyped(
        ScalarTangent {
            exponent,
            zero_exponent: exponent == 0.0,
            half_root_specialization: super::scalar_dtyped::root_specialization(
                dtype == BF16_DTYPE.identity(),
                adjusted,
                rounded as f32,
            ),
            adjusted: rounded,
        },
        seed,
        base,
    )
}
