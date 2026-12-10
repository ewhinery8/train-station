use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::rsqrt) struct RsqrtBody;

impl UnaryBody for RsqrtBody {
    const F64: bool = true;
    const COMPLEX: u8 = 33;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        L::splat(1.0).div(input.sqrt())
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::root_f64::rsqrt_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::rsqrt) struct RsqrtVjpBody;

impl BinaryBody for RsqrtVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 27;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, x: L) -> L {
        crate::ops::shared::math::root_f64::rsqrt_vjp_f64(gy, x)
    }

    /// ATen's half composition `-0.5 * grad * result.pow(3)`: the saved result, the cube and each
    /// of the two factors keep their half rounding, so an overflowing cube (a zero seed gives NaN)
    /// is decided as in LibTorch. The F16 cube is formed in F32 and rounded once, the BF16 cube
    /// rounds the square first (the `pow(3)` kernel differs by format; R03.03c04c measured both
    /// against LibTorch, the per-product form of F16 differed by one half ULP at one argument in
    /// ten).
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, x: L) -> L {
        use crate::ops::shared::lane_ops::round_lanes;

        let scaled = round_lanes::<H, L>(L::splat(-0.5).mul(gy));
        let root = round_lanes::<H, L>(L::splat(1.0).div(x.sqrt()));
        let square = if H::SINGLE_ROUNDED_CUBE {
            root.mul(root)
        } else {
            round_lanes::<H, L>(root.mul(root))
        };
        scaled.mul(round_lanes::<H, L>(square.mul(root)))
    }

    /// `-g / (2 x sqrt(x))` as `(-0.5 g / |x|) / sqrt(x)` (three roundings, within 2 ULP of the
    /// exact value for every normal result), switching to ATen's `(-0.5 g) * (r * r * r)` with
    /// `r = rsqrt(x)` where that cube is infinite, zero or denormal: there ATen's overflow and
    /// flush decide the class (a zero seed with an infinite cube is NaN, an infinite seed above
    /// 2.2e25 keeps a denormal cube up to 1e30, and `rsqrt(-0) = -inf` carries a zero input's
    /// sign). R03.03c04: the former `x * sqrt(x)` denominator overflowed there.
    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, x: L) -> L {
        let scaled = L::splat(-0.5).mul(gy);
        let accurate = scaled.div(x.abs()).div(x.sqrt());
        let root = L::splat(1.0).div(x.sqrt());
        let cube = root.mul(root).mul(root);
        let magnitude = cube.abs();

        let extreme = L::select(
            magnitude.cmplt(L::splat(f32::MIN_POSITIVE)),
            scaled.mul(cube),
            accurate,
        );

        L::select(
            magnitude.cmpgt(L::splat(f32::MAX)),
            scaled.mul(cube),
            extreme,
        )
    }
}
