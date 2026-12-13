use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{LaneMask, Lanes, WideLanes};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(in crate::ops::tan) struct TanBody;

impl UnaryBody for TanBody {
    const F64: bool = true;
    const COMPLEX: u8 = 37;
    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        crate::ops::shared::math::trig_f64::tan_f64(input)
    }

    const VECTOR_UNROLL: usize = 4;
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        crate::ops::shared::math::trig::tan_lanes(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::tan) struct TanVjpBody;

impl BinaryBody for TanVjpBody {
    const F64: bool = true;
    const COMPLEX: u8 = 31;

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, gy: L, saved: L) -> L {
        crate::ops::shared::math::trig_f64::tan_vjp_f64(gy, saved)
    }

    /// ATen's half composition `grad * (1 + y^2)`: the square and the sum keep their half
    /// rounding before the product.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, gy: L, saved: L) -> L {
        use crate::ops::shared::lane_ops::round_lanes;

        let square = round_lanes::<H, L>(saved.mul(saved));
        gy.mul(round_lanes::<H, L>(L::splat(1.0).add(square)))
    }

    #[inline(always)]
    fn apply<L: Lanes>(self, gy: L, saved: L) -> L {
        // `seed * (1 + y²)` from the saved output. FMA keeps the `+ seed`
        // when `1 + y²` would round the extra away. An infinite square is
        // evaluated in f64 so a small seed is not multiplied by infinity.
        let square = saved.mul(saved);
        let overflow = square.cmpeq(L::splat(f32::INFINITY));
        let finite_seed = gy.cmpeq(gy).and(gy.abs().cmpne(L::splat(f32::INFINITY)));
        let fused = gy.fma(square, gy);
        let direct = gy.mul(L::splat(1.0).add(square));
        let precise = L::select(finite_seed, fused, direct);

        if !overflow.any() {
            return precise;
        }

        L::select(overflow, tan_overflow(gy, saved), precise)
    }
}

#[inline(never)]
fn tan_overflow<L: Lanes>(seed: L, saved: L) -> L {
    const { assert!(L::WIDTH <= 32) };

    let mut seeds = [0.0f32; 32];
    let mut values = [0.0f32; 32];
    let mut output = [0.0f32; 32];

    // SAFETY: both stores cover `WIDTH` lanes, and every lane is written below.
    unsafe {
        seed.store(seeds.as_mut_ptr());
        saved.store(values.as_mut_ptr());
    }

    for lane in 0..L::WIDTH {
        let factor = f64::from(seeds[lane]);
        let sample = f64::from(values[lane]);
        output[lane] = (factor * (1.0 + sample * sample)) as f32;
    }

    // SAFETY: `output` holds one f32 per lane.
    unsafe { L::load(output.as_ptr()) }
}
