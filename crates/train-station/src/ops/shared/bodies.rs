//! Elementwise tile bodies. Stateless or attribute-scalar; no `dyn` in the loop.

#![allow(clippy::too_many_arguments)]
// `LaneOps` is named by path in the `*_f64` bounds: importing it next to `Lanes`
// makes every `L: Lanes` method call ambiguous (the F32 registers implement both).
use super::lanes::{ByteLanes, Lanes};

pub(crate) trait UnaryBody: Copy + Send + Sync + 'static {
    /// Vectors per packed group; chain overlap depends on generated scheduling.
    const VECTOR_UNROLL: usize = 1;
    /// Whether [`Self::apply_f64`] is implemented. A kernel for F64 fails to build otherwise.
    const F64: bool = false;
    /// The complex body tag (`complex::apply`); zero when the operation has no complex form.
    const COMPLEX: u8 = 0;
    fn apply<L: Lanes>(self, input: L) -> L;
    /// A half-storage forward formula whose intermediate rounding may differ from F32.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, input: L) -> L {
        self.apply(input)
    }

    /// The same formula on F64 registers. Bodies with `F64` set write it once as a
    /// generic over [`LaneOps`](super::lane_ops::LaneOps) and call that from both forms; every F64 register is also a
    /// [`WideLanes`](super::lanes::WideLanes) for the transcendental cores.
    #[inline(always)]
    fn apply_f64<L: super::lane_ops::LaneOps<Elem = f64> + super::lanes::WideLanes>(
        self,
        input: L,
    ) -> L {
        let _ = input;
        unreachable!("body has no f64 form")
    }

    #[inline(always)]
    fn apply_pair<L: Lanes>(self, left: L, right: L) -> (L, L) {
        (self.apply(left), self.apply(right))
    }

    #[inline(always)]
    fn apply_half_pair<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> (L, L) {
        self.apply_pair(left, right)
    }
}

pub(crate) trait BinaryBody: Copy + Send + Sync + 'static {
    /// Whether [`Self::apply_f64`] is implemented. A kernel for F64 fails to build otherwise.
    const F64: bool = false;
    /// The complex VJP body tag (`complex::apply`) over the cotangent and the saved value; zero
    /// when the derivative has no complex form here.
    const COMPLEX: u8 = 0;
    fn apply<L: Lanes>(self, left: L, right: L) -> L;
    /// Half-format operation boundaries; a single primitive only rounds on store.
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> L {
        self.apply(left, right)
    }

    /// Half-format boundaries when the right operand is a single element (one element, or every
    /// extent above one at stride zero). Most bodies have one form for both layouts.
    #[inline(always)]
    fn apply_half_single<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> L {
        self.apply_half::<H, L>(left, right)
    }

    /// The same formula on F64 registers. Every F64 register is also a
    /// [`WideLanes`](super::lanes::WideLanes), so a body with compares or a square root calls a
    /// generic over that trait.
    #[inline(always)]
    fn apply_f64<L: super::lane_ops::LaneOps<Elem = f64> + super::lanes::WideLanes>(
        self,
        left: L,
        right: L,
    ) -> L {
        let _ = (left, right);
        unreachable!("body has no f64 form")
    }
}

/// A binary body run for a single-element right operand: its half boundaries are
/// [`BinaryBody::apply_half_single`].
#[derive(Clone, Copy)]
pub(crate) struct SingleElementRight<B>(pub(crate) B);

impl<B: BinaryBody> BinaryBody for SingleElementRight<B> {
    const F64: bool = B::F64;

    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        self.0.apply(left, right)
    }

    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, left: L, right: L) -> L {
        self.0.apply_half_single::<H, L>(left, right)
    }

    #[inline(always)]
    fn apply_f64<L: super::lane_ops::LaneOps<Elem = f64> + super::lanes::WideLanes>(
        self,
        left: L,
        right: L,
    ) -> L {
        self.0.apply_f64(left, right)
    }
}

/// A binary body that is one IEEE primitive followed by the canonical NaN repair
/// ([`canonical_nan`](super::lane_ops::canonical_nan)): packed drivers may compute the primitive
/// for a group of vectors and repair the group once.
pub(crate) trait RepairedBinaryBody: BinaryBody {
    /// The unrepaired primitive on any lane register.
    fn raw<L: super::lane_ops::LaneOps>(left: L, right: L) -> L;
}

/// Three-operand pointwise adjoint. One apply is one read of each operand.
pub(crate) trait TernaryBody: Copy + Send + Sync + 'static {
    /// Whether [`Self::apply_f64`] is implemented. A kernel for F64 fails to build otherwise.
    const F64: bool = false;
    fn apply<L: Lanes>(self, seed: L, left: L, right: L) -> L;
    #[inline(always)]
    fn apply_half<H: crate::dtype::Half, L: Lanes>(self, seed: L, left: L, right: L) -> L {
        self.apply(seed, left, right)
    }

    /// The same formula on F64 registers.
    #[inline(always)]
    fn apply_f64<L: super::lane_ops::LaneOps<Elem = f64> + super::lanes::WideLanes>(
        self,
        seed: L,
        left: L,
        right: L,
    ) -> L {
        let _ = (seed, left, right);
        unreachable!("body has no f64 form")
    }
}

pub(crate) trait CompareBody: Copy + Send + Sync + 'static {
    /// Whether [`Self::apply_mask_f64`] is implemented. A kernel for F64 fails to build otherwise.
    const F64: bool = false;
    fn apply_mask<L: Lanes>(self, left: L, right: L) -> L::Mask;
    /// The same comparison on F64 registers.
    #[inline(always)]
    fn apply_mask_f64<L: super::lane_ops::CompareLanes>(self, left: L, right: L) -> L::Mask {
        let _ = (left, right);
        unreachable!("body has no f64 form")
    }
}

/// Unary F32 classification. Bool and integer results are the constant byte.
pub(crate) trait ClassifyBody: Copy + Send + Sync + 'static {
    fn apply_mask<L: Lanes>(self, input: L) -> L::Mask;
    fn integral_byte(self) -> u8;
}

pub(crate) trait BoolBinaryBody: Copy + Send + Sync + 'static {
    fn apply_bytes<B: ByteLanes>(self, left: B, right: B) -> B;
}

pub(crate) trait BoolUnaryBody: Copy + Send + Sync + 'static {
    fn apply_bytes<B: ByteLanes>(self, input: B) -> B;
}
