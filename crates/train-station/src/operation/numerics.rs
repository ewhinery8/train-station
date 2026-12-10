//! Numerical transformation permissions.

/// Immutable numerical transformation permissions. Default is canonical strict.
///
/// Output bits of every canonical operation are a function of input bits, shapes,
/// and attributes only. They do not depend on ISA, worker count, core class,
/// tiling, strides or offset, fusion membership, or tuning choice.
///
/// **Elementwise.** Each of `+ − × ÷ sqrt` is one correctly rounded IEEE operation.
/// No cross-operation FMA unless [`Self::allow_contraction`] is set. With contraction, a
/// fused region may evaluate a producer `a×b` and consumer `+c` as one rounding,
/// and that identity is part of plan identity.
///
/// **Sum.** One blocked tree: `W = 256 / sizeof(acc)` (F32: 64), `B = 16W`
/// (F32: 1024). The logical sequence is row-major on the reduced axes. `n = 0`
/// yields `+0.0`. Leaves add into `W` lanes that start at `+0.0`, fold by
/// successive halves, then blocks combine as `T(lo, hi)`. A singleton `-0` added
/// onto a `+0` lane is `+0` (`+0 + -0`). That is the declared sum rounding.
/// Negative-zero preservation is a contraction rule, not a sum rule.
///
/// **Mean** (no mean op in this crate): `f32(f64(T) / f64(n))`. For `n <= 2^24`
/// this equals correctly rounded F32 division. Above that, the definition still
/// fixes the bits.
///
/// **Contraction** (matmul and the same chain): `acc = +0.0`, then
/// `acc = fma(a_ik, b_kj, acc)` for ascending `k`. `K = 0` yields `+0.0`.
/// Nonempty chains preserve IEEE signed zero, including `-0` on negative
/// underflow. Padded `k` terms are skipped. Split-K is forbidden under strict
/// and requires [`Self::allow_reassociation`]. F32 Matmul publishes any NaN as the
/// fixed quiet NaN `0xffc00000`; finite, infinite and signed-zero results retain
/// the chain's bits. This publication rule fixes ISA-dependent NaN selection;
/// it does not mask or change any FMA in the chain.
///
/// **One-column contraction.** An F32 or F64 matmul, linear or bmm product with one
/// output column (a dot product, a matrix-vector product, `[.., M, K] @ [.., K, 1]`,
/// and the same contractions inside their VJPs) is the sum tree above over its `K`
/// products, with fused leaves: lane `j` of a block takes the terms congruent to `j`
/// in ascending `k` as `lane = fma(a_k, b_k, lane)`, then lanes fold and blocks combine
/// exactly as for sum. Lane zero starts from `+0.0`, as the chain does, and every other
/// lane from `-0.0`, which a sum is unchanged by. A chain is bound by the latency of one FMA per
/// term; the tree is not, and it is still a function of `K` alone, so it is the
/// declared result and not a reassociation. Absent lanes therefore add nothing: with
/// one term the tree is the chain's `fma(a, b, +0.0)`, and a product that underflows
/// to `-0` is published as `-0`, as the contraction rule above requires.
///
/// **One-row projection.** An F32 or F64 `linear` call that holds one input row (an input
/// of rank one, or every leading extent one at any rank) is the matrix-vector product
/// `W x`: each output feature is the one-column tree above over the row and that
/// feature's weights, then one rounded bias add. The rule reads the call's extents alone,
/// never a layout, a kernel or a schedule. A call of two or more rows keeps the chain for
/// every output, and so does a matmul whose left operand is one row (`[1, K] @ [K, N]`):
/// only `linear` names its weight, so only there is one row a matrix-vector product. The
/// bits of a one-row `linear` therefore differ from those of the same row inside a batch.
///
/// **Projection gradients.** The weight gradient of `linear` over an input of more than
/// one row is one contraction `Vᵀ X` whose contracted axis is every row, the leading
/// extents folded in row-major order: each element is the contraction above over the rows
/// in ascending order (the chain, or the one-column tree when the input has one feature).
/// It is not a product per row reduced by the sum tree. Half operands accumulate that
/// contraction in F32 and round once. A single row keeps the primitive product.
/// Likewise the gradient of a right matmul operand that carries none of the cotangent's
/// batch (`[B, M, K] @ [K, N]` and `[B, M, K] @ [K]`) is one contraction over the `B * M`
/// rows in row-major order, not a contraction per batch element reduced by the sum tree.
/// Every other broadcast gradient, the left operand of `[M, K] @ [B, K, N]` included, keeps
/// the contraction per element and the tree.
///
/// Canonical numerics by element type (D1 of the compute-per-byte review):
///
/// - F32: sum tree W = 64 lanes, B = 1024 elements, depth 21 + ceil(log2 m);
/// - F64: sum tree W = 32 lanes, B = 512 elements, depth 20 + ceil(log2 m);
/// - contraction is the ascending-K fused multiply-add chain in the operand dtype, depth K;
///   with one output column it is that dtype's sum tree over fused products.
///
/// Mixed F32/F64 pairwise operations convert the F32 operand to F64 exactly (a cast kernel),
/// then apply the F64 operation; matmul has no promotion and refuses a mixed pair.
///
/// [`Self::allow_reassociation`] admits declared non-canonical trees (split-K, another
/// `W`) as plan identity. Results then vary only across those declared
/// configuration identities.
///
/// This canonical contract replaces the previous strict policy (one sequential accumulator, and
/// multiply plus add as two roundings). Every kernel, schedule configuration and operation
/// contract ships at its base version, `1.0.0`: the sum schedules (`serial-reduction-tree`, …)
/// and the matmul schedules (`serial-mnk-*`, `team2-mnk-*`, `team4-mnk-*`,
/// `team4-mnk-edge-tile`) use the canonical tree, and the `linear_cpu_*` kernels give a one-row
/// projection the tree. Content-error
/// and domain rules are unchanged: totality,
/// failure barriers, and IEEE nonfinite behavior stay as declared on the
/// operation. Neither bit implies approximate reciprocals, flush-to-zero, or
/// Rust `algebraic_*`. Captured with the invocation and offered to kernel
/// selection; Plan/cache identity consumes these bits later.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Numerics {
    bits: u8,
}

impl Numerics {
    /// Canonical operation arithmetic with neither optional transformation enabled.
    pub const STRICT: Self = Self { bits: 0 };
    const CONTRACTION: u8 = 1 << 0;
    const REASSOCIATION: u8 = 1 << 1;

    /// Canonical strict policy: blocked sum tree, ascending-K FMA, no reassociation.
    #[inline]
    pub const fn strict() -> Self {
        Self::STRICT
    }

    /// Permit fused multiply-add / contraction. Does not permit reassociation.
    #[inline]
    pub const fn allow_contraction(self) -> Self {
        Self {
            bits: self.bits | Self::CONTRACTION,
        }
    }

    /// Permit reordering of associative reductions. Does not permit contraction.
    #[inline]
    pub const fn allow_reassociation(self) -> Self {
        Self {
            bits: self.bits | Self::REASSOCIATION,
        }
    }

    #[inline]
    /// Whether cross-operation multiply-add contraction is permitted.
    pub const fn permits_contraction(self) -> bool {
        self.bits & Self::CONTRACTION != 0
    }

    #[inline]
    /// Whether declared non-canonical reduction trees are permitted.
    pub const fn permits_reassociation(self) -> bool {
        self.bits & Self::REASSOCIATION != 0
    }

    #[inline]
    /// Whether neither optional transformation is permitted.
    pub const fn is_strict(self) -> bool {
        self.bits == 0
    }

    /// True when every permission `required` needs is granted by `self`.
    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        self.bits & required.bits == required.bits
    }

    #[inline]
    /// Bit representation of the optional transformation permissions.
    pub const fn bits(self) -> u8 {
        self.bits
    }
}
