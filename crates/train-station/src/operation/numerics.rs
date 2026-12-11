//! Numerical transformation permissions.

/// Immutable numerical transformation permissions. The default is canonical strict.
///
/// Under [`Self::STRICT`], the output bits of every operation are a function of input bits,
/// shapes and attributes only. They do not depend on ISA, worker count, core class, tiling,
/// strides or offset, fusion membership, or tuning choice.
///
/// **Elementwise.** Each of `+ - * /` and `sqrt` is one correctly rounded IEEE operation.
/// There is no cross-operation FMA unless [`Self::allow_contraction`] is set. With
/// contraction, a fused region may evaluate a producer `a*b` and consumer `+c` as one
/// rounding, and that choice is part of plan identity.
///
/// **Sum.** One blocked tree with `W = 256 / sizeof(acc)` lanes (F32: 64) and blocks of
/// `B = 16W` elements (F32: 1024). The logical sequence is row-major over the reduced axes.
/// An empty reduction yields `+0.0`. Leaves add into `W` lanes that start at `+0.0`, the
/// lanes fold by successive halves, then blocks combine as `T(lo, hi)`. A singleton `-0` added
/// onto a `+0` lane gives `+0`; preserving negative zero is a contraction rule, not a sum
/// rule. Tree depth is `21 + ceil(log2 m)` for F32 and `20 + ceil(log2 m)` for F64
/// (`W = 32`, `B = 512`).
///
/// **Mean.** `f32(f64(T) / f64(n))` for sum-tree total `T` over `n` elements. For
/// `n <= 2^24` this equals correctly rounded F32 division.
///
/// **Contraction** (matmul, bmm, linear): `acc = +0.0`, then `acc = fma(a_ik, b_kj, acc)`
/// for ascending `k`, in the operand dtype. `K = 0` yields `+0.0`, and nonempty chains
/// preserve IEEE signed zero. Split-K is forbidden under strict and requires
/// [`Self::allow_reassociation`]. F32 matmul publishes any NaN as the quiet NaN
/// `0xffc00000`; finite, infinite and signed-zero results keep the chain's bits.
///
/// **One-column contraction.** An F32 or F64 matmul, linear or bmm product with one output
/// column (a dot product or matrix-vector product, and the same contractions inside their
/// gradients) is the sum tree over its `K` products with fused leaves: lane `j` of a block
/// takes the terms congruent to `j` in ascending `k` as `lane = fma(a_k, b_k, lane)`, then
/// lanes fold and blocks combine as for sum. The tree depends on `K` alone, so it is the
/// declared result and not a reassociation. With one term it equals the chain's
/// `fma(a, b, +0.0)`, and a product that underflows to `-0` is published as `-0`.
///
/// **One-row projection.** An F32 or F64 `linear` call with one input row (rank one, or
/// every leading extent one) is the matrix-vector product `W x`: each output feature is the
/// one-column tree over the row and that feature's weights, then one rounded bias add. The
/// rule reads the call's extents only. Two or more rows keep the chain, and so does a
/// matmul whose left operand is one row, so a one-row `linear` can differ in bits from the
/// same row inside a batch.
///
/// **Projection gradients.** The weight gradient of `linear` over more than one input row
/// is one contraction over every row, with the leading extents folded in row-major order;
/// it is not a per-row product reduced by the sum tree. Half operands accumulate that
/// contraction in F32 and round once. The gradient of a right matmul operand that carries
/// none of the cotangent's batch (`[B, M, K] @ [K, N]` and `[B, M, K] @ [K]`) is likewise
/// one contraction over the `B * M` rows. Every other broadcast gradient keeps the
/// contraction per element and the tree.
///
/// **Mixed dtypes.** Mixed F32/F64 pairwise operations convert the F32 operand to F64
/// exactly, then apply the F64 operation. Matmul has no promotion and refuses a mixed pair.
///
/// [`Self::allow_reassociation`] admits declared non-canonical trees (split-K, another `W`)
/// as plan identity; results then vary only across those declared schedule identities.
///
/// Content-error and domain rules are unchanged by either permission: totality, failure
/// barriers and IEEE nonfinite behavior stay as declared on the operation. Neither
/// permission implies approximate reciprocals, flush-to-zero or Rust `algebraic_*`
/// operations. The policy is captured with each invocation and offered to kernel selection.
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

    /// Permits fused multiply-add contraction. Does not permit reassociation.
    #[inline]
    pub const fn allow_contraction(self) -> Self {
        Self {
            bits: self.bits | Self::CONTRACTION,
        }
    }

    /// Permits reordering of associative reductions. Does not permit contraction.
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

    /// Whether every permission `required` needs is granted by `self`.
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
