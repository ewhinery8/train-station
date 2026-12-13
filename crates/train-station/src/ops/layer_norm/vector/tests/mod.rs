use super::{CpuFeatures, LeafKind, leaf_for, mapped_at, pair_at, resolve};

fn kinds() -> [LeafKind; 4] {
    [
        LeafKind::Scalar,
        LeafKind::Sse,
        LeafKind::Avx2,
        LeafKind::Avx512,
    ]
}

fn sample_f32(index: usize) -> f32 {
    if index == 0 {
        return -0.0;
    }
    f32::from_bits((index as u32).wrapping_mul(0x9E37_79B9))
}

fn sample_f64(index: usize) -> f64 {
    if index == 1 {
        return -0.0;
    }
    f64::from_bits((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// One summed element, by the facts that decide whether a sum's NaN bits are fixed.
trait Summand: Copy {
    fn bits(self) -> u64;
    /// The quieted bits of a NaN.
    fn quiet_nan(self) -> Option<u64>;
    /// The sign of an infinity: `true` for `-inf`.
    fn infinity(self) -> Option<bool>;
}

impl Summand for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }

    fn quiet_nan(self) -> Option<u64> {
        self.is_nan()
            .then_some(u64::from(self.to_bits() | 0x0040_0000))
    }

    fn infinity(self) -> Option<bool> {
        self.is_infinite().then_some(self.is_sign_negative())
    }
}

impl Summand for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }

    fn quiet_nan(self) -> Option<u64> {
        self.is_nan()
            .then_some(self.to_bits() | 0x0008_0000_0000_0000)
    }

    fn infinity(self) -> Option<bool> {
        self.is_infinite().then_some(self.is_sign_negative())
    }
}

/// The wide sum equals the scalar tree bit for bit, except where the sum contract leaves the
/// bits open: when two NaN payloads, or `+inf` and `-inf` (whose sum is the default NaN), meet
/// in one destination, the surviving payload depends on which operand of an addition the
/// compiled code holds first, and only the NaN class is fixed (as in `canonical_sum_row`).
fn assert_sum<T: Summand>((wide, scalar): (T, T), summands: impl Iterator<Item = T>, case: &str) {
    if wide.bits() == scalar.bits() {
        return;
    }

    let mut payloads = Vec::new();
    let mut infinities = [false; 2];
    for value in summands {
        payloads.extend(value.quiet_nan());
        if let Some(negative) = value.infinity() {
            infinities[usize::from(negative)] = true;
        }
    }
    payloads.sort_unstable();
    payloads.dedup();
    let open = payloads.len() > 1 || infinities == [true; 2];

    assert!(
        open && wide.quiet_nan().is_some() && scalar.quiet_nan().is_some(),
        "{case}: {:#x}, expected {:#x}",
        wide.bits(),
        scalar.bits()
    );
}

#[test]
fn mapped_and_pair_leaves_match_the_scalar_tree_on_every_available_isa() {
    let lengths = [
        0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 2048,
    ];
    let pair_f32 = |index: usize| (sample_f32(index), sample_f32(index.wrapping_mul(3)));
    let pair_f64 = |index: usize| (sample_f64(index), sample_f64(index.wrapping_add(1)));

    for length in lengths {
        let scalar_f32 = mapped_at(LeafKind::Scalar, length, sample_f32);
        let scalar_f64 = mapped_at(LeafKind::Scalar, length, sample_f64);
        let scalar_pair = pair_at(LeafKind::Scalar, length, pair_f32);
        let scalar_pair_f64 = pair_at(LeafKind::Scalar, length, pair_f64);

        for kind in kinds() {
            if resolve(kind) != kind {
                continue;
            }

            let wide_f32 = mapped_at(kind, length, sample_f32);
            let wide_f64 = mapped_at(kind, length, sample_f64);
            let wide_pair = pair_at(kind, length, pair_f32);
            let wide_pair_f64 = pair_at(kind, length, pair_f64);

            let case = format!("{length} {kind:?}");
            let f32s = || (0..length).map(sample_f32);
            let f64s = || (0..length).map(sample_f64);
            let pairs = || (0..length).map(pair_f32);
            let pairs_f64 = || (0..length).map(pair_f64);
            assert_sum((wide_f32, scalar_f32), f32s(), &format!("f32 {case}"));
            assert_sum((wide_f64, scalar_f64), f64s(), &format!("f64 {case}"));
            let first = pairs().map(|pair| pair.0);
            assert_sum(
                (wide_pair.0, scalar_pair.0),
                first,
                &format!("pair.0 {case}"),
            );
            let second = pairs().map(|pair| pair.1);
            assert_sum(
                (wide_pair.1, scalar_pair.1),
                second,
                &format!("pair.1 {case}"),
            );
            let first = pairs_f64().map(|pair| pair.0);
            let label = format!("pair_f64.0 {case}");
            assert_sum((wide_pair_f64.0, scalar_pair_f64.0), first, &label);
            let second = pairs_f64().map(|pair| pair.1);
            let label = format!("pair_f64.1 {case}");
            assert_sum((wide_pair_f64.1, scalar_pair_f64.1), second, &label);
        }
    }
}

#[test]
fn the_runtime_ceiling_never_selects_a_disabled_leaf() {
    assert_eq!(leaf_for(CpuFeatures::NONE), LeafKind::Scalar);

    let host = CpuFeatures::detect();
    assert_eq!(leaf_for(host), LeafKind::host());
    assert_eq!(leaf_for(host.restrict(CpuFeatures::ALL)), LeafKind::host());

    if host.sse2() {
        assert_eq!(leaf_for(CpuFeatures::NONE.with_sse2(true)), LeafKind::Sse);
    }
    if host.avx2() {
        assert_eq!(
            leaf_for(CpuFeatures::NONE.with_sse2(true).with_avx2(true)),
            LeafKind::Avx2
        );
    }
}
